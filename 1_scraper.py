import argparse
import asyncio
import email.utils
import html as html_lib
import json
import logging
import pickle
import re
import time
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Set
from urllib.parse import unquote, urljoin, urlparse

import aiofiles
import backoff
import requests
from bs4 import BeautifulSoup, Comment, NavigableString, Tag
from tqdm.asyncio import tqdm_asyncio


BASE_URL = "https://en.wikisource.org/wiki/1911_Encyclop%C3%A6dia_Britannica"
RATE_LIMIT_STATUS_CODES = {403, 429}
BATCH_ARTICLE_CLASS = "britannica-batch-article"
ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff]")
WHITESPACE_RE = re.compile(r"\s+")
SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([,.;:!?])")
SPACE_AFTER_OPEN_PAREN_RE = re.compile(r"([(\[])\s+")
SPACE_BEFORE_CLOSE_PAREN_RE = re.compile(r"\s+([)\]])")
PAGES_TAG_RE = re.compile(r"<pages\b(?P<attrs>[^>]*)/?>", re.IGNORECASE | re.DOTALL)
PAGE_ATTR_RE = re.compile(r"(\w+)\s*=\s*(\"[^\"]*\"|'[^']*'|[^\s>/]+)")
NOINCLUDE_RE = re.compile(r"<noinclude>.*?</noinclude>", re.IGNORECASE | re.DOTALL)
SECTION_TAG_RE = re.compile(r"<section\s+(?:begin|end)=[^>]+/?>", re.IGNORECASE)
SECTION_BEGIN_RE = re.compile(
    r"<section\s+begin\s*=\s*(\"[^\"]*\"|'[^']*'|[^>\s/]+)\s*/?>",
    re.IGNORECASE,
)
SECTION_END_RE_TEMPLATE = r"<section\s+end\s*=\s*(?:\"{name}\"|'{name}'|{name})\s*/?>"
HTML_TAG_RE = re.compile(r"<[^>]+>")
TEMPLATE_RE = re.compile(r"\{\{[^{}]*\}\}")
WIKI_LINK_RE = re.compile(r"\[\[([^\]|]+)(?:\|([^\]]+))?\]\]")


@dataclass
class ArticleRecord:
    url: str
    title: str
    slug: str
    content: str
    timestamp: str
    volume: int
    part: int


class ProgressStats:
    def __init__(self):
        self.started_at = datetime.now()
        self.current_volume = 1
        self.current_part = 1
        self.total_articles = 0
        self.processed_articles = 0
        self._lock = asyncio.Lock()

    async def increment(self, amount: int = 1):
        async with self._lock:
            self.processed_articles += amount

    def snapshot(self) -> Dict[str, str]:
        elapsed_minutes = (datetime.now() - self.started_at).total_seconds() / 60.0
        articles_per_minute = self.processed_articles / elapsed_minutes if elapsed_minutes > 0 else 0.0
        remaining = max(self.total_articles - self.processed_articles, 0)
        eta_minutes = remaining / articles_per_minute if articles_per_minute > 0 else None
        return {
            "Articles Processed": str(self.processed_articles),
            "Articles/minute": f"{articles_per_minute:.2f}",
            "ETA (minutes)": f"{eta_minutes:.2f}" if eta_minutes is not None else "N/A",
            "Elapsed (minutes)": f"{elapsed_minutes:.2f}",
            "Current Volume": str(self.current_volume),
            "Current Part": str(self.current_part),
        }


class BritannicaScraper:
    def __init__(
        self,
        save_dir: Path,
        start_volume: int,
        end_volume: int,
        start_part: Optional[int],
        end_part: Optional[int],
        concurrent_requests: int,
        request_delay: float,
        progress_save_every: int,
        max_parts_per_volume: Optional[int],
        max_articles_per_part: Optional[int],
        progress_file: Optional[Path],
        article_batch_size: int,
    ):
        self.base_url = BASE_URL.rstrip("/")
        parsed = urlparse(self.base_url)
        self.site_root = f"{parsed.scheme}://{parsed.netloc}"
        self.api_url = f"{self.site_root}/w/api.php"
        self.article_prefix = parsed.path.rstrip("/") + "/"
        self.save_dir = save_dir
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.progress_file = progress_file or (self.save_dir / "progress.pkl")
        self.scraped_urls = self._load_progress()
        self.start_volume = start_volume
        self.end_volume = end_volume
        self.start_part = start_part
        self.end_part = end_part
        self.concurrent_requests = concurrent_requests
        self.request_delay = request_delay
        self.progress_save_every = max(1, progress_save_every)
        self.max_parts_per_volume = max_parts_per_volume
        self.max_articles_per_part = max_articles_per_part
        self.article_batch_size = max(1, article_batch_size)
        self._semaphore = asyncio.Semaphore(concurrent_requests)
        self._progress_lock = asyncio.Lock()
        self._cooldown_lock = asyncio.Lock()
        self._unsaved_article_updates = 0
        self._cooldown_until = 0.0
        self.retry_delay_seconds = 15.0
        self.progress = ProgressStats()
        self.progress_bar = None

        logging.basicConfig(
            filename=self.save_dir / "scraper.log",
            level=logging.INFO,
            format="%(asctime)s - %(levelname)s - %(message)s",
        )

    @staticmethod
    def normalize_text(text: str) -> str:
        text = ZERO_WIDTH_RE.sub("", text)
        text = SPACE_BEFORE_PUNCT_RE.sub(r"\1", text)
        text = SPACE_AFTER_OPEN_PAREN_RE.sub(r"\1", text)
        text = SPACE_BEFORE_CLOSE_PAREN_RE.sub(r"\1", text)
        text = WHITESPACE_RE.sub(" ", text)
        return text.strip()

    @staticmethod
    def build_slug(url: str) -> str:
        last_path = unquote(urlparse(url).path.rsplit("/", 1)[-1])
        slug = re.sub(r"[^\w.-]+", "_", last_path, flags=re.UNICODE).strip("._")
        return slug or "article"

    @staticmethod
    def build_title(url: str) -> str:
        last_path = unquote(urlparse(url).path.rsplit("/", 1)[-1])
        return last_path.replace("_", " ").strip()

    @staticmethod
    def build_page_title(url: str) -> str:
        path = unquote(urlparse(url).path)
        if path.startswith("/wiki/"):
            path = path[len("/wiki/") :]
        return path.replace("_", " ").strip()

    @staticmethod
    def build_render_url(url: str) -> str:
        separator = "&" if urlparse(url).query else "?"
        return f"{url}{separator}action=render"

    @staticmethod
    def chunked(items: List[str], size: int) -> List[List[str]]:
        return [items[index : index + size] for index in range(0, len(items), size)]

    def _load_progress(self) -> Dict[str, Set[str]]:
        if self.progress_file.exists():
            with open(self.progress_file, "rb") as handle:
                return pickle.load(handle)
        return {"parts": set(), "articles": set()}

    async def _save_progress(self):
        async with aiofiles.open(self.progress_file, "wb") as handle:
            await handle.write(pickle.dumps(self.scraped_urls))

    async def maybe_flush_progress(self, force: bool = False):
        async with self._progress_lock:
            if force or self._unsaved_article_updates >= self.progress_save_every:
                await self._save_progress()
                self._unsaved_article_updates = 0

    async def wait_for_global_cooldown(self):
        while True:
            async with self._cooldown_lock:
                remaining = self._cooldown_until - time.monotonic()
            if remaining <= 0:
                return
            await asyncio.sleep(remaining)

    async def extend_global_cooldown(self, seconds: float):
        async with self._cooldown_lock:
            self._cooldown_until = max(self._cooldown_until, time.monotonic() + seconds)

    def get_retry_delay_seconds(self, response: requests.Response) -> float:
        retry_after = response.headers.get("Retry-After")
        if retry_after:
            try:
                return max(float(retry_after), 0.0)
            except ValueError:
                try:
                    retry_at = email.utils.parsedate_to_datetime(retry_after)
                    if retry_at.tzinfo is None:
                        retry_at = retry_at.replace(tzinfo=timezone.utc)
                    delay = (retry_at - datetime.now(timezone.utc)).total_seconds()
                    if delay > 0:
                        return delay
                except (TypeError, ValueError, OverflowError):
                    logging.warning("Could not parse Retry-After header %r", retry_after)
        return self.retry_delay_seconds

    @asynccontextmanager
    async def session(self):
        session = requests.Session()
        session.headers.update(
            {
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36"
                ),
                "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
                "Accept-Language": "en-US,en;q=0.5",
            }
        )
        try:
            yield session
        finally:
            session.close()

    @backoff.on_exception(
        backoff.expo,
        requests.RequestException,
        max_tries=5,
        max_time=120,
    )
    async def fetch_html(self, session: requests.Session, url: str) -> Optional[str]:
        async with self._semaphore:
            await self.wait_for_global_cooldown()
            response = await asyncio.to_thread(session.get, self.build_render_url(url), timeout=30)

            if response.status_code == 404:
                if self.request_delay > 0:
                    await asyncio.sleep(self.request_delay)
                return None

            if response.status_code in RATE_LIMIT_STATUS_CODES:
                delay = self.get_retry_delay_seconds(response)
                logging.warning(
                    "Received %s for %s. Waiting %.1f seconds before retry",
                    response.status_code,
                    url,
                    delay,
                )
                await self.extend_global_cooldown(delay)
                self.retry_delay_seconds = min(max(delay, self.retry_delay_seconds) * 1.5, 120.0)
                raise requests.RequestException(f"Rate limited: {url}")

            response.raise_for_status()
            self.retry_delay_seconds = 15.0
            if self.request_delay > 0:
                await asyncio.sleep(self.request_delay)
            return response.text

    def build_batch_parse_text(self, article_urls: List[str]) -> str:
        blocks = []
        for index, article_url in enumerate(article_urls):
            page_title = self.build_page_title(article_url)
            blocks.append(
                f'<div class="{BATCH_ARTICLE_CLASS}" data-index="{index}">'
                f"{{{{:{page_title}}}}}"
                "</div>"
            )
        return "\n".join(blocks)

    @backoff.on_exception(
        backoff.expo,
        requests.RequestException,
        max_tries=5,
        max_time=120,
    )
    async def fetch_batch_html(self, session: requests.Session, article_urls: List[str]) -> str:
        async with self._semaphore:
            await self.wait_for_global_cooldown()
            response = await asyncio.to_thread(
                session.post,
                self.api_url,
                data={
                    "action": "parse",
                    "contentmodel": "wikitext",
                    "prop": "text",
                    "format": "json",
                    "text": self.build_batch_parse_text(article_urls),
                },
                timeout=120,
            )

            if response.status_code in RATE_LIMIT_STATUS_CODES:
                delay = self.get_retry_delay_seconds(response)
                logging.warning(
                    "Received %s for batch of %s article(s). Waiting %.1f seconds before retry",
                    response.status_code,
                    len(article_urls),
                    delay,
                )
                await self.extend_global_cooldown(delay)
                self.retry_delay_seconds = min(max(delay, self.retry_delay_seconds) * 1.5, 120.0)
                raise requests.RequestException("Rate limited while fetching article batch")

            response.raise_for_status()
            payload = response.json()
            if "error" in payload:
                raise requests.RequestException(f"API parse error: {payload['error']}")
            try:
                html = payload["parse"]["text"]["*"]
            except KeyError as exc:
                raise requests.RequestException("API parse response did not contain HTML") from exc

            self.retry_delay_seconds = 15.0
            if self.request_delay > 0:
                await asyncio.sleep(self.request_delay)
            return html

    @backoff.on_exception(
        backoff.expo,
        requests.RequestException,
        max_tries=5,
        max_time=120,
    )
    async def fetch_article_wikitext(self, session: requests.Session, article_url: str) -> Optional[str]:
        page_title = self.build_page_title(article_url)
        async with self._semaphore:
            await self.wait_for_global_cooldown()
            response = await asyncio.to_thread(
                session.get,
                self.api_url,
                params={
                    "action": "query",
                    "titles": page_title,
                    "prop": "revisions",
                    "rvprop": "content",
                    "rvslots": "main",
                    "redirects": "1",
                    "format": "json",
                },
                timeout=30,
            )
            if response.status_code in RATE_LIMIT_STATUS_CODES:
                delay = self.get_retry_delay_seconds(response)
                await self.extend_global_cooldown(delay)
                raise requests.RequestException(f"Rate limited while fetching source for {article_url}")
            response.raise_for_status()
            if self.request_delay > 0:
                await asyncio.sleep(self.request_delay)

        payload = response.json()
        for page in payload.get("query", {}).get("pages", {}).values():
            if "missing" in page:
                return None
            revisions = page.get("revisions", [])
            if not revisions:
                return None
            return revisions[0].get("slots", {}).get("main", {}).get("*")
        return None

    @backoff.on_exception(
        backoff.expo,
        requests.RequestException,
        max_tries=5,
        max_time=120,
    )
    async def fetch_page_wikitexts(
        self,
        session: requests.Session,
        index_name: str,
        page_numbers: List[int],
    ) -> Dict[int, str]:
        page_numbers = sorted(set(page_numbers))
        titles = [f"Page:{index_name}/{page_number}" for page_number in page_numbers]
        page_texts: Dict[int, str] = {}

        for title_chunk in self.chunked(titles, 50):
            async with self._semaphore:
                await self.wait_for_global_cooldown()
                response = await asyncio.to_thread(
                    session.get,
                    self.api_url,
                    params={
                        "action": "query",
                        "titles": "|".join(title_chunk),
                        "prop": "revisions",
                        "rvprop": "content",
                        "rvslots": "main",
                        "format": "json",
                    },
                    timeout=60,
                )
                if response.status_code in RATE_LIMIT_STATUS_CODES:
                    delay = self.get_retry_delay_seconds(response)
                    await self.extend_global_cooldown(delay)
                    raise requests.RequestException(
                        f"Rate limited while fetching proofread pages for {index_name}"
                    )
                response.raise_for_status()
                if self.request_delay > 0:
                    await asyncio.sleep(self.request_delay)

            payload = response.json()
            for page in payload.get("query", {}).get("pages", {}).values():
                if "missing" in page:
                    continue
                title = page.get("title", "")
                match = re.search(r"/(\d+)$", title)
                if not match:
                    continue
                revisions = page.get("revisions", [])
                if not revisions:
                    continue
                page_texts[int(match.group(1))] = revisions[0].get("slots", {}).get("main", {}).get("*", "")

        return page_texts

    @staticmethod
    def parse_page_attrs(wikitext: str) -> Optional[Dict[str, str]]:
        match = PAGES_TAG_RE.search(wikitext)
        if not match:
            return None
        attrs: Dict[str, str] = {}
        for key, value in PAGE_ATTR_RE.findall(match.group("attrs")):
            attrs[key.lower()] = value.strip("\"'")
        return attrs

    @staticmethod
    def parse_page_numbers(attrs: Dict[str, str]) -> List[int]:
        if "include" in attrs:
            page_numbers = []
            for item in re.split(r"[\s,]+", attrs["include"].strip()):
                if not item:
                    continue
                if "-" in item:
                    start, end = item.split("-", 1)
                    page_numbers.extend(range(int(start), int(end) + 1))
                else:
                    page_numbers.append(int(item))
            return sorted(set(page_numbers))

        start_page = int(attrs["from"])
        end_page = int(attrs.get("to", attrs["from"]))
        return list(range(start_page, end_page + 1))

    @staticmethod
    def strip_noinclude(wikitext: str) -> str:
        return NOINCLUDE_RE.sub("", wikitext)

    @staticmethod
    def normalize_section_name(section_name: str) -> str:
        return WHITESPACE_RE.sub(" ", section_name).strip().lower()

    def section_matches_candidate(self, section_name: str, candidates: List[str]) -> bool:
        normalized_section = self.normalize_section_name(section_name)
        for candidate in candidates:
            normalized_candidate = self.normalize_section_name(candidate)
            if normalized_section == normalized_candidate:
                return True
            if normalized_candidate.startswith(f"{normalized_section},"):
                return True
            if normalized_candidate.startswith(f"{normalized_section} ("):
                return True
        return False

    @staticmethod
    def normalize_title_for_match(text: str) -> str:
        text = re.sub(r"\s+\([^)]*\)$", "", text)
        return re.sub(r"[^0-9a-z]+", "", text.lower())

    @staticmethod
    def edit_distance_at_most(left: str, right: str, max_distance: int) -> bool:
        if abs(len(left) - len(right)) > max_distance:
            return False

        previous = list(range(len(right) + 1))
        for left_index, left_char in enumerate(left, start=1):
            current = [left_index]
            row_min = current[0]
            for right_index, right_char in enumerate(right, start=1):
                insertion = current[right_index - 1] + 1
                deletion = previous[right_index] + 1
                substitution = previous[right_index - 1] + (left_char != right_char)
                value = min(insertion, deletion, substitution)
                current.append(value)
                row_min = min(row_min, value)
            if row_min > max_distance:
                return False
            previous = current

        return previous[-1] <= max_distance

    @staticmethod
    def decode_section_name(raw_name: str) -> str:
        return raw_name.strip().strip("\"'")

    @staticmethod
    def extract_named_section(wikitext: str, section_name: str) -> Optional[str]:
        escaped = re.escape(section_name)
        begin_re = re.compile(
            rf"<section\s+begin=(?:\"{escaped}\"|'{escaped}'|{escaped})\s*/?>",
            re.IGNORECASE,
        )
        end_re = re.compile(
            rf"<section\s+end=(?:\"{escaped}\"|'{escaped}'|{escaped})\s*/?>",
            re.IGNORECASE,
        )
        begin_match = begin_re.search(wikitext)
        if not begin_match:
            return None
        end_match = end_re.search(wikitext, begin_match.end())
        if not end_match:
            return wikitext[begin_match.end() :]
        return wikitext[begin_match.end() : end_match.start()]

    def extract_section_by_candidates(self, wikitext: str, candidates: List[str]) -> Optional[str]:
        for section_name in candidates:
            section_text = self.extract_named_section(wikitext, section_name)
            if section_text:
                return section_text

        for match in SECTION_BEGIN_RE.finditer(wikitext):
            section_name = self.decode_section_name(match.group(1))
            if not self.section_matches_candidate(section_name, candidates):
                continue
            section_text = self.extract_named_section(wikitext, section_name)
            if section_text:
                return section_text

        return None

    def iter_named_sections(self, wikitext: str) -> List[tuple[str, str]]:
        sections = []
        seen = set()
        for match in SECTION_BEGIN_RE.finditer(wikitext):
            section_name = self.decode_section_name(match.group(1))
            if section_name in seen:
                continue
            seen.add(section_name)
            section_text = self.extract_named_section(wikitext, section_name)
            if section_text:
                sections.append((section_name, section_text))
        return sections

    def find_section_by_article_title(self, wikitext: str, article_title: str) -> Optional[str]:
        title_key = self.normalize_title_for_match(article_title)
        if not title_key:
            return None

        for _section_name, section_text in self.iter_named_sections(wikitext):
            cleaned = self.clean_wikitext_fallback(section_text)
            if not cleaned:
                continue
            leading = re.split(r"[,;(]", cleaned, maxsplit=1)[0]
            leading_key = self.normalize_title_for_match(leading)
            if not leading_key:
                continue
            if leading_key == title_key:
                return section_text
            max_distance = 1 if max(len(leading_key), len(title_key)) < 12 else 2
            if self.edit_distance_at_most(leading_key, title_key, max_distance):
                return section_text

        return None

    @staticmethod
    def text_until_section_end(wikitext: str, section_name: str) -> str:
        escaped = re.escape(section_name)
        end_re = re.compile(
            SECTION_END_RE_TEMPLATE.format(name=escaped),
            re.IGNORECASE,
        )
        end_match = end_re.search(wikitext)
        if not end_match:
            return wikitext
        return wikitext[: end_match.start()]

    def clean_wikitext_fallback(self, wikitext: str) -> str:
        text = self.strip_noinclude(wikitext)
        text = SECTION_TAG_RE.sub("", text)
        text = re.sub(r"\[\[(?:File|Image):[^\]]+\]\]", "", text, flags=re.IGNORECASE)

        def replace_link(match: re.Match) -> str:
            target = match.group(1)
            label = match.group(2)
            if label is not None:
                return label
            return target.rsplit(":", 1)[-1]

        text = WIKI_LINK_RE.sub(replace_link, text)
        previous = None
        while previous != text:
            previous = text
            text = TEMPLATE_RE.sub("", text)
        text = HTML_TAG_RE.sub("", text)
        text = text.replace("'''", "").replace("''", "")
        return self.normalize_text(html_lib.unescape(text))

    async def recover_article_from_proofread_pages(
        self,
        session: requests.Session,
        article_url: str,
    ) -> Optional[str]:
        article_wikitext = await self.fetch_article_wikitext(session, article_url)
        if not article_wikitext:
            return None

        attrs = self.parse_page_attrs(article_wikitext)
        if not attrs:
            return None
        try:
            page_numbers = self.parse_page_numbers(attrs)
        except (KeyError, ValueError):
            return None

        index_name = attrs.get("index")
        if not index_name or not page_numbers:
            return None

        page_texts = await self.fetch_page_wikitexts(session, index_name, page_numbers)
        if not page_texts:
            return None

        candidate_sections = []
        for section_name in [attrs.get("onlysection"), attrs.get("fromsection"), self.build_title(article_url)]:
            if section_name and section_name not in candidate_sections:
                candidate_sections.append(section_name)

        if len(page_numbers) == 1:
            page_text = self.strip_noinclude(page_texts.get(page_numbers[0], ""))
            section_text = self.extract_section_by_candidates(
                page_text,
                candidate_sections,
            )
            if not section_text:
                section_text = self.find_section_by_article_title(page_text, self.build_title(article_url))
            if section_text:
                cleaned = self.clean_wikitext_fallback(section_text)
                if cleaned:
                    logging.info("Recovered %s from proofread page section", article_url)
                    return cleaned
            return None

        first_page = page_numbers[0]
        last_page = page_numbers[-1]
        page_blocks = []

        first_text = self.strip_noinclude(page_texts.get(first_page, ""))
        first_section_text = self.extract_section_by_candidates(first_text, candidate_sections)
        if not first_section_text:
            return None
        page_blocks.append(first_section_text)

        for page_number in page_numbers[1:-1]:
            page_blocks.append(self.strip_noinclude(page_texts.get(page_number, "")))

        last_text = self.strip_noinclude(page_texts.get(last_page, ""))
        end_section = attrs.get("tosection") or attrs.get("onlysection") or attrs.get("fromsection")
        if end_section:
            page_blocks.append(self.text_until_section_end(last_text, end_section))
        else:
            page_blocks.append(last_text)

        cleaned = self.clean_wikitext_fallback("\n".join(page_blocks))
        if cleaned:
            logging.info("Recovered %s from proofread page range", article_url)
            return cleaned

        return None

    @staticmethod
    def page_exists(html: Optional[str]) -> bool:
        if not html:
            return False
        soup = BeautifulSoup(html, "lxml")
        return "Wikisource does not have a text with this exact name" not in soup.get_text()

    def extract_part_links(self, html: str) -> List[str]:
        soup = BeautifulSoup(html, "lxml")
        table = soup.select_one("div.mw-parser-output table.wikitable")
        if table is None:
            logging.warning("No wikitable found while parsing part page")
            return []

        links: List[str] = []
        seen = set()
        for link in table.select("a[href]"):
            href = link.get("href", "")
            full_url = urljoin(self.site_root, href)
            parsed_url = urlparse(full_url)
            if parsed_url.netloc != urlparse(self.site_root).netloc:
                continue
            if not parsed_url.path.startswith(self.article_prefix):
                continue
            if any(
                blocked in parsed_url.path
                for blocked in [
                    "/Vol_",
                    "/Volume_",
                    "Table_of_contributors",
                    "Project_Disclaimer",
                ]
            ):
                continue

            if full_url in seen:
                continue

            seen.add(full_url)
            links.append(full_url)

        return links

    def extract_article_text(self, container: Tag) -> str:
        for node in container.select("span.pagenum, span.ws-pagenum, span.pagenum-inner"):
            node.decompose()

        blocks: List[str] = []
        current_parts: List[str] = []

        def flush_current():
            if current_parts:
                text = self.normalize_text(" ".join(current_parts))
                if text:
                    blocks.append(text)
                current_parts.clear()

        for child in container.children:
            if isinstance(child, NavigableString):
                text = self.normalize_text(str(child))
                if text:
                    current_parts.append(text)
                continue

            if not isinstance(child, Tag):
                continue

            if child.name in {"style", "figure", "table", "hr", "link"}:
                flush_current()
                continue

            text = self.normalize_text(child.get_text(" ", strip=True))
            if not text:
                continue

            if child.name in {"p", "ul", "ol", "blockquote", "div"}:
                flush_current()
                current_parts.append(text)
            else:
                current_parts.append(text)

        flush_current()
        if blocks:
            return "\n\n".join(blocks)

        return self.normalize_text(container.get_text(" ", strip=True))

    def pick_article_containers(self, soup: BeautifulSoup) -> List[Tag]:
        containers = soup.select("div.prp-pages-output")
        if containers:
            non_empty_containers = [
                container for container in containers if self.extract_article_text(container)
            ]
            if non_empty_containers:
                return non_empty_containers

        fallback = soup.find("div", {"class": "mw-parser-output"})
        if fallback is None:
            return []

        for selector in [
            "div.ws-noexport",
            "div.ws-header",
            "div.prp-pages-output",
            "div.printfooter",
            "style",
            "table.wikitable",
        ]:
            for node in fallback.select(selector):
                node.decompose()
        for comment in fallback.find_all(string=lambda text: isinstance(text, Comment)):
            comment.extract()
        return [fallback]

    def parse_article(self, html: str, url: str, volume: int, part: int) -> Optional[ArticleRecord]:
        soup = BeautifulSoup(html, "lxml")
        article_containers = self.pick_article_containers(soup)
        if not article_containers:
            logging.warning("No article body found for %s", url)
            return None

        blocks = [self.extract_article_text(container) for container in article_containers]
        blocks = [block for block in blocks if block]
        if not blocks:
            logging.warning("Empty content after parsing %s", url)
            return None
        content = "\n\n".join(blocks)

        return ArticleRecord(
            url=url,
            title=self.build_title(url),
            slug=self.build_slug(url),
            content=content,
            timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
            volume=volume,
            part=part,
        )

    async def write_article(self, article: ArticleRecord):
        part_dir = self.save_dir / f"volume_{article.volume:02d}" / f"part_{article.part:02d}"
        part_dir.mkdir(parents=True, exist_ok=True)
        target_path = part_dir / f"{article.slug}.json"
        async with aiofiles.open(target_path, "w", encoding="utf-8") as handle:
            await handle.write(json.dumps(asdict(article), ensure_ascii=False, indent=2))

    async def scrape_article(
        self,
        session: requests.Session,
        article_url: str,
        volume: int,
        part: int,
    ) -> str:
        if article_url in self.scraped_urls["articles"]:
            return "done"

        try:
            html = await self.fetch_html(session, article_url)
        except Exception as exc:
            logging.error("Error fetching article %s: %s", article_url, exc)
            return "retry"
        if not html:
            logging.error("Article page was not found: %s", article_url)
            return "missing"

        article = self.parse_article(html, article_url, volume, part)
        if article is None:
            try:
                recovered_content = await self.recover_article_from_proofread_pages(session, article_url)
            except requests.RequestException as exc:
                logging.warning("Transient recovery failure for %s: %s", article_url, exc)
                return "retry"
            except Exception as exc:
                logging.error("Error recovering article %s: %s", article_url, exc)
                return "parse_failed"
            if not recovered_content:
                return "parse_failed"
            article = ArticleRecord(
                url=article_url,
                title=self.build_title(article_url),
                slug=self.build_slug(article_url),
                content=recovered_content,
                timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
                volume=volume,
                part=part,
            )

        await self.write_article(article)
        self.scraped_urls["articles"].add(article_url)
        self._unsaved_article_updates += 1
        await self.maybe_flush_progress()
        await self.progress.increment()

        if self.progress_bar is not None:
            self.progress_bar.update(1)
        return "done"

    async def scrape_article_batch(
        self,
        session: requests.Session,
        article_urls: List[str],
        volume: int,
        part: int,
    ) -> List[str]:
        if len(article_urls) == 1:
            return [await self.scrape_article(session, article_urls[0], volume, part)]

        try:
            html = await self.fetch_batch_html(session, article_urls)
        except Exception as exc:
            logging.error("Error fetching batch of %s article(s): %s", len(article_urls), exc)
            return ["retry"] * len(article_urls)

        soup = BeautifulSoup(html, "lxml")
        wrappers = {
            int(wrapper.get("data-index")): wrapper
            for wrapper in soup.select(f"div.{BATCH_ARTICLE_CLASS}[data-index]")
            if str(wrapper.get("data-index")).isdigit()
        }

        statuses = []
        for index, article_url in enumerate(article_urls):
            if article_url in self.scraped_urls["articles"]:
                statuses.append("done")
                continue

            wrapper = wrappers.get(index)
            if wrapper is None:
                logging.warning("No batch wrapper found for %s", article_url)
                statuses.append("parse_failed")
                continue

            article = self.parse_article(str(wrapper), article_url, volume, part)
            if article is None:
                statuses.append("parse_failed")
                continue

            await self.write_article(article)
            self.scraped_urls["articles"].add(article_url)
            self._unsaved_article_updates += 1
            await self.progress.increment()

            if self.progress_bar is not None:
                self.progress_bar.update(1)
            statuses.append("done")

        await self.maybe_flush_progress()
        return statuses

    async def scrape_pending_articles(
        self,
        session: requests.Session,
        pending_urls: List[str],
        volume: int,
        part: int,
    ):
        remaining_urls = pending_urls
        retry_attempt = 0
        while remaining_urls:
            retry_urls = []
            fatal_failures = []

            for chunk in self.chunked(remaining_urls, self.article_batch_size):
                statuses = await self.scrape_article_batch(session, chunk, volume, part)
                for url, status in zip(chunk, statuses):
                    if status == "done":
                        continue
                    if status == "retry":
                        retry_urls.append(url)
                        continue

                    # A batched parse can occasionally lose a wrapper because of malformed
                    # transcluded HTML. Fall back to the single-page render path before failing.
                    fallback_status = await self.scrape_article(session, url, volume, part)
                    if fallback_status == "done":
                        continue
                    if fallback_status == "retry":
                        retry_urls.append(url)
                        continue
                    fatal_failures.append((url, fallback_status))

            await self.maybe_flush_progress(force=True)

            if fatal_failures:
                details = ", ".join(f"{url} ({status})" for url, status in fatal_failures[:10])
                raise RuntimeError(f"Fatal article failures: {details}")

            if not retry_urls:
                break

            retry_attempt += 1
            logging.warning(
                "Retrying %s article(s) for volume %s part %s after batch attempt %s",
                len(retry_urls),
                volume,
                part,
                retry_attempt,
            )
            await asyncio.sleep(min(self.retry_delay_seconds, 120.0))
            remaining_urls = retry_urls

    async def scrape_part(self, session: requests.Session, volume: int, part: int) -> Optional[List[str]]:
        part_url = f"{self.base_url}/Vol_{volume}:{part}"
        logging.info("Checking part URL: %s", part_url)
        html = await self.fetch_html(session, part_url)
        if not self.page_exists(html):
            return None

        article_urls = self.extract_part_links(html)
        if self.max_articles_per_part is not None:
            article_urls = article_urls[: self.max_articles_per_part]

        self.scraped_urls["parts"].add(part_url)
        await self.maybe_flush_progress(force=True)
        return article_urls

    def first_part_for_volume(self, volume: int) -> int:
        if self.start_part is not None and volume == self.start_volume:
            return self.start_part
        return 1

    def part_is_past_limit(self, volume: int, part: int) -> bool:
        if self.max_parts_per_volume is not None:
            first_part = self.first_part_for_volume(volume)
            if (part - first_part + 1) > self.max_parts_per_volume:
                return True
        if self.end_part is not None and volume == self.end_volume and part > self.end_part:
            return True
        return False

    async def scrape_volume(self, session: requests.Session, volume: int):
        self.progress.current_volume = volume
        part = self.first_part_for_volume(volume)
        while True:
            if self.part_is_past_limit(volume, part):
                break

            self.progress.current_part = part
            try:
                article_urls = await self.scrape_part(session, volume, part)
            except Exception as exc:
                logging.error("Error scraping volume %s part %s: %s", volume, part, exc)
                await asyncio.sleep(self.retry_delay_seconds)
                continue

            if not article_urls:
                break

            pending_urls = [url for url in article_urls if url not in self.scraped_urls["articles"]]
            self.progress.total_articles += len(pending_urls)
            if self.progress_bar is not None:
                self.progress_bar.total = self.progress.total_articles
                self.progress_bar.refresh()

            if pending_urls:
                await self.scrape_pending_articles(session, pending_urls, volume, part)

            part += 1

    async def print_stats(self):
        print("\nCurrent Progress:")
        for key, value in self.progress.snapshot().items():
            print(f"{key}: {value}")
        print("-" * 50)

    async def run(self):
        print("Starting Britannica scraper...")
        async with self.session() as session:
            self.progress_bar = tqdm_asyncio(total=0, dynamic_ncols=True, unit="article")
            try:
                for volume in range(self.start_volume, self.end_volume + 1):
                    logging.info("Processing volume %s", volume)
                    await self.scrape_volume(session, volume)
                    await self.print_stats()
                await self.maybe_flush_progress(force=True)
            finally:
                self.progress_bar.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Scrape the 1911 Encyclopaedia Britannica from Wikisource.")
    parser.add_argument(
        "--save-dir",
        default="britannica_data",
        help="Directory where raw article JSON files will be written.",
    )
    parser.add_argument("--start-volume", type=int, default=1, help="First volume to scrape.")
    parser.add_argument("--end-volume", type=int, default=28, help="Last volume to scrape.")
    parser.add_argument(
        "--start-part",
        type=int,
        default=None,
        help="Optional first part within the first volume.",
    )
    parser.add_argument(
        "--end-part",
        type=int,
        default=None,
        help="Optional last part within the last volume.",
    )
    parser.add_argument(
        "--concurrent-requests",
        type=int,
        default=4,
        help="Maximum simultaneous fetches.",
    )
    parser.add_argument(
        "--request-delay",
        type=float,
        default=0.35,
        help="Delay applied per request slot in seconds.",
    )
    parser.add_argument(
        "--progress-save-every",
        type=int,
        default=25,
        help="Flush scraper progress to disk after this many new articles.",
    )
    parser.add_argument(
        "--max-parts-per-volume",
        type=int,
        default=None,
        help="Optional cap for smoke tests.",
    )
    parser.add_argument(
        "--max-articles-per-part",
        type=int,
        default=None,
        help="Optional cap for smoke tests.",
    )
    parser.add_argument(
        "--progress-file",
        default=None,
        help="Optional custom progress file path. Useful for sharded runs.",
    )
    parser.add_argument(
        "--article-batch-size",
        type=int,
        default=20,
        help=(
            "Number of article transclusions to parse per MediaWiki API request. "
            "Use 1 to fall back to one rendered page request per article."
        ),
    )
    return parser.parse_args()


async def main():
    args = parse_args()
    scraper = BritannicaScraper(
        save_dir=Path(args.save_dir),
        start_volume=args.start_volume,
        end_volume=args.end_volume,
        start_part=args.start_part,
        end_part=args.end_part,
        concurrent_requests=args.concurrent_requests,
        request_delay=args.request_delay,
        progress_save_every=args.progress_save_every,
        max_parts_per_volume=args.max_parts_per_volume,
        max_articles_per_part=args.max_articles_per_part,
        progress_file=Path(args.progress_file) if args.progress_file else None,
        article_batch_size=args.article_batch_size,
    )
    await scraper.run()


if __name__ == "__main__":
    asyncio.run(main())
