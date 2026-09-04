import argparse
import unicodedata
from pathlib import Path

import regex as re
from tqdm import tqdm


ARTICLE_SEPARATOR_RE = re.compile(r"\n\s*\n+")
ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\ufeff]")
CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
HORIZONTAL_WHITESPACE_RE = re.compile(r"[^\S\n]+")
DOUBLE_QUOTE_RE = re.compile(r"[\u201c\u201d\u2033\u00ab\u00bb\u2039\u203a]")
APOSTROPHE_RE = re.compile(r"[\u2018\u2019\u201a\u201b\u2032`\u00b4]")
DASH_RE = re.compile(r"[\u2012-\u2015]")
NUMERIC_REFERENCE_RE = re.compile(r"\[(?:\d{1,4})\]")
QV_REFERENCE_RE = re.compile(r"\([^)]*(?:q\.v\.|cf\.)[^)]*\)", re.IGNORECASE)
SPACE_BEFORE_PUNCT_RE = re.compile(r"[^\S\n]+([,.;:!?%)\]])")
SPACE_AFTER_OPEN_RE = re.compile(r"([(\[])[^\S\n]+")
MULTIPLE_NEWLINES_RE = re.compile(r"\n{3,}")


def split_articles(text: str) -> list[str]:
    return [article.strip() for article in ARTICLE_SEPARATOR_RE.split(text) if article.strip()]


def count_words(text: str) -> int:
    return len(text.split())


def clean_article(text: str, remove_references: bool = True) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = ZERO_WIDTH_RE.sub("", text)
    text = CONTROL_RE.sub("", text)
    text = DOUBLE_QUOTE_RE.sub('"', text)
    text = APOSTROPHE_RE.sub("'", text)
    text = DASH_RE.sub("-", text)

    if remove_references:
        text = NUMERIC_REFERENCE_RE.sub("", text)
        text = QV_REFERENCE_RE.sub("", text)

    text = HORIZONTAL_WHITESPACE_RE.sub(" ", text)
    text = SPACE_BEFORE_PUNCT_RE.sub(r"\1", text)
    text = SPACE_AFTER_OPEN_RE.sub(r"\1", text)
    text = MULTIPLE_NEWLINES_RE.sub("\n\n", text)
    return text.strip()


def clean_corpus(input_path: Path, output_path: Path, remove_references: bool = True) -> tuple[int, int, int]:
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    raw_text = input_path.read_text(encoding="utf-8")
    articles = split_articles(raw_text)
    if not articles:
        raise ValueError(f"No articles found in {input_path}")

    cleaned_articles = []
    for article in tqdm(articles, desc="Cleaning articles"):
        cleaned = clean_article(article, remove_references=remove_references)
        if cleaned:
            cleaned_articles.append(cleaned)

    if len(cleaned_articles) != len(articles):
        raise ValueError(
            f"Cleanup changed article count from {len(articles)} to {len(cleaned_articles)}."
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n\n".join(cleaned_articles) + "\n", encoding="utf-8")

    return len(cleaned_articles), count_words(raw_text), count_words("\n\n".join(cleaned_articles))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Clean the combined Britannica corpus.")
    parser.add_argument("--input-file", default="combined_encyclopedia.txt", help="Combined corpus file.")
    parser.add_argument("--output-file", default="encyclopedia_cleaned.txt", help="Cleaned corpus output file.")
    parser.add_argument(
        "--keep-reference-markers",
        action="store_true",
        help="Keep bracketed numeric references and q.v./cf. parenthetical references.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    article_count, input_words, output_words = clean_corpus(
        Path(args.input_file),
        Path(args.output_file),
        remove_references=not args.keep_reference_markers,
    )
    print("Cleanup complete.")
    print(f"Articles preserved: {article_count}")
    print(f"Input words: {input_words:,}")
    print(f"Output words: {output_words:,}")


if __name__ == "__main__":
    main()
