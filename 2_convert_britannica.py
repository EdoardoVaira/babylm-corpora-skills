import argparse
import json
import re
from pathlib import Path

from tqdm import tqdm


ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff]")
WHITESPACE_RE = re.compile(r"\s+")
SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([,.;:!?])")
SPACE_AFTER_OPEN_PAREN_RE = re.compile(r"([(\[])\s+")
SPACE_BEFORE_CLOSE_PAREN_RE = re.compile(r"\s+([)\]])")


def normalize_text(text: str) -> str:
    text = ZERO_WIDTH_RE.sub("", text)
    text = SPACE_BEFORE_PUNCT_RE.sub(r"\1", text)
    text = SPACE_AFTER_OPEN_PAREN_RE.sub(r"\1", text)
    text = SPACE_BEFORE_CLOSE_PAREN_RE.sub(r"\1", text)
    text = WHITESPACE_RE.sub(" ", text)
    return text.strip()


def extract_clean_content(text: str) -> str:
    if not text:
        return ""

    text = normalize_text(text)

    # Legacy support for the old repo's noisier raw HTML extraction.
    if "1911 Encyclopædia Britannica" in text and text.count("Volume") >= 2:
        parts = text.split("Volume")
        candidate = parts[2]
        candidate = candidate.split("—", 1)[-1] if "—" in candidate else candidate
        candidate = normalize_text(candidate)
        if candidate:
            return candidate

    return text


def convert_dataset(source_dir: Path, target_dir: Path) -> tuple[int, int]:
    json_files = sorted(source_dir.rglob("*.json"))
    converted = 0
    empty = 0

    print(f"Found {len(json_files)} JSON files in {source_dir}")
    for json_path in tqdm(json_files, desc="Converting Britannica JSON"):
        with open(json_path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)

        content = extract_clean_content(payload.get("content", ""))
        if not content:
            empty += 1
            continue

        relative_path = json_path.relative_to(source_dir).with_suffix(".txt")
        target_path = target_dir / relative_path
        target_path.parent.mkdir(parents=True, exist_ok=True)
        with open(target_path, "w", encoding="utf-8") as handle:
            handle.write(content)
        converted += 1

    return converted, empty


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert Britannica JSON files into plain text files.")
    parser.add_argument("--source-dir", default="britannica_data", help="Raw JSON directory.")
    parser.add_argument("--target-dir", default="britannica_txt", help="Output text directory.")
    return parser.parse_args()


def main():
    args = parse_args()
    converted, empty = convert_dataset(Path(args.source_dir), Path(args.target_dir))
    print("Conversion complete.")
    print(f"Files converted: {converted}")
    print(f"Files skipped because content was empty: {empty}")


if __name__ == "__main__":
    main()
