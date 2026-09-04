import argparse
import re
from pathlib import Path

from tqdm import tqdm


WHITESPACE_RE = re.compile(r"\s+")


def numeric_suffix(path: Path) -> int:
    match = re.search(r"_(\d+)", path.name)
    return int(match.group(1)) if match else 0


def normalize_text(text: str) -> str:
    return WHITESPACE_RE.sub(" ", text).strip()


def combine_text_tree(source_dir: Path, output_path: Path) -> tuple[int, int]:
    volume_dirs = sorted([path for path in source_dir.iterdir() if path.is_dir()], key=numeric_suffix)
    txt_files = []
    for volume_dir in volume_dirs:
        part_dirs = sorted([path for path in volume_dir.iterdir() if path.is_dir()], key=numeric_suffix)
        for part_dir in part_dirs:
            txt_files.extend(sorted(part_dir.glob("*.txt")))

    processed = 0
    errors = 0
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as out_handle:
        for txt_file in tqdm(txt_files, desc="Combining Britannica text"):
            try:
                text = txt_file.read_text(encoding="utf-8")
                cleaned = normalize_text(text)
                if not cleaned:
                    continue
                out_handle.write(cleaned)
                out_handle.write("\n\n")
                processed += 1
            except Exception:
                errors += 1

    return processed, errors


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Combine Britannica text files into one corpus file.")
    parser.add_argument("--source-dir", default="britannica_txt", help="Directory containing text files.")
    parser.add_argument(
        "--output-file",
        default="combined_encyclopedia.txt",
        help="Path for the combined corpus.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    processed, errors = combine_text_tree(Path(args.source_dir), Path(args.output_file))
    print("Combine complete.")
    print(f"Files processed: {processed}")
    print(f"Files with errors: {errors}")


if __name__ == "__main__":
    main()
