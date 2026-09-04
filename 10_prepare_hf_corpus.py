import argparse
import json
from pathlib import Path

from datasets import load_dataset
from tqdm import tqdm


def count_words(text: str) -> int:
    return len(text.split())


def normalize_text(text: str) -> str:
    return " ".join(text.split())


def format_for_llm(documents: list[str]) -> str:
    if not documents:
        return ""
    return f"<s> {' </s> <s> '.join(documents)} </s>\n"


def take_until_target(rows, text_column: str, target_words: int, desc: str) -> tuple[list[str], int, int]:
    documents: list[str] = []
    current_words = 0
    consumed_rows = 0

    with tqdm(total=target_words, desc=desc, unit="words") as progress:
        for row in rows:
            consumed_rows += 1
            text = normalize_text(row[text_column])
            if not text:
                continue

            previous_words = current_words
            current_words += count_words(text)
            documents.append(text)
            progress.update(min(current_words, target_words) - min(previous_words, target_words))

            if current_words >= target_words:
                break

    if current_words < target_words:
        raise ValueError(
            f"Could only collect {current_words:,} words for {desc}; requested {target_words:,}."
        )

    return documents, current_words, consumed_rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare matched train/validation text splits from a Hugging Face text dataset."
    )
    parser.add_argument("--dataset", required=True, help="Hugging Face dataset name.")
    parser.add_argument("--split", default="train", help="Dataset split name.")
    parser.add_argument("--text-column", default="text", help="Text column to export.")
    parser.add_argument("--output-dir", required=True, help="Directory for train.txt, val.txt, manifest.json.")
    parser.add_argument("--train-words", type=int, required=True, help="Target train-word budget.")
    parser.add_argument("--val-words", type=int, required=True, help="Target validation-word budget.")
    parser.add_argument("--seed", type=int, default=42, help="Shuffle seed when using random selection.")
    parser.add_argument(
        "--selection",
        choices=("random", "sequential"),
        default="random",
        help="Whether to traverse the source dataset in shuffled or source order.",
    )
    parser.add_argument(
        "--cache-dir",
        default=None,
        help="Optional Hugging Face datasets cache dir.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)

    print(f"Loading dataset: {args.dataset} [{args.split}]")
    dataset = load_dataset(args.dataset, split=args.split, cache_dir=args.cache_dir)
    if args.text_column not in dataset.column_names:
        raise ValueError(
            f"Column '{args.text_column}' not found in dataset. Available columns: {dataset.column_names}"
        )

    if args.selection == "random":
        dataset = dataset.shuffle(seed=args.seed)

    print(f"Examples available: {len(dataset):,}")

    row_iterator = iter(dataset)

    train_docs, train_words, train_rows = take_until_target(
        row_iterator,
        args.text_column,
        args.train_words,
        "Creating training set",
    )

    val_docs, val_words, val_rows = take_until_target(
        row_iterator,
        args.text_column,
        args.val_words,
        "Creating validation set",
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "train.txt").write_text(format_for_llm(train_docs), encoding="utf-8")
    (output_dir / "val.txt").write_text(format_for_llm(val_docs), encoding="utf-8")

    manifest = {
        "dataset": args.dataset,
        "split": args.split,
        "text_column": args.text_column,
        "selection": args.selection,
        "seed": args.seed,
        "train_target_words": args.train_words,
        "train_actual_words": train_words,
        "train_documents": len(train_docs),
        "validation_target_words": args.val_words,
        "validation_actual_words": val_words,
        "validation_documents": len(val_docs),
        "source_examples_available": len(dataset),
        "source_examples_consumed": train_rows + val_rows,
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("Split complete.")
    print(f"Training: {len(train_docs):,} documents, {train_words:,} words")
    print(f"Validation: {len(val_docs):,} documents, {val_words:,} words")
    print(f"Output directory: {output_dir}")


if __name__ == "__main__":
    main()
