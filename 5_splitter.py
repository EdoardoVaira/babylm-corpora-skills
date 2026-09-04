import argparse
import random
from pathlib import Path

import regex as re
from tqdm import tqdm


ARTICLE_SEPARATOR_RE = re.compile(r"\n\s*\n+")


def count_words(text: str) -> int:
    return len(text.split())


def split_into_articles(text: str) -> list[str]:
    return [article.strip() for article in ARTICLE_SEPARATOR_RE.split(text) if article.strip()]


def parse_word_target(value: str | None) -> int | None:
    if value is None:
        return None
    if value.lower() == "remaining":
        return None
    target = int(value.replace("_", ""))
    if target < 0:
        raise ValueError("Word targets must be non-negative.")
    return target


def format_for_llm(articles: list[str]) -> str:
    if not articles:
        return ""
    return f"<s> {' </s> <s> '.join(articles)} </s>\n"


def take_until_target(
    indices: list[int],
    word_counts: list[int],
    target_words: int,
    desc: str,
) -> tuple[list[int], int, list[int]]:
    selected: list[int] = []
    current_words = 0

    with tqdm(total=target_words, desc=desc, unit="words") as progress:
        for idx in indices:
            if current_words >= target_words:
                break
            previous_words = current_words
            current_words += word_counts[idx]
            selected.append(idx)
            progress.update(min(current_words, target_words) - min(previous_words, target_words))

    if current_words < target_words:
        raise ValueError(
            f"Could only select {current_words:,} words for {desc}; requested {target_words:,}."
        )

    return selected, current_words, indices[len(selected) :]


def ordered_articles(articles: list[str], indices: list[int], output_order: str) -> list[str]:
    if output_order == "source":
        indices = sorted(indices)
    return [articles[idx] for idx in indices]


def create_splits(
    articles: list[str],
    train_target: int | None,
    val_target: int,
    seed: int,
    selection: str,
    output_order: str,
) -> tuple[list[str], list[str], int, int, int]:
    word_counts = [count_words(article) for article in articles]
    indices = list(range(len(articles)))

    if selection == "random":
        rng = random.Random(seed)
        rng.shuffle(indices)

    if train_target is None:
        val_indices, actual_val_words, remaining = take_until_target(
            indices, word_counts, val_target, "Creating validation set"
        )
        train_indices = remaining
        actual_train_words = sum(word_counts[idx] for idx in train_indices)
        unused_words = 0
    else:
        train_indices, actual_train_words, remaining = take_until_target(
            indices, word_counts, train_target, "Creating training set"
        )
        val_indices, actual_val_words, unused_indices = take_until_target(
            remaining, word_counts, val_target, "Creating validation set"
        )
        unused_words = sum(word_counts[idx] for idx in unused_indices)

    train_articles = ordered_articles(articles, train_indices, output_order)
    val_articles = ordered_articles(articles, val_indices, output_order)
    return train_articles, val_articles, actual_train_words, actual_val_words, unused_words


def prompt_for_target(label: str) -> str:
    return input(f"{label} words? Use an integer or 'remaining': ").strip()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Split the cleaned Britannica corpus into train/val files.")
    parser.add_argument("--input-file", default="encyclopedia_cleaned.txt", help="Cleaned corpus file.")
    parser.add_argument("--output-dir", default="corpus_split", help="Directory for train.txt and val.txt.")
    parser.add_argument(
        "--train-words",
        default=None,
        help="Training target word count, or 'remaining' to use all articles not selected for validation.",
    )
    parser.add_argument("--val-words", default=None, help="Validation target word count.")
    parser.add_argument("--seed", type=int, default=42, help="Seed used for random article selection.")
    parser.add_argument(
        "--selection",
        choices=("random", "sequential"),
        default="random",
        help="Select articles randomly or in source order.",
    )
    parser.add_argument(
        "--output-order",
        choices=("sampled", "source"),
        default="sampled",
        help="Write selected articles in sampled order or original source order.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_file = Path(args.input_file)
    output_dir = Path(args.output_dir)

    if not input_file.exists():
        raise FileNotFoundError(f"Input file not found: {input_file}")

    train_words_arg = args.train_words if args.train_words is not None else prompt_for_target("Training")
    val_words_arg = args.val_words if args.val_words is not None else prompt_for_target("Validation")
    train_target = parse_word_target(train_words_arg)
    val_target = parse_word_target(val_words_arg)
    if val_target is None:
        raise ValueError("Validation target must be an integer.")

    print("Reading input file...")
    text = input_file.read_text(encoding="utf-8")
    articles = split_into_articles(text)
    total_words = count_words(text)
    print(f"Input articles: {len(articles):,}")
    print(f"Total words in corpus: {total_words:,}")

    train_articles, val_articles, actual_train_words, actual_val_words, unused_words = create_splits(
        articles,
        train_target,
        val_target,
        args.seed,
        args.selection,
        args.output_order,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "train.txt").write_text(format_for_llm(train_articles), encoding="utf-8")
    (output_dir / "val.txt").write_text(format_for_llm(val_articles), encoding="utf-8")

    print("Split complete.")
    print(f"Training: {len(train_articles):,} articles, {actual_train_words:,} words")
    print(f"Validation: {len(val_articles):,} articles, {actual_val_words:,} words")
    print(f"Unused: {unused_words:,} words")
    print(f"Output directory: {output_dir}")


if __name__ == "__main__":
    main()
