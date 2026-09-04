import argparse
import json
import re
from pathlib import Path
from statistics import mean, median
from typing import Optional

from transformers import GPT2TokenizerFast


DOC_RE = re.compile(r"<s>\s*(.*?)\s*</s>", re.S)
SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
WORD_RE = re.compile(r"\b\w+(?:[-']\w+)?\b", re.UNICODE)


def percentile(values: list[int], q: float) -> int:
    if not values:
        return 0
    values = sorted(values)
    index = min(len(values) - 1, round((len(values) - 1) * q))
    return values[index]


def split_docs(text: str) -> list[str]:
    docs = [match.group(1).strip() for match in DOC_RE.finditer(text)]
    if docs:
        return docs
    return [text.replace("<s>", "").replace("</s>", "").strip()]


def sample_doc(docs: list[str], min_words: int = 12, max_words: int = 45) -> str:
    for doc in docs:
        words = doc.split()
        if min_words <= len(words) <= max_words:
            return " ".join(words)
    for doc in docs:
        words = doc.split()
        if len(words) >= min_words:
            suffix = "..." if len(words) > max_words else ""
            return " ".join(words[:max_words]) + suffix
    return ""


def compute_stats(
    corpus: str,
    budget: str,
    train_path: Path,
    tokenizer_path: Optional[Path],
    bpe_tokens: Optional[int],
) -> dict:
    text = train_path.read_text(encoding="utf-8")
    docs = split_docs(text)
    doc_lens = [len(doc.split()) for doc in docs]
    word_count = sum(doc_lens)

    sentence_lens = []
    for doc in docs:
        for sentence in SENT_SPLIT_RE.split(doc):
            length = len(sentence.strip().split())
            if length:
                sentence_lens.append(length)

    word_types = {
        word
        for doc in docs
        for word in WORD_RE.findall(doc.lower())
    }

    if bpe_tokens is None:
        if tokenizer_path is None:
            raise ValueError("Either tokenizer_path or bpe_tokens must be provided.")
        tokenizer = GPT2TokenizerFast(tokenizer_file=str(tokenizer_path))
        tokenizer.bos_token = "<s>"
        tokenizer.eos_token = "</s>"
        tokenizer.pad_token = "<pad>"
        bpe_tokens = len(tokenizer.encode(text))

    return {
        "corpus": corpus,
        "budget": budget,
        "docs": len(docs),
        "words": word_count,
        "mean_doc_words": mean(doc_lens),
        "median_doc_words": median(doc_lens),
        "p90_doc_words": percentile(doc_lens, 0.9),
        "sentences": len(sentence_lens),
        "mean_sentence_words": mean(sentence_lens),
        "median_sentence_words": median(sentence_lens),
        "word_types": len(word_types),
        "types_per_10k_words": len(word_types) / (word_count / 10_000),
        "bpe_tokens": bpe_tokens,
        "tokens_per_word": bpe_tokens / word_count,
        "sample": sample_doc(docs),
    }


def parse_specs(specs: list[str]) -> list[tuple[str, str, Path, Optional[Path], Optional[int]]]:
    parsed = []
    for spec in specs:
        parts = spec.split("::")
        if len(parts) not in (4, 5):
            raise ValueError(
                "Each --spec must have form corpus::budget::train_path::tokenizer_path "
                "or corpus::budget::train_path::tokenizer_path::bpe_tokens"
            )
        corpus, budget, train_path, tokenizer_path = parts[:4]
        bpe_tokens = int(parts[4]) if len(parts) == 5 and parts[4] else None
        parsed.append((corpus, budget, Path(train_path), Path(tokenizer_path) if tokenizer_path else None, bpe_tokens))
    return parsed


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute descriptive stats for prepared corpus splits.")
    parser.add_argument("--spec", action="append", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    rows = [
        compute_stats(corpus, budget, train_path, tokenizer_path, bpe_tokens)
        for corpus, budget, train_path, tokenizer_path, bpe_tokens in parse_specs(args.spec)
    ]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(json.dumps(rows, indent=2))
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
