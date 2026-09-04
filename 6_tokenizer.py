import argparse
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers
from tokenizers.normalizers import NFKC
from transformers import GPT2TokenizerFast


SPECIAL_TOKENS = ["<pad>", "<s>", "</s>"]


def build_tokenizer() -> Tokenizer:
    tokenizer = Tokenizer(models.BPE())
    tokenizer.normalizer = NFKC()
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=True)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.post_processor = processors.ByteLevel(trim_offsets=True)
    return tokenizer


def smoke_test_tokenizer(tokenizer_path: Path) -> None:
    tokenizer = GPT2TokenizerFast(tokenizer_file=str(tokenizer_path))
    tokenizer.pad_token = "<pad>"
    tokenizer.bos_token = "<s>"
    tokenizer.eos_token = "</s>"

    missing_tokens = [token for token in SPECIAL_TOKENS if tokenizer.convert_tokens_to_ids(token) is None]
    if missing_tokens:
        raise ValueError(f"Tokenizer is missing required special tokens: {missing_tokens}")

    sample = "<s> Britannica was a dictionary of arts and sciences. </s>"
    encoded = tokenizer.encode(sample)
    if not encoded:
        raise ValueError("Tokenizer produced no tokens for the smoke-test sample.")

    decoded = tokenizer.decode(encoded, skip_special_tokens=False)
    if "Britannica" not in decoded or "sciences" not in decoded:
        raise ValueError("Tokenizer decode smoke test failed.")

    print("Tokenizer smoke test passed.")
    print(f"Vocabulary size: {tokenizer.vocab_size:,}")
    print(f"Special token ids: {[tokenizer.convert_tokens_to_ids(token) for token in SPECIAL_TOKENS]}")


def train_tokenizer(corpus_path: Path, output_path: Path, vocab_size: int, min_frequency: int) -> None:
    if not corpus_path.exists():
        raise FileNotFoundError(f"Training corpus not found: {corpus_path}")

    tokenizer = build_tokenizer()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=SPECIAL_TOKENS,
    )

    print("Training tokenizer...")
    tokenizer.train([str(corpus_path)], trainer)

    missing_tokens = [token for token in SPECIAL_TOKENS if tokenizer.token_to_id(token) is None]
    if missing_tokens:
        raise ValueError(f"Tokenizer training did not include special tokens: {missing_tokens}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(output_path), pretty=True)
    print(f"Tokenizer saved to {output_path}")
    smoke_test_tokenizer(output_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the Britannica BPE tokenizer.")
    parser.add_argument("--corpus-path", default="corpus_split/train.txt", help="Training corpus path.")
    parser.add_argument("--output-file", default="models/tokenizer-clean.json", help="Tokenizer JSON output path.")
    parser.add_argument("--vocab-size", type=int, default=16000, help="BPE vocabulary size.")
    parser.add_argument("--min-frequency", type=int, default=2, help="Minimum BPE merge frequency.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_tokenizer(
        Path(args.corpus_path),
        Path(args.output_file),
        vocab_size=args.vocab_size,
        min_frequency=args.min_frequency,
    )


if __name__ == "__main__":
    main()
