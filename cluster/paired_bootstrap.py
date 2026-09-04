#!/usr/bin/env python3
"""Paired hierarchical bootstrap for BabyLM zero-shot accuracy differences.

The official reports macro-average accuracy over UID buckets. This script
preserves that estimand: it resamples UID buckets, then paired examples within
each sampled bucket, and reports a percentile interval for model B minus
model A. Prediction JSON files must come from evaluations of the same data.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def load_gold(data_dir: Path, task: str) -> dict[str, list[str]]:
    gold: dict[str, list[str]] = defaultdict(list)
    for path in data_dir.iterdir():
        if path.suffix != ".jsonl":
            continue
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                if task == "blimp":
                    uid = row.get("UID", path.stem)
                    answer = row["sentence_good"]
                elif task == "entity_tracking":
                    uid = f"{path.stem}_{row['numops']}_ops"
                    answer = row["options"][0]
                else:
                    raise ValueError(f"Unsupported task: {task}")
                gold[uid].append(answer)
    return dict(gold)


def load_correctness(
    predictions_path: Path,
    gold: dict[str, list[str]],
) -> dict[str, np.ndarray]:
    payload = json.loads(predictions_path.read_text(encoding="utf-8"))
    correctness: dict[str, np.ndarray] = {}

    if set(payload) != set(gold):
        missing_predictions = sorted(set(gold) - set(payload))
        missing_gold = sorted(set(payload) - set(gold))
        raise ValueError(
            "UID mismatch. "
            f"Missing predictions: {missing_predictions[:5]}; "
            f"missing gold: {missing_gold[:5]}"
        )

    for uid, gold_answers in gold.items():
        entries = payload[uid]["predictions"]
        if len(entries) != len(gold_answers):
            raise ValueError(
                f"Length mismatch for {uid}: {len(entries)} predictions, "
                f"{len(gold_answers)} gold answers"
            )
        entries = sorted(entries, key=lambda item: int(item["id"].rsplit("_", 1)[1]))
        correctness[uid] = np.asarray(
            [entry["pred"] == answer for entry, answer in zip(entries, gold_answers)],
            dtype=np.float64,
        )
    return correctness


def macro_difference(
    first: dict[str, np.ndarray],
    second: dict[str, np.ndarray],
) -> float:
    return float(np.mean([second[uid].mean() - first[uid].mean() for uid in first]))


def hierarchical_bootstrap(
    first: dict[str, np.ndarray],
    second: dict[str, np.ndarray],
    replicates: int,
    seed: int,
) -> np.ndarray:
    uids = list(first)
    rng = np.random.default_rng(seed)
    uid_count = len(uids)
    sampled_uid_indices = rng.integers(0, uid_count, size=(replicates, uid_count))
    bucket_differences = np.empty((replicates, uid_count), dtype=np.float64)

    # Item-level paired differences take values -1, 0, or +1. Drawing their
    # multinomial counts is equivalent to resampling paired items, but avoids
    # a Python loop over every bootstrap replicate.
    outcome_values = np.asarray([-1.0, 0.0, 1.0])
    for uid_index, uid in enumerate(uids):
        if len(first[uid]) != len(second[uid]):
            raise ValueError(f"Models have different item counts for {uid}")
        locations = np.where(sampled_uid_indices == uid_index)
        occurrence_count = len(locations[0])
        paired_differences = second[uid] - first[uid]
        outcome_counts = np.asarray(
            [
                np.count_nonzero(paired_differences == -1.0),
                np.count_nonzero(paired_differences == 0.0),
                np.count_nonzero(paired_differences == 1.0),
            ]
        )
        draws = rng.multinomial(
            len(paired_differences),
            outcome_counts / len(paired_differences),
            size=occurrence_count,
        )
        bucket_differences[locations] = (draws @ outcome_values) / len(paired_differences)

    return bucket_differences.mean(axis=1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--first", type=Path, required=True, help="First model predictions JSON.")
    parser.add_argument("--second", type=Path, required=True, help="Second model predictions JSON.")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--task", choices=("blimp", "entity_tracking"), required=True)
    parser.add_argument("--replicates", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--label", default="second-minus-first")
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    gold = load_gold(args.data_dir, args.task)
    first = load_correctness(args.first, gold)
    second = load_correctness(args.second, gold)
    observed = macro_difference(first, second)
    bootstrap = hierarchical_bootstrap(
        first,
        second,
        replicates=args.replicates,
        seed=args.seed,
    )
    lower, upper = np.quantile(bootstrap, [0.025, 0.975])
    result = {
        "label": args.label,
        "task": args.task,
        "uid_buckets": len(first),
        "items": int(sum(len(values) for values in first.values())),
        "replicates": args.replicates,
        "bootstrap_seed": args.seed,
        "difference_points": observed * 100.0,
        "ci95_points": [float(lower * 100.0), float(upper * 100.0)],
        "first": str(args.first),
        "second": str(args.second),
        "data_dir": str(args.data_dir),
    }
    rendered = json.dumps(result, indent=2)
    print(rendered)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
