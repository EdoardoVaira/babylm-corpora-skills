"""
Ensemble Entity Tracking scoring.

For each Entity Tracking item, score each candidate completion under multiple
teachers, average their logits at every token position, then argmax over
completions. This mirrors what the KD training objective treats as the
"teacher signal" (mean of teacher logits at T=2; here we use T=1 to match
the eval pipeline's default temperature for accuracy reporting).

The purpose is to test whether the Britannica 10M KD student's headline
Entity Tracking score (~38) is explained by ensemble-of-teachers averaging
rather than by KD producing capabilities beyond either teacher.

Outputs per-uid accuracy and an overall average, matching the format of
the official best_temperature_report.txt files so results can be diffed
directly against the existing eval outputs.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

# Make the BabyLM eval pipeline importable.
EVAL_REPO = os.environ.get("EVAL_REPO", "babylm-eval/strict")
sys.path.insert(0, EVAL_REPO)

from evaluation_pipeline.sentence_zero_shot.dataset import get_dataloader  # noqa: E402

DEVICE = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")


def make_dataset_args(tokenizer_model_path: str, data_path: str, task: str,
                     batch_size: int = 32, max_length_override: int | None = None):
    """Build an argparse.Namespace that mirrors what run.py passes to get_dataloader."""
    ns = argparse.Namespace()
    ns.model_path_or_name = tokenizer_model_path
    ns.backend = "causal"
    ns.task = task
    ns.data_path = Path(data_path)
    ns.images_path = None
    ns.image_split = None
    ns.image_template = None
    ns.revision_name = None
    ns.batch_size = batch_size
    ns.full_sentence_scores = False
    ns._max_length_override = max_length_override
    return ns


def patch_max_length(dataloader, override: int | None):
    """Override the tokenizer's model_max_length on the dataset (after construction)."""
    if override is None:
        return
    ds = dataloader.dataset
    ds.tokenizer.model_max_length = override
    ds.max_length = override
    ds.tokenizer.truncation_side = "left"


def load_models(paths):
    models = []
    for p in paths:
        print(f"  loading {p}", flush=True)
        m = AutoModelForCausalLM.from_pretrained(p, trust_remote_code=True).to(DEVICE)
        m.eval()
        models.append(m)
    return models


@torch.no_grad()
def score_ensemble(models, dataloader, temperature: float = 1.0):
    """Score every item with the logit-mean ensemble and return per-uid stats."""
    # We'll record correctness per uid (e.g. 'ambiref_5_ops') and per (task_type, ops).
    # The Entity Tracking metadata gives us 'task_type' and 'numops'.
    bucket_correct = defaultdict(int)
    bucket_total = defaultdict(int)
    overall_correct = 0
    overall_total = 0

    n_batches = len(dataloader)
    for batch_idx, batch in enumerate(dataloader):
        raw_sentences, sentence_dict, labels, metadatas, uids, images = batch
        num_sentences = len([k for k in sentence_dict.keys() if k.endswith("attn_mask")])

        # For each candidate sentence, compute averaged log-prob across the
        # completion tokens (phrase_mask positions).
        per_sentence_logprobs = []
        for s in range(num_sentences):
            input_ids = sentence_dict[f"sentence_{s}_inputs"].to(DEVICE)
            attn_mask = sentence_dict[f"sentence_{s}_attn_mask"].to(DEVICE)
            targets = sentence_dict[f"sentence_{s}_targets"].to(DEVICE)
            phrase_mask = sentence_dict[f"sentence_{s}_phrase_mask"].to(DEVICE)

            # Average logits across teachers at every token position.
            summed_logits = None
            for m in models:
                out = m(input_ids=input_ids, attention_mask=attn_mask)
                logits = out["logits"] if isinstance(out, dict) else out[0]
                if summed_logits is None:
                    summed_logits = logits.float()
                else:
                    summed_logits = summed_logits + logits.float()
            avg_logits = summed_logits / len(models)

            log_probs = F.log_softmax(avg_logits / temperature, dim=-1)
            tgt_lp = torch.gather(log_probs, -1, targets.unsqueeze(-1)).squeeze(-1)
            phrase_lp = torch.sum(tgt_lp * phrase_mask, dim=1).cpu()
            per_sentence_logprobs.append(phrase_lp)

        stacked = torch.stack(per_sentence_logprobs, dim=1)  # (B, num_sentences)
        stacked = torch.where(torch.isnan(stacked),
                              torch.tensor(float("-inf")), stacked)
        chosen = torch.argmax(stacked, dim=1)

        for i, (lab, meta) in enumerate(zip(labels, metadatas)):
            correct = int(chosen[i].item() == lab)
            overall_correct += correct
            overall_total += 1
            # The metadata for Entity Tracking includes the uid components.
            for k, v in meta.items():
                bucket_correct[(k, v)] += correct
                bucket_total[(k, v)] += 1

        if (batch_idx + 1) % 10 == 0 or batch_idx + 1 == n_batches:
            print(f"  batch {batch_idx + 1}/{n_batches}  running acc={overall_correct/overall_total:.4f}",
                  flush=True)

    return {
        "overall_correct": overall_correct,
        "overall_total": overall_total,
        "buckets": {f"{k[0]}={k[1]}": (bucket_correct[k], bucket_total[k])
                    for k in bucket_total},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teachers", nargs="+", required=True,
                    help="Paths to teacher model dirs to average.")
    ap.add_argument("--tokenizer_from", required=True,
                    help="Path used to load the tokenizer (any teacher dir works).")
    ap.add_argument("--data_path", required=True,
                    help="Path to entity_tracking data dir (jsonl files).")
    ap.add_argument("--max_length", type=int, default=None,
                    help="Override tokenizer model_max_length (e.g. 128 or 256).")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--output_json", default=None)
    args = ap.parse_args()

    print("=== Ensemble Entity Tracking ===", flush=True)
    print(f"teachers     : {args.teachers}", flush=True)
    print(f"tokenizer    : {args.tokenizer_from}", flush=True)
    print(f"data_path    : {args.data_path}", flush=True)
    print(f"max_length   : {args.max_length}", flush=True)
    print(f"batch_size   : {args.batch_size}", flush=True)
    print(f"temperature  : {args.temperature}", flush=True)
    print(f"device       : {DEVICE}", flush=True)

    ds_args = make_dataset_args(args.tokenizer_from, args.data_path, task="entity_tracking",
                                batch_size=args.batch_size,
                                max_length_override=args.max_length)
    dataloader = get_dataloader(ds_args)
    patch_max_length(dataloader, args.max_length)

    print(f"dataset size : {len(dataloader.dataset)} items, {len(dataloader)} batches",
          flush=True)
    print(f"effective tokenizer model_max_length: {dataloader.dataset.tokenizer.model_max_length}",
          flush=True)

    models = load_models(args.teachers)
    results = score_ensemble(models, dataloader, temperature=args.temperature)

    overall_acc = 100.0 * results["overall_correct"] / max(results["overall_total"], 1)
    print()
    print("=== RESULTS ===")
    print(f"OVERALL: {overall_acc:.2f} ({results['overall_correct']}/{results['overall_total']})")
    print()
    print("By bucket:")
    for k in sorted(results["buckets"].keys()):
        c, t = results["buckets"][k]
        if t == 0:
            continue
        print(f"  {k:40s}  {100.0 * c / t:6.2f}  ({c}/{t})")

    if args.output_json:
        with open(args.output_json, "w") as f:
            json.dump({
                "teachers": args.teachers,
                "max_length": args.max_length,
                "temperature": args.temperature,
                "overall_acc": overall_acc,
                "overall_correct": results["overall_correct"],
                "overall_total": results["overall_total"],
                "buckets": {k: list(v) for k, v in results["buckets"].items()},
            }, f, indent=2)
        print(f"\nwrote {args.output_json}")


if __name__ == "__main__":
    main()
