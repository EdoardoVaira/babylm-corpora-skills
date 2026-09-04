#!/usr/bin/env python3
"""Aggregate all Entity Tracking 256ctx results into a single table."""
import json, os, sys
from pathlib import Path
from collections import defaultdict

RESULTS_DIR = Path(os.environ.get("RESULTS_DIR", "eval_entity_tracking_256ctx"))

def find_report(model_dir):
    """Walk the nested eval output to find best_temperature_report.txt"""
    for p in model_dir.rglob("best_temperature_report.txt"):
        return p
    return None

def parse_report(path):
    """Parse best_temperature_report.txt into dict."""
    text = path.read_text()
    lines = text.strip().split("\n")
    scores = {}
    for line in lines:
        if "### AVERAGE ACCURACY" in line:
            continue
        line = line.strip()
        if ":" in line and not line.startswith("#") and not line.startswith("TEMPERATURE"):
            parts = line.split(":")
            name = parts[0].strip()
            try:
                val = float(parts[1].strip())
                scores[name] = val
            except ValueError:
                pass
    # Get the average
    for line in lines:
        if line.strip().startswith("### AVERAGE ACCURACY"):
            continue
    return scores

def main():
    results = {}
    for model_dir in sorted(RESULTS_DIR.iterdir()):
        if not model_dir.is_dir():
            continue
        report = find_report(model_dir)
        if not report:
            print(f"WARNING: no report for {model_dir.name}", file=sys.stderr)
            continue
        scores = parse_report(report)
        # Find overall average
        overall = None
        raw_text = report.read_text()
        for line in raw_text.strip().split("\n"):
            line = line.strip()
            if line.startswith("### AVERAGE ACCURACY"):
                continue
            if line and not line.startswith("#") and not line.startswith("TEMPERATURE"):
                continue
        # Get the last number in the file
        import re
        nums = re.findall(r"(\d+\.\d+)", raw_text)
        overall = float(nums[-1]) if nums else None

        name = model_dir.name.replace("-256ctx", "")
        results[name] = {
            "overall": overall,
            "ambiref": scores.get("ambiref"),
            "regular": scores.get("regular"),
            "move_contents": scores.get("move_contents"),
            "by_ops": {k: v for k, v in scores.items() if "_ops" in k},
        }

    # Print as a nice table
    print(f"{'Model':<40} {'Overall':>8} {'ambiref':>8} {'regular':>8} {'move':>8}")
    print("-" * 72)
    for name, r in sorted(results.items()):
        ov = f"{r['overall']:.2f}" if r['overall'] else "N/A"
        am = f"{r['ambiref']:.2f}" if r['ambiref'] else "N/A"
        rg = f"{r['regular']:.2f}" if r['regular'] else "N/A"
        mc = f"{r['move_contents']:.2f}" if r['move_contents'] else "N/A"
        print(f"{name:<40} {ov:>8} {am:>8} {rg:>8} {mc:>8}")

    # Also dump JSON for easier paper integration
    print("\n--- JSON ---")
    print(json.dumps(results, indent=2, default=str))

if __name__ == "__main__":
    main()
