"""Parse Entity Tracking evaluation results into a readable summary."""
import json
import sys
from pathlib import Path

def parse_results(results_dir: str) -> dict:
    results_dir = Path(results_dir)
    out = {}
    for model_dir in sorted(results_dir.iterdir()):
        if not model_dir.is_dir():
            continue
        main_dir = model_dir / "main"
        et_dir = main_dir / "entity_tracking" if main_dir.exists() else model_dir / "entity_tracking"
        if not et_dir.exists():
            # try alternate: results might be directly in model_dir
            et_dir = model_dir / "entity_tracking"
        if not et_dir.exists():
            continue

        result_files = list(et_dir.glob("results_*.json"))
        if not result_files:
            result_files = list(et_dir.rglob("results*.json"))
        if not result_files:
            result_files = list(et_dir.rglob("*.json"))

        for rf in result_files:
            data = json.loads(rf.read_text())
            model_name = model_dir.name
            out[model_name] = {
                "overall": data.get("overall", data.get("accuracy", None)),
                "file": str(rf),
            }
            # Try to get per-task breakdown
            for key in ["per_task", "tasks", "results"]:
                if key in data:
                    out[model_name]["breakdown"] = data[key]
                    break
    return out

if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "eval_entity_tracking_256ctx"
    results = parse_results(path)
    if not results:
        print("No results found.")
        sys.exit(1)
    for name, r in results.items():
        print(f"\n=== {name} ===")
        overall = r.get("overall", "N/A")
        if isinstance(overall, (int, float)):
            print(f"  Entity Tracking (256ctx): {overall:.2f}")
        else:
            print(f"  Overall: {overall}")
        bd = r.get("breakdown")
        if bd:
            if isinstance(bd, dict):
                for k, v in sorted(bd.items()):
                    if isinstance(v, (int, float)):
                        print(f"    {k}: {v:.2f}")
                    else:
                        print(f"    {k}: {v}")
            elif isinstance(bd, list):
                for item in bd:
                    print(f"    {item}")
