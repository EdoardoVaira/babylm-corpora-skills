import os
from pathlib import Path

# Point EVAL_REPO at your babylm-eval "strict" checkout
# (github.com/babylm-org/babylm-eval).
EVAL_REPO = Path(os.environ.get("EVAL_REPO", "babylm-eval/strict"))
TARGET = EVAL_REPO / "evaluation_pipeline/finetune/dataset.py"

OLD = """        match task:
            case "boolq":
                load(["question"], ["passage"])
            case "cola":
                load(["sentence"])
            case "mnli":
                load(["premise"], ["hypothesis"])
            case "mrpc":
                load(["sentence1"], ["sentence2"])
            case "multirc":
                load(["question", "answer"], ["paragraph"], "Question: {} Answer: {}")
            case "qnli":
                load(["question"], ["sentence"])
            case "qqp":
                load(["question1"], ["question2"])
            case "rte":
                load(["sentence1"], ["sentence2"])
            case "sst2":
                load(["sentence"])
            case "wsc":
                load(["span2_text", "span1_text"], ["text"], "Does \\"{}\\" refer to \\"{}\\" in this passage?")
            case _:
                raise ValueError("This is not an implemented task! Please implement it!")
"""

NEW = """        if task == "boolq":
            load(["question"], ["passage"])
        elif task == "cola":
            load(["sentence"])
        elif task == "mnli":
            load(["premise"], ["hypothesis"])
        elif task == "mrpc":
            load(["sentence1"], ["sentence2"])
        elif task == "multirc":
            load(["question", "answer"], ["paragraph"], "Question: {} Answer: {}")
        elif task == "qnli":
            load(["question"], ["sentence"])
        elif task == "qqp":
            load(["question1"], ["question2"])
        elif task == "rte":
            load(["sentence1"], ["sentence2"])
        elif task == "sst2":
            load(["sentence"])
        elif task == "wsc":
            load(["span2_text", "span1_text"], ["text"], "Does \\"{}\\" refer to \\"{}\\" in this passage?")
        else:
            raise ValueError("This is not an implemented task! Please implement it!")
"""


def main() -> None:
    text = TARGET.read_text()
    count = text.count(OLD)
    if count != 2:
        raise RuntimeError(f"Expected 2 match blocks, found {count}")
    text = text.replace(OLD, NEW)
    TARGET.write_text(text)
    print(f"Patched {TARGET}")


if __name__ == "__main__":
    main()
