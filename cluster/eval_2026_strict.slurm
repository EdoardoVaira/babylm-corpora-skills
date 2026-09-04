#!/bin/bash
#SBATCH -J babylm-2026-eval
#SBATCH -p gpua40
#SBATCH --gres=gpu:a40:1
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 24:00:00
#SBATCH -o slurm/%x-%j.out

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-${PWD}}"
EVAL_REPO="${EVAL_REPO:-${PWD}/babylm-eval/strict}"
PYTHON="${PYTHON:-python3}"
VENV_PATH="${VENV_PATH:-${PROJECT_DIR}/.venv}"
MODEL_PATH="${MODEL_PATH:?MODEL_PATH is required}"
MODEL_ALIAS="${MODEL_ALIAS:-}"
TRACK="${TRACK:-strict}"
RESULTS_DIR="${RESULTS_DIR:-${PROJECT_DIR}/eval_results_2026}"
DO_ZERO_SHOT="${DO_ZERO_SHOT:-1}"
DO_FINETUNE="${DO_FINETUNE:-1}"
DO_AOA="${DO_AOA:-0}"

LR="${LR:-3e-5}"
BSZ="${BSZ:-32}"
BIG_BSZ="${BIG_BSZ:-16}"
MAX_EPOCHS="${MAX_EPOCHS:-10}"
WSC_EPOCHS="${WSC_EPOCHS:-30}"
SEED="${SEED:-42}"
SEQ_LEN="${SEQ_LEN:-128}"

cd "${PROJECT_DIR}"
mkdir -p slurm .cache eval_model_aliases "${RESULTS_DIR}"

export XDG_CACHE_HOME="${PROJECT_DIR}/.cache"
export HF_HOME="${PROJECT_DIR}/.cache/huggingface"
export TRANSFORMERS_CACHE="${HF_HOME}/transformers"
export TOKENIZERS_PARALLELISM=false

if [ -f "${VENV_PATH}/bin/activate" ]; then
  # shellcheck source=/dev/null
  source "${VENV_PATH}/bin/activate"
fi

MODEL_EVAL_PATH="${MODEL_PATH}"
if [ -n "${MODEL_ALIAS}" ]; then
  ln -sfn "${MODEL_PATH}" "${PROJECT_DIR}/eval_model_aliases/${MODEL_ALIAS}"
  MODEL_EVAL_PATH="${PROJECT_DIR}/eval_model_aliases/${MODEL_ALIAS}"
fi

MODEL_NAME="$(basename "${MODEL_EVAL_PATH}")"
MODEL_RESULTS_DIR="${RESULTS_DIR}/${MODEL_NAME}/main"
mkdir -p "${MODEL_RESULTS_DIR}"

cat > "${MODEL_RESULTS_DIR}/eval_manifest.json" <<EOF
{
  "model_name": "${MODEL_NAME}",
  "model_path": "${MODEL_PATH}",
  "model_eval_path": "${MODEL_EVAL_PATH}",
  "track": "${TRACK}",
  "results_dir": "${RESULTS_DIR}",
  "sequence_length": ${SEQ_LEN},
  "zero_shot": ${DO_ZERO_SHOT},
  "finetune": ${DO_FINETUNE},
  "aoa_requested": ${DO_AOA}
}
EOF

cd "${EVAL_REPO}"

"${PYTHON}" - <<'PY'
import accelerate
import torch
import transformers

print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available())
print("transformers", transformers.__version__)
print("accelerate", accelerate.__version__)
PY

run_zero_shot_task() {
  local task="$1"
  local data_path="$2"

  "${PYTHON}" -m evaluation_pipeline.sentence_zero_shot.run \
    --model_path_or_name "${MODEL_EVAL_PATH}" \
    --backend causal \
    --task "${task}" \
    --data_path "${data_path}" \
    --output_dir "${RESULTS_DIR}" \
    --save_predictions
}

run_reading() {
  "${PYTHON}" -m evaluation_pipeline.reading.run \
    --model_path_or_name "${MODEL_EVAL_PATH}" \
    --backend causal \
    --data_path "evaluation_data/full_eval/reading/reading_data.csv" \
    --output_dir "${RESULTS_DIR}"
}

run_finetune_task() {
  local task="$1"
  local train_file="$2"
  local valid_file="$3"
  local predict_file="$4"
  local num_labels="$5"
  local metric_for_valid="$6"
  shift 6

  "${PYTHON}" -m evaluation_pipeline.finetune.run \
    --model_name_or_path "${MODEL_EVAL_PATH}" \
    --train_data "${train_file}" \
    --valid_data "${valid_file}" \
    --predict_data "${predict_file}" \
    --task "${task}" \
    --num_labels "${num_labels}" \
    --batch_size "${BSZ}" \
    --learning_rate "${LR}" \
    --num_epochs "${MAX_EPOCHS}" \
    --sequence_length "${SEQ_LEN}" \
    --results_dir "${RESULTS_DIR}" \
    --metrics accuracy f1 mcc \
    --metric_for_valid "${metric_for_valid}" \
    --seed "${SEED}" \
    --verbose \
    "$@"
}

run_big_finetune_task() {
  local task="$1"
  local train_file="$2"
  local valid_file="$3"
  local predict_file="$4"

  "${PYTHON}" -m evaluation_pipeline.finetune.run \
    --model_name_or_path "${MODEL_EVAL_PATH}" \
    --train_data "${train_file}" \
    --valid_data "${valid_file}" \
    --predict_data "${predict_file}" \
    --task "${task}" \
    --num_labels 2 \
    --batch_size "${BIG_BSZ}" \
    --learning_rate "${LR}" \
    --num_epochs "${MAX_EPOCHS}" \
    --sequence_length "${SEQ_LEN}" \
    --results_dir "${RESULTS_DIR}" \
    --metrics accuracy f1 mcc \
    --metric_for_valid accuracy \
    --seed "${SEED}" \
    --verbose \
    --padding_side left \
    --take_final
}

if [ "${DO_ZERO_SHOT}" = "1" ]; then
  run_zero_shot_task blimp "evaluation_data/full_eval/blimp_filtered"
  run_zero_shot_task blimp "evaluation_data/full_eval/supplement_filtered"
  run_zero_shot_task ewok "evaluation_data/full_eval/ewok_filtered"
  run_zero_shot_task entity_tracking "evaluation_data/full_eval/entity_tracking"
  run_zero_shot_task comps "evaluation_data/full_eval/comps"
  run_reading
fi

if [ "${DO_FINETUNE}" = "1" ]; then
  run_big_finetune_task boolq \
    "evaluation_data/full_eval/glue_filtered/boolq.train.jsonl" \
    "evaluation_data/full_eval/glue_filtered/boolq.valid.jsonl" \
    "evaluation_data/full_eval/glue_filtered/boolq.valid.jsonl"

  run_big_finetune_task multirc \
    "evaluation_data/full_eval/glue_filtered/multirc.train.jsonl" \
    "evaluation_data/full_eval/glue_filtered/multirc.valid.jsonl" \
    "evaluation_data/full_eval/glue_filtered/multirc.valid.jsonl"

  run_finetune_task rte \
    "evaluation_data/full_eval/glue_filtered/rte.train.jsonl" \
    "evaluation_data/full_eval/glue_filtered/rte.valid.jsonl" \
    "evaluation_data/full_eval/glue_filtered/rte.valid.jsonl" \
    2 accuracy

  "${PYTHON}" -m evaluation_pipeline.finetune.run \
    --model_name_or_path "${MODEL_EVAL_PATH}" \
    --train_data "evaluation_data/full_eval/glue_filtered/wsc.train.jsonl" \
    --valid_data "evaluation_data/full_eval/glue_filtered/wsc.valid.jsonl" \
    --predict_data "evaluation_data/full_eval/glue_filtered/wsc.valid.jsonl" \
    --task wsc \
    --num_labels 2 \
    --batch_size "${BSZ}" \
    --learning_rate "${LR}" \
    --num_epochs "${WSC_EPOCHS}" \
    --sequence_length "${SEQ_LEN}" \
    --results_dir "${RESULTS_DIR}" \
    --metrics accuracy f1 mcc \
    --metric_for_valid accuracy \
    --seed "${SEED}" \
    --verbose

  run_finetune_task mrpc \
    "evaluation_data/full_eval/glue_filtered/mrpc.train.jsonl" \
    "evaluation_data/full_eval/glue_filtered/mrpc.valid.jsonl" \
    "evaluation_data/full_eval/glue_filtered/mrpc.valid.jsonl" \
    2 f1

  run_finetune_task qqp \
    "evaluation_data/full_eval/glue_filtered/qqp.train.jsonl" \
    "evaluation_data/full_eval/glue_filtered/qqp.valid.jsonl" \
    "evaluation_data/full_eval/glue_filtered/qqp.valid.jsonl" \
    2 f1

  "${PYTHON}" -m evaluation_pipeline.finetune.run \
    --model_name_or_path "${MODEL_EVAL_PATH}" \
    --train_data "evaluation_data/full_eval/glue_filtered/mnli.train.jsonl" \
    --valid_data "evaluation_data/full_eval/glue_filtered/mnli.valid.jsonl" \
    --predict_data "evaluation_data/full_eval/glue_filtered/mnli.valid.jsonl" \
    --task mnli \
    --num_labels 3 \
    --batch_size "${BSZ}" \
    --learning_rate "${LR}" \
    --num_epochs "${MAX_EPOCHS}" \
    --sequence_length "${SEQ_LEN}" \
    --results_dir "${RESULTS_DIR}" \
    --metrics accuracy \
    --metric_for_valid accuracy \
    --seed "${SEED}" \
    --verbose
fi

if [ "${DO_AOA}" = "1" ]; then
  "${PYTHON}" - <<PY
from pathlib import Path

note = Path("${MODEL_RESULTS_DIR}") / "aoa_status.txt"
note.write_text(
    "AoA was requested but skipped. The 2026 AoA pipeline expects intermediate checkpoint "
    "revisions (for example chck_1M, chck_2M, ...). These runs currently keep only the final "
    "checkpoint, so AoA cannot be computed from the existing artifacts.\\n"
)
print(note)
PY
fi
