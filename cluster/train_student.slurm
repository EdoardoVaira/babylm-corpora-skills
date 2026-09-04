#!/bin/bash
#SBATCH -J britannica-student
#SBATCH -p gpua40
#SBATCH --gres=gpu:a40:1
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 24:00:00
#SBATCH -o slurm/%x-%j.out

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-${PWD}}"
PYTHON="${PYTHON:-python3}"
VENV_PATH="${VENV_PATH:-${PROJECT_DIR}/.venv}"
RESUME_FROM_CHECKPOINT="${RESUME_FROM_CHECKPOINT:-}"
FINAL_SAVE_ONLY="${FINAL_SAVE_ONLY:-1}"
TRAIN_PATH="${TRAIN_PATH:-corpus_split/train.txt}"
EVAL_PATH="${EVAL_PATH:-corpus_split/val.txt}"
TOKENIZER_PATH="${TOKENIZER_PATH:-models/tokenizer-clean.json}"
TEACHER_LLAMA_DIR="${TEACHER_LLAMA_DIR:-models/Llama-360M}"
TEACHER_GPT_DIR="${TEACHER_GPT_DIR:-models/GPT2-705M}"
TEACHER_GPT_TYPE="${TEACHER_GPT_TYPE:-GPT2}"
OUTPUT_DIR="${OUTPUT_DIR:-models/Baby-Llama-58M}"
SEED="${SEED:-2023}"
MAX_STEPS="${MAX_STEPS:-}"

cd "${PROJECT_DIR}"
mkdir -p slurm .cache

export XDG_CACHE_HOME="${PROJECT_DIR}/.cache"
export HF_HOME="${PROJECT_DIR}/.cache/huggingface"
export TRANSFORMERS_CACHE="${HF_HOME}/transformers"
export TOKENIZERS_PARALLELISM=false

if [ -f "${VENV_PATH}/bin/activate" ]; then
  # shellcheck source=/dev/null
  source "${VENV_PATH}/bin/activate"
fi

"${PYTHON}" - <<'PY'
import accelerate
import torch
import transformers

print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available())
print("transformers", transformers.__version__)
print("accelerate", accelerate.__version__)
PY

cmd=(
  "${PYTHON}" 8_train_student.py
  --train-path "${TRAIN_PATH}"
  --eval-path "${EVAL_PATH}"
  --tokenizer-path "${TOKENIZER_PATH}"
  --teacher-llama-dir "${TEACHER_LLAMA_DIR}"
  --teacher-gpt-dir "${TEACHER_GPT_DIR}"
  --teacher-gpt-type "${TEACHER_GPT_TYPE}"
  --output-dir "${OUTPUT_DIR}"
  --seed "${SEED}"
)

if [ -n "${MAX_STEPS}" ]; then
  cmd+=(--max-steps "${MAX_STEPS}")
fi
if [ -n "${RESUME_FROM_CHECKPOINT}" ]; then
  cmd+=(--resume-from-checkpoint "${RESUME_FROM_CHECKPOINT}")
fi
if [ "${FINAL_SAVE_ONLY}" = "1" ]; then
  cmd+=(--final-save-only)
fi

"${cmd[@]}"
