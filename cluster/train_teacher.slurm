#!/bin/bash
#SBATCH -J britannica-teacher
#SBATCH -p gpua40
#SBATCH --gres=gpu:a40:1
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 24:00:00
#SBATCH -o slurm/%x-%j.out

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-${PWD}}"
CONFIG="${CONFIG:-configs/llama-360M.yaml}"
PYTHON="${PYTHON:-python3}"
VENV_PATH="${VENV_PATH:-${PROJECT_DIR}/.venv}"
RESUME_FROM_CHECKPOINT="${RESUME_FROM_CHECKPOINT:-}"
FINAL_SAVE_ONLY="${FINAL_SAVE_ONLY:-1}"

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

cmd=("${PYTHON}" 7_train_teachers.py --config "${CONFIG}")
if [ -n "${RESUME_FROM_CHECKPOINT}" ]; then
  cmd+=(--resume-from-checkpoint "${RESUME_FROM_CHECKPOINT}")
fi
if [ "${FINAL_SAVE_ONLY}" = "1" ]; then
  cmd+=(--final-save-only)
fi

"${cmd[@]}"
