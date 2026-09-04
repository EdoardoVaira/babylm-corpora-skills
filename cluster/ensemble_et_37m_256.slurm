#!/bin/bash
#SBATCH -J ensemble-et-37m-256
#SBATCH -p gpua40
#SBATCH --gres=gpu:a40:1
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 00:45:00
#SBATCH -o slurm/%x-%j.out

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-${PWD}}"
EVAL_REPO="${EVAL_REPO:-${PWD}/babylm-eval/strict}"
PYTHON="${PYTHON:-python3}"
VENV_PATH="${VENV_PATH:-${PROJECT_DIR}/.venv}"
DATA_PATH="${EVAL_REPO}/evaluation_data/full_eval/entity_tracking"
OUTPUT_DIR="${PROJECT_DIR}/ensemble_et_results"

cd "${PROJECT_DIR}"
mkdir -p "${OUTPUT_DIR}" slurm

export XDG_CACHE_HOME="${PROJECT_DIR}/.cache"
export HF_HOME="${PROJECT_DIR}/.cache/huggingface"
export TRANSFORMERS_CACHE="${HF_HOME}/transformers"
export TOKENIZERS_PARALLELISM=false
export EVAL_REPO

if [ -f "${VENV_PATH}/bin/activate" ]; then
  # shellcheck source=/dev/null
  source "${VENV_PATH}/bin/activate"
fi

"${PYTHON}" cluster/ensemble_entity_tracking.py \
  --teachers "${PROJECT_DIR}/models/Llama-360M" "${PROJECT_DIR}/models/GPT2-705M" \
  --tokenizer_from "${PROJECT_DIR}/models/Llama-360M" \
  --data_path "${DATA_PATH}" \
  --max_length 256 \
  --batch_size 16 \
  --temperature 1.0 \
  --output_json "${OUTPUT_DIR}/britannica37m_llama_gpt2_ctx256.json"
