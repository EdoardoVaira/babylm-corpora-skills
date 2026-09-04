#!/bin/bash
#SBATCH -J ensemble-et
#SBATCH -p gpua40
#SBATCH --gres=gpu:a40:1
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 02:00:00
#SBATCH -o slurm/%x-%j.out

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-${PWD}}"
EVAL_REPO="${EVAL_REPO:-${PWD}/babylm-eval/strict}"
PYTHON="${PYTHON:-python3}"
VENV_PATH="${VENV_PATH:-${PROJECT_DIR}/.venv}"
DATA_PATH="${DATA_PATH:-${EVAL_REPO}/evaluation_data/full_eval/entity_tracking}"
OUTPUT_DIR="${OUTPUT_DIR:-${PROJECT_DIR}/ensemble_et_results}"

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

run_one() {
  local tag="$1"
  local maxlen="$2"
  shift 2
  local teachers=("$@")

  echo "=================================================================="
  echo "RUNNING ${tag}  max_length=${maxlen}"
  echo "teachers: ${teachers[@]}"
  echo "=================================================================="

  "${PYTHON}" cluster/ensemble_entity_tracking.py \
    --teachers "${teachers[@]}" \
    --tokenizer_from "${teachers[0]}" \
    --data_path "${DATA_PATH}" \
    --max_length "${maxlen}" \
    --batch_size 16 \
    --temperature 1.0 \
    --output_json "${OUTPUT_DIR}/${tag}_ctx${maxlen}.json"
}

# Britannica 10M: average of Llama-360M and GPT-2-705M
run_one "britannica10m_llama_gpt2" 128 \
  "${PROJECT_DIR}/models_babylm/Llama-360M" \
  "${PROJECT_DIR}/models_babylm/GPT2-705M"

run_one "britannica10m_llama_gpt2" 256 \
  "${PROJECT_DIR}/models_babylm/Llama-360M" \
  "${PROJECT_DIR}/models_babylm/GPT2-705M"

# Britannica 10M: average of Llama-360M and GPT-J-705M
run_one "britannica10m_llama_gptj" 128 \
  "${PROJECT_DIR}/models_babylm/Llama-360M" \
  "${PROJECT_DIR}/models_babylm/GPTJ-705M"

run_one "britannica10m_llama_gptj" 256 \
  "${PROJECT_DIR}/models_babylm/Llama-360M" \
  "${PROJECT_DIR}/models_babylm/GPTJ-705M"

# Britannica 37M: average of Llama-360M and GPT-2-705M (the 37M teacher pair)
run_one "britannica37m_llama_gpt2" 128 \
  "${PROJECT_DIR}/models/Llama-360M" \
  "${PROJECT_DIR}/models/GPT2-705M"

run_one "britannica37m_llama_gpt2" 256 \
  "${PROJECT_DIR}/models/Llama-360M" \
  "${PROJECT_DIR}/models/GPT2-705M"

echo
echo "All ensembles done. Results under ${OUTPUT_DIR}"
ls -la "${OUTPUT_DIR}"
