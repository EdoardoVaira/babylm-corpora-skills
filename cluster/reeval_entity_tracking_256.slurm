#!/bin/bash
#SBATCH -J et-256ctx
#SBATCH -p gpua40
#SBATCH --gres=gpu:a40:1
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 2:00:00
#SBATCH -o slurm/%x-%j.out

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-${PWD}}"
EVAL_REPO="${EVAL_REPO:-${PWD}/babylm-eval/strict}"
PYTHON="${PYTHON:-python3}"
VENV_PATH="${VENV_PATH:-${PROJECT_DIR}/.venv}"
MODEL_PATH="${MODEL_PATH:?MODEL_PATH is required}"
MODEL_ALIAS="${MODEL_ALIAS:-}"
RESULTS_DIR="${RESULTS_DIR:-${PROJECT_DIR}/eval_entity_tracking_256ctx}"

cd "${PROJECT_DIR}"
mkdir -p slurm "${RESULTS_DIR}"

export XDG_CACHE_HOME="${PROJECT_DIR}/.cache"
export HF_HOME="${PROJECT_DIR}/.cache/huggingface"
export TRANSFORMERS_CACHE="${HF_HOME}/transformers"
export TOKENIZERS_PARALLELISM=false

if [ -f "${VENV_PATH}/bin/activate" ]; then
  source "${VENV_PATH}/bin/activate"
fi

# Build a safe model alias name for output
ALIAS="${MODEL_ALIAS:-$(basename "${MODEL_PATH}")}"

# Create a temp copy of the model so we can safely patch tokenizer_config.json
TMP_MODEL="$(mktemp -d)/${ALIAS}-256ctx"
cp -r "${MODEL_PATH}" "${TMP_MODEL}"

# Patch model_max_length to 256 in the copied tokenizer_config.json
"${PYTHON}" -c "
import json, sys
cfg_path = '${TMP_MODEL}/tokenizer_config.json'
with open(cfg_path) as f:
    cfg = json.load(f)
old = cfg.get('model_max_length', 'NOT SET')
cfg['model_max_length'] = 256
with open(cfg_path, 'w') as f:
    json.dump(cfg, f, indent=2)
print(f'Patched model_max_length: {old} -> 256')
"

# Also patch tokenizer_config.json model_max_length so the eval pipeline sees it
"${PYTHON}" -c "
import json
# Verify the patch took effect
with open('${TMP_MODEL}/tokenizer_config.json') as f:
    cfg = json.load(f)
assert cfg['model_max_length'] == 256, f'model_max_length is {cfg[\"model_max_length\"]}'
print(f'model_max_length confirmed: {cfg[\"model_max_length\"]}')
"

cd "${EVAL_REPO}"

# Run ONLY entity_tracking zero-shot
echo "=== Entity Tracking @ 256-token context ==="
echo "Model: ${ALIAS}"
echo "Model path: ${TMP_MODEL}"
echo "Results: ${RESULTS_DIR}"

"${PYTHON}" -m evaluation_pipeline.sentence_zero_shot.run \
    --model_path_or_name "${TMP_MODEL}" \
    --backend causal \
    --task entity_tracking \
    --data_path "evaluation_data/full_eval/entity_tracking" \
    --output_dir "${RESULTS_DIR}" \
    --save_predictions

echo "Entity Tracking 256ctx eval complete."

# Clean up temp model
rm -rf "$(dirname "${TMP_MODEL}")"
echo "Cleaned up temp model."
