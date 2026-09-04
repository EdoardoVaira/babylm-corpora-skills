#!/bin/bash
# Submit Entity Tracking 256ctx re-eval for ALL models.
# Run this AFTER the test run (submit_reeval_256_test.sh) confirms sensible results.

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-${PWD}}"
SBATCH_SCRIPT="${SBATCH_SCRIPT:-${PROJECT_DIR}/cluster/reeval_entity_tracking_256.slurm}"
PARTITION="${PARTITION:-gpua40i}"

mkdir -p "${PROJECT_DIR}/slurm"

submit_one() {
  local alias="$1"
  local model_path="$2"
  local jobid

  jobid="$(
    sbatch --parsable \
      -p "${PARTITION}" \
      -J "et256-${alias}" \
      --export=ALL,PROJECT_DIR="${PROJECT_DIR}",MODEL_PATH="${model_path}",MODEL_ALIAS="${alias}" \
      "${SBATCH_SCRIPT}"
  )"
  printf "%s\t%s\t%s\n" "${jobid}" "${alias}" "${model_path}"
}

echo "Submitting ALL Entity Tracking 256ctx re-evals..."
echo "jobid	alias	model_path"
echo "---"

# --- Britannica 10M ---
submit_one "Brit-10M-Llama360M"   "${PROJECT_DIR}/models_babylm/Llama-360M"
submit_one "Brit-10M-GPT2-705M"  "${PROJECT_DIR}/models_babylm/GPT2-705M"
submit_one "Brit-10M-GPTJ-705M"  "${PROJECT_DIR}/models_babylm/GPTJ-705M"
submit_one "Brit-10M-KD-GPT2"    "${PROJECT_DIR}/models_babylm/Baby-Llama-58M"
submit_one "Brit-10M-KD-GPTJ"    "${PROJECT_DIR}/models_babylm/Baby-Llama-58M-GPTJ"
submit_one "Brit-10M-NoKD"       "${PROJECT_DIR}/models_babylm/Baby-Llama-58M-NoKD"

# --- BabyLM 2026 10M ---
submit_one "BL2026-10M-Llama360M"  "${PROJECT_DIR}/models_babylm2026_10m/Llama-360M"
submit_one "BL2026-10M-GPT2-705M"  "${PROJECT_DIR}/models_babylm2026_10m/GPT2-705M"
submit_one "BL2026-10M-GPTJ-705M"  "${PROJECT_DIR}/models_babylm2026_10m/GPTJ-705M"
submit_one "BL2026-10M-KD-GPT2"    "${PROJECT_DIR}/models_babylm2026_10m/Baby-Llama-58M"
submit_one "BL2026-10M-KD-GPTJ"    "${PROJECT_DIR}/models_babylm2026_10m/Baby-Llama-58M-GPTJ"
submit_one "BL2026-10M-NoKD"       "${PROJECT_DIR}/models_babylm2026_10m/Baby-Llama-58M-NoKD"

# --- Britannica 37M ---
submit_one "Brit-37M-Llama360M"  "${PROJECT_DIR}/models/Llama-360M"
submit_one "Brit-37M-GPT2-705M"  "${PROJECT_DIR}/models/GPT2-705M"
submit_one "Brit-37M-KD-GPT2"    "${PROJECT_DIR}/models/Baby-Llama-58M-FULL"

# --- BabyLM 2026 37M ---
submit_one "BL2026-37M-Llama360M"  "${PROJECT_DIR}/models_babylm2026_37m/Llama-360M"
submit_one "BL2026-37M-GPT2-705M"  "${PROJECT_DIR}/models_babylm2026_37m/GPT2-705M"
submit_one "BL2026-37M-KD-GPT2"    "${PROJECT_DIR}/models_babylm2026_37m/Baby-Llama-58M-FULL"

echo "---"
echo "Done. Total: 18 models."
echo "Results dir: ${PROJECT_DIR}/eval_entity_tracking_256ctx"
