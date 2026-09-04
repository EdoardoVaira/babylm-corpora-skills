#!/bin/bash
# Submit Entity Tracking re-evaluation at 256-token context for 2 test models.
# Test first: Britannica 10M KD student + BabyLM 10M KD student.
# If these look sensible, run submit_reeval_256_all.sh for the rest.

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-${PWD}}"
SBATCH_SCRIPT="${SBATCH_SCRIPT:-${PROJECT_DIR}/cluster/reeval_entity_tracking_256.slurm}"
PARTITION="${PARTITION:-gpua40}"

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

echo "Submitting Entity Tracking 256ctx re-eval (test run)..."
echo "jobid	alias	model_path"
echo "---"

# Test set: the two key 10M KD students
submit_one "Britannica10M-KD-GPT2" "${PROJECT_DIR}/models_babylm/Baby-Llama-58M"
submit_one "BabyLM2026-10M-KD-GPT2" "${PROJECT_DIR}/models_babylm2026_10m/Baby-Llama-58M"

echo "---"
echo "Done. Check: squeue -u \$USER"
echo "Results will be in: ${PROJECT_DIR}/eval_entity_tracking_256ctx"
