#!/bin/bash

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-${PWD}}"
SBATCH_SCRIPT="${SBATCH_SCRIPT:-${PROJECT_DIR}/cluster/eval_2026_strict.slurm}"
RESULTS_DIR="${RESULTS_DIR:-${PROJECT_DIR}/eval_results_2026}"
PARTITION="${PARTITION:-gpua40}"
DO_ZERO_SHOT="${DO_ZERO_SHOT:-1}"
DO_FINETUNE="${DO_FINETUNE:-1}"
DO_AOA="${DO_AOA:-1}"

mkdir -p "${PROJECT_DIR}/slurm"
SUBMISSION_LOG="${PROJECT_DIR}/slurm/eval_2026_submissions_$(date +%Y%m%d_%H%M%S).tsv"

printf "jobid\ttrack\talias\tmodel_path\n" > "${SUBMISSION_LOG}"

submit_job() {
  local track="$1"
  local alias="$2"
  local model_path="$3"
  local job_name="eval-${alias}"
  local jobid

  jobid="$(
    sbatch --parsable \
      -p "${PARTITION}" \
      -J "${job_name}" \
      --export=ALL,PROJECT_DIR="${PROJECT_DIR}",RESULTS_DIR="${RESULTS_DIR}",MODEL_PATH="${model_path}",MODEL_ALIAS="${alias}",TRACK="${track}",DO_ZERO_SHOT="${DO_ZERO_SHOT}",DO_FINETUNE="${DO_FINETUNE}",DO_AOA="${DO_AOA}" \
      "${SBATCH_SCRIPT}"
  )"

  printf "%s\t%s\t%s\t%s\n" "${jobid}" "${track}" "${alias}" "${model_path}" >> "${SUBMISSION_LOG}"
  printf "%s\t%s\n" "${jobid}" "${alias}"
}

submit_job "strict-small" "Britannica10M-Llama-360M" "${PROJECT_DIR}/models_babylm/Llama-360M"
submit_job "strict-small" "Britannica10M-GPT2-705M" "${PROJECT_DIR}/models_babylm/GPT2-705M"
submit_job "strict-small" "Britannica10M-GPTJ-705M" "${PROJECT_DIR}/models_babylm/GPTJ-705M"
submit_job "strict-small" "Britannica10M-Baby-Llama-58M" "${PROJECT_DIR}/models_babylm/Baby-Llama-58M"
submit_job "strict-small" "Britannica10M-Baby-Llama-58M-GPTJ" "${PROJECT_DIR}/models_babylm/Baby-Llama-58M-GPTJ"
submit_job "strict" "Britannica38M-Llama-360M" "${PROJECT_DIR}/models/Llama-360M"
submit_job "strict" "Britannica38M-GPT2-705M" "${PROJECT_DIR}/models/GPT2-705M"
submit_job "strict" "Britannica38M-Baby-Llama-58M" "${PROJECT_DIR}/models/Baby-Llama-58M-FULL"

echo
echo "Submission log: ${SUBMISSION_LOG}"
