#!/bin/bash

# Matched-exposure control: retrain the BabyLM 2026 10M family (Llama teacher,
# GPT-2 teacher, KD student, no-KD student) with total optimizer steps capped to
# the corresponding Britannica 10M runs, using the existing BabyLM 2026 10M split
# and tokenizer. Zero-shot eval follows each model. All outputs go to new
# stepmatch directories; existing artifacts are never overwritten.

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-${PWD}}"
TRAIN_PARTITION="${TRAIN_PARTITION:-gpua40}"
EVAL_PARTITION="${EVAL_PARTITION:-gpua40}"
NICE="${NICE:-10000}"

TEACHER_SBATCH="${TEACHER_SBATCH:-${PROJECT_DIR}/cluster/train_teacher.slurm}"
STUDENT_SBATCH="${STUDENT_SBATCH:-${PROJECT_DIR}/cluster/train_student.slurm}"
STUDENT_NOKD_SBATCH="${STUDENT_NOKD_SBATCH:-${PROJECT_DIR}/cluster/train_student_nokd.slurm}"
EVAL_SBATCH="${EVAL_SBATCH:-${PROJECT_DIR}/cluster/eval_2026_strict.slurm}"

CORPUS="${CORPUS:-${PROJECT_DIR}/corpus_split_babylm2026_10m}"
MODEL_ROOT="${MODEL_ROOT:-${PROJECT_DIR}/models_babylm2026_10m_stepmatch}"
# Reuse the BabyLM 2026 10M tokenizer (the control keeps the corpus and
# tokenizer fixed and only caps the optimizer-step count).
TOKENIZER="${TOKENIZER:-${MODEL_ROOT}/tokenizer-clean.json}"
RESULTS_DIR="${RESULTS_DIR:-${PROJECT_DIR}/eval_results_2026_stepmatch_zero_shot}"

# Britannica 10M optimizer-step counts (total steps of the corresponding
# Britannica teacher/student runs), used here as the caps for BabyLM 2026.
LLAMA_MAX_STEPS=3472
GPT2_MAX_STEPS=2604
STUDENT_MAX_STEPS=20826

mkdir -p "${PROJECT_DIR}/slurm" "${RESULTS_DIR}"
SUBMISSION_LOG="${PROJECT_DIR}/slurm/stepmatch_pipeline_submissions_$(date +%Y%m%d_%H%M%S).tsv"
printf "kind\tjobid\tjob_name\talias\tmodel_path\tdependency\tmax_steps\n" > "${SUBMISSION_LOG}"

nice_args=()
if [ -n "${NICE}" ]; then
  nice_args=(--nice="${NICE}")
fi

require_path() {
  local path="$1"
  if [ ! -e "${path}" ]; then
    echo "Missing required path: ${path}" >&2
    exit 1
  fi
}

require_absent() {
  local path="$1"
  if [ -e "${path}" ]; then
    echo "Refusing to overwrite existing artifact: ${path}" >&2
    exit 1
  fi
}

require_path "${PROJECT_DIR}/configs/llama-360M-babylm2026-10m-stepmatch.yaml"
require_path "${PROJECT_DIR}/configs/gpt-705M-babylm2026-10m-stepmatch.yaml"
require_path "${TEACHER_SBATCH}"
require_path "${STUDENT_SBATCH}"
require_path "${STUDENT_NOKD_SBATCH}"
require_path "${EVAL_SBATCH}"
require_path "${CORPUS}/train.txt"
require_path "${CORPUS}/val.txt"
require_path "${TOKENIZER}"

require_absent "${MODEL_ROOT}/Llama-360M"
require_absent "${MODEL_ROOT}/GPT2-705M"
require_absent "${MODEL_ROOT}/Baby-Llama-58M"
require_absent "${MODEL_ROOT}/Baby-Llama-58M-NoKD"

submit() {
  local kind="$1" job_name="$2" alias="$3" model_path="$4" dependency="$5" max_steps="$6"
  shift 6
  local dep_args=()
  if [ "${dependency}" != "-" ]; then
    dep_args=(--dependency="${dependency}")
  fi
  local jobid
  jobid="$(sbatch --parsable "${nice_args[@]}" -J "${job_name}" "${dep_args[@]}" "$@")"
  printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\n" \
    "${kind}" "${jobid}" "${job_name}" "${alias}" "${model_path}" "${dependency}" "${max_steps}" >> "${SUBMISSION_LOG}"
  printf "%s" "${jobid}"
}

llama_job="$(submit train sm2026-10m-llama - "${MODEL_ROOT}/Llama-360M" - "${LLAMA_MAX_STEPS}" \
  -p "${TRAIN_PARTITION}" \
  --export=ALL,PROJECT_DIR="${PROJECT_DIR}",CONFIG="configs/llama-360M-babylm2026-10m-stepmatch.yaml" \
  "${TEACHER_SBATCH}")"

gpt2_job="$(submit train sm2026-10m-gpt2 - "${MODEL_ROOT}/GPT2-705M" - "${GPT2_MAX_STEPS}" \
  -p "${TRAIN_PARTITION}" \
  --export=ALL,PROJECT_DIR="${PROJECT_DIR}",CONFIG="configs/gpt-705M-babylm2026-10m-stepmatch.yaml" \
  "${TEACHER_SBATCH}")"

nokd_job="$(submit train sm2026-10m-student-nokd - "${MODEL_ROOT}/Baby-Llama-58M-NoKD" - "${STUDENT_MAX_STEPS}" \
  -p "${TRAIN_PARTITION}" \
  --export=ALL,PROJECT_DIR="${PROJECT_DIR}",TRAIN_PATH="${CORPUS}/train.txt",EVAL_PATH="${CORPUS}/val.txt",TOKENIZER_PATH="${TOKENIZER}",OUTPUT_DIR="${MODEL_ROOT}/Baby-Llama-58M-NoKD",MODEL_NAME="Baby-Llama-58M-NoKD",SEED="2023",MAX_STEPS="${STUDENT_MAX_STEPS}" \
  "${STUDENT_NOKD_SBATCH}")"

kd_job="$(submit train sm2026-10m-student - "${MODEL_ROOT}/Baby-Llama-58M" "afterok:${llama_job}:${gpt2_job}" "${STUDENT_MAX_STEPS}" \
  -p "${TRAIN_PARTITION}" \
  --export=ALL,PROJECT_DIR="${PROJECT_DIR}",TRAIN_PATH="${CORPUS}/train.txt",EVAL_PATH="${CORPUS}/val.txt",TOKENIZER_PATH="${TOKENIZER}",TEACHER_LLAMA_DIR="${MODEL_ROOT}/Llama-360M",TEACHER_GPT_DIR="${MODEL_ROOT}/GPT2-705M",TEACHER_GPT_TYPE="GPT2",OUTPUT_DIR="${MODEL_ROOT}/Baby-Llama-58M",SEED="2023",MAX_STEPS="${STUDENT_MAX_STEPS}" \
  "${STUDENT_SBATCH}")"

submit_eval() {
  local alias="$1" model_path="$2" dependency="$3"
  submit eval "eval-${alias}" "${alias}" "${model_path}" "${dependency}" - \
    -p "${EVAL_PARTITION}" \
    --export=ALL,PROJECT_DIR="${PROJECT_DIR}",RESULTS_DIR="${RESULTS_DIR}",MODEL_PATH="${model_path}",MODEL_ALIAS="${alias}",TRACK="strict-small",DO_ZERO_SHOT="1",DO_FINETUNE="0",DO_AOA="0" \
    "${EVAL_SBATCH}" >/dev/null
}

submit_eval "BabyLM2026-10M-StepMatch-Llama-360M" "${MODEL_ROOT}/Llama-360M" "afterok:${llama_job}"
submit_eval "BabyLM2026-10M-StepMatch-GPT2-705M" "${MODEL_ROOT}/GPT2-705M" "afterok:${gpt2_job}"
submit_eval "BabyLM2026-10M-StepMatch-Baby-Llama-58M" "${MODEL_ROOT}/Baby-Llama-58M" "afterok:${kd_job}"
submit_eval "BabyLM2026-10M-StepMatch-Baby-Llama-58M-NoKD" "${MODEL_ROOT}/Baby-Llama-58M-NoKD" "afterok:${nokd_job}"

echo "Queued step-matched control pipeline."
echo "Teachers: llama=${llama_job} gpt2=${gpt2_job}"
echo "Students: kd=${kd_job} (afterok teachers), nokd=${nokd_job}"
echo "Eval results root: ${RESULTS_DIR}"
echo "Submission log: ${SUBMISSION_LOG}"
