#!/bin/bash

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-${PWD}}"
TEACHER_SBATCH="${TEACHER_SBATCH:-${PROJECT_DIR}/cluster/train_teacher.slurm}"
STUDENT_SBATCH="${STUDENT_SBATCH:-${PROJECT_DIR}/cluster/train_student.slurm}"
PARTITION="${PARTITION:-gpua40}"

TEN_M_CORPUS="${TEN_M_CORPUS:-${PROJECT_DIR}/corpus_split_babylm2026_10m}"
FULL_CORPUS="${FULL_CORPUS:-${PROJECT_DIR}/corpus_split_babylm2026_37m}"
TEN_M_TOKENIZER="${TEN_M_TOKENIZER:-${PROJECT_DIR}/models_babylm2026_10m/tokenizer-clean.json}"
FULL_TOKENIZER="${FULL_TOKENIZER:-${PROJECT_DIR}/models_babylm2026_37m/tokenizer-clean.json}"

mkdir -p "${PROJECT_DIR}/slurm"
SUBMISSION_LOG="${PROJECT_DIR}/slurm/babylm2026_train_submissions_$(date +%Y%m%d_%H%M%S).tsv"
printf "jobid\tjob_name\tconfig_or_output\n" > "${SUBMISSION_LOG}"

require_path() {
  local path="$1"
  if [ ! -e "${path}" ]; then
    echo "Missing required path: ${path}" >&2
    exit 1
  fi
}

submit_teacher() {
  local job_name="$1"
  local config="$2"
  local jobid
  jobid="$(
    sbatch --parsable \
      -p "${PARTITION}" \
      -J "${job_name}" \
      --export=ALL,PROJECT_DIR="${PROJECT_DIR}",CONFIG="${config}" \
      "${TEACHER_SBATCH}"
  )"
  printf "%s\t%s\t%s\n" "${jobid}" "${job_name}" "${config}" >> "${SUBMISSION_LOG}"
  printf "%s" "${jobid}"
}

submit_student() {
  local job_name="$1"
  local dependency="$2"
  local train_path="$3"
  local eval_path="$4"
  local tokenizer_path="$5"
  local teacher_llama_dir="$6"
  local teacher_gpt_dir="$7"
  local teacher_gpt_type="$8"
  local output_dir="$9"
  local jobid
  jobid="$(
    sbatch --parsable \
      -p "${PARTITION}" \
      -J "${job_name}" \
      --dependency="${dependency}" \
      --export=ALL,PROJECT_DIR="${PROJECT_DIR}",TRAIN_PATH="${train_path}",EVAL_PATH="${eval_path}",TOKENIZER_PATH="${tokenizer_path}",TEACHER_LLAMA_DIR="${teacher_llama_dir}",TEACHER_GPT_DIR="${teacher_gpt_dir}",TEACHER_GPT_TYPE="${teacher_gpt_type}",OUTPUT_DIR="${output_dir}" \
      "${STUDENT_SBATCH}"
  )"
  printf "%s\t%s\t%s\n" "${jobid}" "${job_name}" "${output_dir}" >> "${SUBMISSION_LOG}"
  printf "%s" "${jobid}"
}

require_path "${PROJECT_DIR}/configs/llama-360M-babylm2026-10m.yaml"
require_path "${PROJECT_DIR}/configs/gpt-705M-babylm2026-10m.yaml"
require_path "${PROJECT_DIR}/configs/gptj-705M-babylm2026-10m.yaml"
require_path "${PROJECT_DIR}/configs/llama-360M-babylm2026-37m.yaml"
require_path "${PROJECT_DIR}/configs/gpt-705M-babylm2026-37m.yaml"
require_path "${TEN_M_CORPUS}/train.txt"
require_path "${TEN_M_CORPUS}/val.txt"
require_path "${FULL_CORPUS}/train.txt"
require_path "${FULL_CORPUS}/val.txt"
require_path "${TEN_M_TOKENIZER}"
require_path "${FULL_TOKENIZER}"

llama10_job="$(submit_teacher "babylm2026-10m-llama" "configs/llama-360M-babylm2026-10m.yaml")"
gpt210_job="$(submit_teacher "babylm2026-10m-gpt2" "configs/gpt-705M-babylm2026-10m.yaml")"
gptj10_job="$(submit_teacher "babylm2026-10m-gptj" "configs/gptj-705M-babylm2026-10m.yaml")"
student10_job="$(submit_student "babylm2026-10m-student" "afterok:${llama10_job}:${gpt210_job}" "${TEN_M_CORPUS}/train.txt" "${TEN_M_CORPUS}/val.txt" "${TEN_M_TOKENIZER}" "${PROJECT_DIR}/models_babylm2026_10m/Llama-360M" "${PROJECT_DIR}/models_babylm2026_10m/GPT2-705M" "GPT2" "${PROJECT_DIR}/models_babylm2026_10m/Baby-Llama-58M")"
student10gptj_job="$(submit_student "babylm2026-10m-student-gptj" "afterok:${llama10_job}:${gptj10_job}" "${TEN_M_CORPUS}/train.txt" "${TEN_M_CORPUS}/val.txt" "${TEN_M_TOKENIZER}" "${PROJECT_DIR}/models_babylm2026_10m/Llama-360M" "${PROJECT_DIR}/models_babylm2026_10m/GPTJ-705M" "GPTJ" "${PROJECT_DIR}/models_babylm2026_10m/Baby-Llama-58M-GPTJ")"
llama37_job="$(submit_teacher "babylm2026-37m-llama" "configs/llama-360M-babylm2026-37m.yaml")"
gpt237_job="$(submit_teacher "babylm2026-37m-gpt2" "configs/gpt-705M-babylm2026-37m.yaml")"
student37_job="$(submit_student "babylm2026-37m-student" "afterok:${llama37_job}:${gpt237_job}" "${FULL_CORPUS}/train.txt" "${FULL_CORPUS}/val.txt" "${FULL_TOKENIZER}" "${PROJECT_DIR}/models_babylm2026_37m/Llama-360M" "${PROJECT_DIR}/models_babylm2026_37m/GPT2-705M" "GPT2" "${PROJECT_DIR}/models_babylm2026_37m/Baby-Llama-58M-FULL")"

echo "10M Llama: ${llama10_job}"
echo "10M GPT2: ${gpt210_job}"
echo "10M GPTJ: ${gptj10_job}"
echo "10M student: ${student10_job}"
echo "10M student GPTJ: ${student10gptj_job}"
echo "37M Llama: ${llama37_job}"
echo "37M GPT2: ${gpt237_job}"
echo "37M student: ${student37_job}"
echo
echo "Submission log: ${SUBMISSION_LOG}"
