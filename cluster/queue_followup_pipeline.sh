#!/bin/bash

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-${PWD}}"
TRAIN_PARTITION="${TRAIN_PARTITION:-gpua40}"
EVAL_PARTITION="${EVAL_PARTITION:-gpua40}"
NICE="${NICE:-10000}"

TEACHER_SBATCH="${TEACHER_SBATCH:-${PROJECT_DIR}/cluster/train_teacher.slurm}"
STUDENT_SBATCH="${STUDENT_SBATCH:-${PROJECT_DIR}/cluster/train_student.slurm}"
STUDENT_NOKD_SBATCH="${STUDENT_NOKD_SBATCH:-${PROJECT_DIR}/cluster/train_student_nokd.slurm}"
EVAL_SBATCH="${EVAL_SBATCH:-${PROJECT_DIR}/cluster/eval_2026_strict.slurm}"

FOLLOWUP_RESULTS_DIR="${FOLLOWUP_RESULTS_DIR:-${PROJECT_DIR}/eval_results_2026_followup_zero_shot}"
EVAL_DO_ZERO_SHOT="${EVAL_DO_ZERO_SHOT:-1}"
EVAL_DO_FINETUNE="${EVAL_DO_FINETUNE:-0}"
EVAL_DO_AOA="${EVAL_DO_AOA:-0}"
TEN_M_BABYLM2026_CORPUS="${TEN_M_BABYLM2026_CORPUS:-${PROJECT_DIR}/corpus_split_babylm2026_10m}"
FULL_BABYLM2026_CORPUS="${FULL_BABYLM2026_CORPUS:-${PROJECT_DIR}/corpus_split_babylm2026_37m}"
TEN_M_BABYLM2026_TOKENIZER="${TEN_M_BABYLM2026_TOKENIZER:-${PROJECT_DIR}/models_babylm2026_10m/tokenizer-clean.json}"
FULL_BABYLM2026_TOKENIZER="${FULL_BABYLM2026_TOKENIZER:-${PROJECT_DIR}/models_babylm2026_37m/tokenizer-clean.json}"

TEN_M_BRITANNICA_CORPUS="${TEN_M_BRITANNICA_CORPUS:-${PROJECT_DIR}/corpus_split_babylm}"
TEN_M_BRITANNICA_TOKENIZER="${TEN_M_BRITANNICA_TOKENIZER:-${PROJECT_DIR}/models_babylm/tokenizer-clean.json}"

mkdir -p "${PROJECT_DIR}/slurm" "${FOLLOWUP_RESULTS_DIR}"
SUBMISSION_LOG="${PROJECT_DIR}/slurm/followup_pipeline_submissions_$(date +%Y%m%d_%H%M%S).tsv"
printf "kind\tjobid\tjob_name\ttrack\talias\tmodel_path\tdependency\tresults_dir\n" > "${SUBMISSION_LOG}"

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

submit_teacher() {
  local job_name="$1"
  local config="$2"
  local jobid
  jobid="$(
    sbatch --parsable \
      "${nice_args[@]}" \
      -p "${TRAIN_PARTITION}" \
      -J "${job_name}" \
      --export=ALL,PROJECT_DIR="${PROJECT_DIR}",CONFIG="${config}" \
      "${TEACHER_SBATCH}"
  )"
  printf "train\t%s\t%s\t-\t-\t%s\t-\t-\n" "${jobid}" "${job_name}" "${config}" >> "${SUBMISSION_LOG}"
  printf "%s" "${jobid}"
}

submit_student_kd() {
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
      "${nice_args[@]}" \
      -p "${TRAIN_PARTITION}" \
      -J "${job_name}" \
      --dependency="${dependency}" \
      --export=ALL,PROJECT_DIR="${PROJECT_DIR}",TRAIN_PATH="${train_path}",EVAL_PATH="${eval_path}",TOKENIZER_PATH="${tokenizer_path}",TEACHER_LLAMA_DIR="${teacher_llama_dir}",TEACHER_GPT_DIR="${teacher_gpt_dir}",TEACHER_GPT_TYPE="${teacher_gpt_type}",OUTPUT_DIR="${output_dir}" \
      "${STUDENT_SBATCH}"
  )"
  printf "train\t%s\t%s\t-\t-\t%s\t%s\t-\n" "${jobid}" "${job_name}" "${output_dir}" "${dependency}" >> "${SUBMISSION_LOG}"
  printf "%s" "${jobid}"
}

submit_student_nokd() {
  local job_name="$1"
  local train_path="$2"
  local eval_path="$3"
  local tokenizer_path="$4"
  local output_dir="$5"
  local model_name="$6"
  local jobid
  jobid="$(
    sbatch --parsable \
      "${nice_args[@]}" \
      -p "${TRAIN_PARTITION}" \
      -J "${job_name}" \
      --export=ALL,PROJECT_DIR="${PROJECT_DIR}",TRAIN_PATH="${train_path}",EVAL_PATH="${eval_path}",TOKENIZER_PATH="${tokenizer_path}",OUTPUT_DIR="${output_dir}",MODEL_NAME="${model_name}" \
      "${STUDENT_NOKD_SBATCH}"
  )"
  printf "train\t%s\t%s\t-\t-\t%s\t-\t-\n" "${jobid}" "${job_name}" "${output_dir}" >> "${SUBMISSION_LOG}"
  printf "%s" "${jobid}"
}

submit_eval() {
  local job_name="$1"
  local dependency="$2"
  local track="$3"
  local alias="$4"
  local model_path="$5"
  local jobid
  jobid="$(
    sbatch --parsable \
      "${nice_args[@]}" \
      -p "${EVAL_PARTITION}" \
      -J "${job_name}" \
      --dependency="${dependency}" \
      --export=ALL,PROJECT_DIR="${PROJECT_DIR}",RESULTS_DIR="${FOLLOWUP_RESULTS_DIR}",MODEL_PATH="${model_path}",MODEL_ALIAS="${alias}",TRACK="${track}",DO_ZERO_SHOT="${EVAL_DO_ZERO_SHOT}",DO_FINETUNE="${EVAL_DO_FINETUNE}",DO_AOA="${EVAL_DO_AOA}" \
      "${EVAL_SBATCH}"
  )"
  printf "eval\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" "${jobid}" "${job_name}" "${track}" "${alias}" "${model_path}" "${dependency}" "${FOLLOWUP_RESULTS_DIR}" >> "${SUBMISSION_LOG}"
  printf "%s" "${jobid}"
}

require_path "${PROJECT_DIR}/configs/llama-360M-babylm2026-10m.yaml"
require_path "${PROJECT_DIR}/configs/gpt-705M-babylm2026-10m.yaml"
require_path "${PROJECT_DIR}/configs/gptj-705M-babylm2026-10m.yaml"
require_path "${PROJECT_DIR}/configs/llama-360M-babylm2026-37m.yaml"
require_path "${PROJECT_DIR}/configs/gpt-705M-babylm2026-37m.yaml"
require_path "${TEACHER_SBATCH}"
require_path "${STUDENT_SBATCH}"
require_path "${STUDENT_NOKD_SBATCH}"
require_path "${EVAL_SBATCH}"
require_path "${TEN_M_BABYLM2026_CORPUS}/train.txt"
require_path "${TEN_M_BABYLM2026_CORPUS}/val.txt"
require_path "${FULL_BABYLM2026_CORPUS}/train.txt"
require_path "${FULL_BABYLM2026_CORPUS}/val.txt"
require_path "${TEN_M_BABYLM2026_TOKENIZER}"
require_path "${FULL_BABYLM2026_TOKENIZER}"
require_path "${TEN_M_BRITANNICA_CORPUS}/train.txt"
require_path "${TEN_M_BRITANNICA_CORPUS}/val.txt"
require_path "${TEN_M_BRITANNICA_TOKENIZER}"

babylm2026_llama_10m="$(submit_teacher "babylm2026-10m-llama" "configs/llama-360M-babylm2026-10m.yaml")"
babylm2026_gpt2_10m="$(submit_teacher "babylm2026-10m-gpt2" "configs/gpt-705M-babylm2026-10m.yaml")"
babylm2026_gptj_10m="$(submit_teacher "babylm2026-10m-gptj" "configs/gptj-705M-babylm2026-10m.yaml")"
babylm2026_student_10m="$(submit_student_kd "babylm2026-10m-student" "afterok:${babylm2026_llama_10m}:${babylm2026_gpt2_10m}" "${TEN_M_BABYLM2026_CORPUS}/train.txt" "${TEN_M_BABYLM2026_CORPUS}/val.txt" "${TEN_M_BABYLM2026_TOKENIZER}" "${PROJECT_DIR}/models_babylm2026_10m/Llama-360M" "${PROJECT_DIR}/models_babylm2026_10m/GPT2-705M" "GPT2" "${PROJECT_DIR}/models_babylm2026_10m/Baby-Llama-58M")"
babylm2026_student_gptj_10m="$(submit_student_kd "babylm2026-10m-student-gptj" "afterok:${babylm2026_llama_10m}:${babylm2026_gptj_10m}" "${TEN_M_BABYLM2026_CORPUS}/train.txt" "${TEN_M_BABYLM2026_CORPUS}/val.txt" "${TEN_M_BABYLM2026_TOKENIZER}" "${PROJECT_DIR}/models_babylm2026_10m/Llama-360M" "${PROJECT_DIR}/models_babylm2026_10m/GPTJ-705M" "GPTJ" "${PROJECT_DIR}/models_babylm2026_10m/Baby-Llama-58M-GPTJ")"
babylm2026_llama_37m="$(submit_teacher "babylm2026-37m-llama" "configs/llama-360M-babylm2026-37m.yaml")"
babylm2026_gpt2_37m="$(submit_teacher "babylm2026-37m-gpt2" "configs/gpt-705M-babylm2026-37m.yaml")"
babylm2026_student_37m="$(submit_student_kd "babylm2026-37m-student" "afterok:${babylm2026_llama_37m}:${babylm2026_gpt2_37m}" "${FULL_BABYLM2026_CORPUS}/train.txt" "${FULL_BABYLM2026_CORPUS}/val.txt" "${FULL_BABYLM2026_TOKENIZER}" "${PROJECT_DIR}/models_babylm2026_37m/Llama-360M" "${PROJECT_DIR}/models_babylm2026_37m/GPT2-705M" "GPT2" "${PROJECT_DIR}/models_babylm2026_37m/Baby-Llama-58M-FULL")"

britannica_nokd_10m="$(submit_student_nokd "britannica-10m-student-nokd" "${TEN_M_BRITANNICA_CORPUS}/train.txt" "${TEN_M_BRITANNICA_CORPUS}/val.txt" "${TEN_M_BRITANNICA_TOKENIZER}" "${PROJECT_DIR}/models_babylm/Baby-Llama-58M-NoKD" "Baby-Llama-58M-NoKD")"
babylm2026_nokd_10m="$(submit_student_nokd "babylm2026-10m-student-nokd" "${TEN_M_BABYLM2026_CORPUS}/train.txt" "${TEN_M_BABYLM2026_CORPUS}/val.txt" "${TEN_M_BABYLM2026_TOKENIZER}" "${PROJECT_DIR}/models_babylm2026_10m/Baby-Llama-58M-NoKD" "Baby-Llama-58M-NoKD")"

submit_eval "eval-BabyLM2026-10M-Llama-360M" "afterok:${babylm2026_llama_10m}" "strict-small" "BabyLM2026-10M-Llama-360M" "${PROJECT_DIR}/models_babylm2026_10m/Llama-360M" >/dev/null
submit_eval "eval-BabyLM2026-10M-GPT2-705M" "afterok:${babylm2026_gpt2_10m}" "strict-small" "BabyLM2026-10M-GPT2-705M" "${PROJECT_DIR}/models_babylm2026_10m/GPT2-705M" >/dev/null
submit_eval "eval-BabyLM2026-10M-GPTJ-705M" "afterok:${babylm2026_gptj_10m}" "strict-small" "BabyLM2026-10M-GPTJ-705M" "${PROJECT_DIR}/models_babylm2026_10m/GPTJ-705M" >/dev/null
submit_eval "eval-BabyLM2026-10M-Baby-Llama-58M" "afterok:${babylm2026_student_10m}" "strict-small" "BabyLM2026-10M-Baby-Llama-58M" "${PROJECT_DIR}/models_babylm2026_10m/Baby-Llama-58M" >/dev/null
submit_eval "eval-BabyLM2026-10M-Baby-Llama-58M-GPTJ" "afterok:${babylm2026_student_gptj_10m}" "strict-small" "BabyLM2026-10M-Baby-Llama-58M-GPTJ" "${PROJECT_DIR}/models_babylm2026_10m/Baby-Llama-58M-GPTJ" >/dev/null
submit_eval "eval-BabyLM2026-37M-Llama-360M" "afterok:${babylm2026_llama_37m}" "strict" "BabyLM2026-37M-Llama-360M" "${PROJECT_DIR}/models_babylm2026_37m/Llama-360M" >/dev/null
submit_eval "eval-BabyLM2026-37M-GPT2-705M" "afterok:${babylm2026_gpt2_37m}" "strict" "BabyLM2026-37M-GPT2-705M" "${PROJECT_DIR}/models_babylm2026_37m/GPT2-705M" >/dev/null
submit_eval "eval-BabyLM2026-37M-Baby-Llama-58M" "afterok:${babylm2026_student_37m}" "strict" "BabyLM2026-37M-Baby-Llama-58M" "${PROJECT_DIR}/models_babylm2026_37m/Baby-Llama-58M-FULL" >/dev/null
submit_eval "eval-Britannica10M-Baby-Llama-58M-NoKD" "afterok:${britannica_nokd_10m}" "strict-small" "Britannica10M-Baby-Llama-58M-NoKD" "${PROJECT_DIR}/models_babylm/Baby-Llama-58M-NoKD" >/dev/null
submit_eval "eval-BabyLM2026-10M-Baby-Llama-58M-NoKD" "afterok:${babylm2026_nokd_10m}" "strict-small" "BabyLM2026-10M-Baby-Llama-58M-NoKD" "${PROJECT_DIR}/models_babylm2026_10m/Baby-Llama-58M-NoKD" >/dev/null

echo "Queued follow-up pipeline."
echo "10M BabyLM2026 teachers: ${babylm2026_llama_10m}, ${babylm2026_gpt2_10m}, ${babylm2026_gptj_10m}"
echo "10M BabyLM2026 students: ${babylm2026_student_10m}, ${babylm2026_student_gptj_10m}"
echo "37M BabyLM2026 teachers: ${babylm2026_llama_37m}, ${babylm2026_gpt2_37m}"
echo "37M BabyLM2026 student: ${babylm2026_student_37m}"
echo "10M no-KD students: ${britannica_nokd_10m}, ${babylm2026_nokd_10m}"
echo
echo "Eval results root: ${FOLLOWUP_RESULTS_DIR}"
echo "Submission log: ${SUBMISSION_LOG}"
