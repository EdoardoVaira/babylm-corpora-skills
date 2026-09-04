#!/bin/bash

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-${PWD}}"
SEED="${SEED:-43}"
RUN_ID="${RUN_ID:-seed${SEED}_full_sweep_$(date +%Y%m%d_%H%M%S)}"
SWEEP_ROOT="${SWEEP_ROOT:-${PROJECT_DIR}/seed_sweeps/${RUN_ID}}"
MODEL_ROOT="${MODEL_ROOT:-${SWEEP_ROOT}/models}"
CONFIG_DIR="${CONFIG_DIR:-${SWEEP_ROOT}/configs}"
RESULTS_DIR="${RESULTS_DIR:-${SWEEP_ROOT}/eval_results_128}"
ET256_RESULTS_DIR="${ET256_RESULTS_DIR:-${SWEEP_ROOT}/eval_entity_tracking_256ctx}"

TRAIN_PARTITION="${TRAIN_PARTITION:-gpua40i,hpua40i,gpua40,hpua40}"
EVAL_PARTITION="${EVAL_PARTITION:-gpua40i,hpua40i,gpua40,hpua40}"
NICE="${NICE:-}"

TEACHER_SBATCH="${TEACHER_SBATCH:-${PROJECT_DIR}/cluster/train_teacher.slurm}"
STUDENT_SBATCH="${STUDENT_SBATCH:-${PROJECT_DIR}/cluster/train_student.slurm}"
STUDENT_NOKD_SBATCH="${STUDENT_NOKD_SBATCH:-${PROJECT_DIR}/cluster/train_student_nokd.slurm}"
EVAL_SBATCH="${EVAL_SBATCH:-${PROJECT_DIR}/cluster/eval_2026_strict.slurm}"
ET256_SBATCH="${ET256_SBATCH:-${PROJECT_DIR}/cluster/reeval_entity_tracking_256.slurm}"

VENV_PATH="${VENV_PATH:-${PROJECT_DIR}/.venv}"
PYTHON="${PYTHON:-python3}"

EVAL_DO_ZERO_SHOT="${EVAL_DO_ZERO_SHOT:-1}"
EVAL_DO_FINETUNE="${EVAL_DO_FINETUNE:-0}"
EVAL_DO_AOA="${EVAL_DO_AOA:-0}"
SUBMIT_ET256="${SUBMIT_ET256:-1}"

BRIT10_CORPUS="${BRIT10_CORPUS:-${PROJECT_DIR}/corpus_split_babylm}"
BRIT10_TOKENIZER="${BRIT10_TOKENIZER:-${PROJECT_DIR}/models_babylm/tokenizer-clean.json}"
BRIT37_CORPUS="${BRIT37_CORPUS:-${PROJECT_DIR}/corpus_split}"
BRIT37_TOKENIZER="${BRIT37_TOKENIZER:-${PROJECT_DIR}/models/tokenizer-clean.json}"
BABY10_CORPUS="${BABY10_CORPUS:-${PROJECT_DIR}/corpus_split_babylm2026_10m}"
BABY10_TOKENIZER="${BABY10_TOKENIZER:-${PROJECT_DIR}/models_babylm2026_10m/tokenizer-clean.json}"
BABY37_CORPUS="${BABY37_CORPUS:-${PROJECT_DIR}/corpus_split_babylm2026_37m}"
BABY37_TOKENIZER="${BABY37_TOKENIZER:-${PROJECT_DIR}/models_babylm2026_37m/tokenizer-clean.json}"

cd "${PROJECT_DIR}"
mkdir -p "${SWEEP_ROOT}" "${MODEL_ROOT}" "${CONFIG_DIR}" "${RESULTS_DIR}" "${ET256_RESULTS_DIR}" slurm

if [ -f "${VENV_PATH}/bin/activate" ]; then
  # shellcheck source=/dev/null
  source "${VENV_PATH}/bin/activate"
fi

SUBMISSION_LOG="${SWEEP_ROOT}/submissions.tsv"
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

for path in \
  "${TEACHER_SBATCH}" "${STUDENT_SBATCH}" "${STUDENT_NOKD_SBATCH}" "${EVAL_SBATCH}" "${ET256_SBATCH}" \
  "${BRIT10_CORPUS}/train.txt" "${BRIT10_CORPUS}/val.txt" "${BRIT10_TOKENIZER}" \
  "${BRIT37_CORPUS}/train.txt" "${BRIT37_CORPUS}/val.txt" "${BRIT37_TOKENIZER}" \
  "${BABY10_CORPUS}/train.txt" "${BABY10_CORPUS}/val.txt" "${BABY10_TOKENIZER}" \
  "${BABY37_CORPUS}/train.txt" "${BABY37_CORPUS}/val.txt" "${BABY37_TOKENIZER}" \
  "${PROJECT_DIR}/configs/llama-360M-babylm.yaml" "${PROJECT_DIR}/configs/gpt-705M-babylm.yaml" "${PROJECT_DIR}/configs/gptj-705M-babylm.yaml" \
  "${PROJECT_DIR}/configs/llama-360M.yaml" "${PROJECT_DIR}/configs/gpt-705M.yaml" \
  "${PROJECT_DIR}/configs/llama-360M-babylm2026-10m.yaml" "${PROJECT_DIR}/configs/gpt-705M-babylm2026-10m.yaml" "${PROJECT_DIR}/configs/gptj-705M-babylm2026-10m.yaml" \
  "${PROJECT_DIR}/configs/llama-360M-babylm2026-37m.yaml" "${PROJECT_DIR}/configs/gpt-705M-babylm2026-37m.yaml"; do
  require_path "${path}"
done

"${PYTHON}" - <<PY
from pathlib import Path
import yaml

project = Path("${PROJECT_DIR}")
config_dir = Path("${CONFIG_DIR}")
model_root = Path("${MODEL_ROOT}")
seed = int("${SEED}")

configs = [
    ("configs/llama-360M-babylm.yaml", "britannica_10m", "Britannica10M-Llama-360M-s%d" % seed),
    ("configs/gpt-705M-babylm.yaml", "britannica_10m", "Britannica10M-GPT2-705M-s%d" % seed),
    ("configs/gptj-705M-babylm.yaml", "britannica_10m", "Britannica10M-GPTJ-705M-s%d" % seed),
    ("configs/llama-360M.yaml", "britannica_37m", "Britannica37M-Llama-360M-s%d" % seed),
    ("configs/gpt-705M.yaml", "britannica_37m", "Britannica37M-GPT2-705M-s%d" % seed),
    ("configs/llama-360M-babylm2026-10m.yaml", "babylm2026_10m", "BabyLM2026-10M-Llama-360M-s%d" % seed),
    ("configs/gpt-705M-babylm2026-10m.yaml", "babylm2026_10m", "BabyLM2026-10M-GPT2-705M-s%d" % seed),
    ("configs/gptj-705M-babylm2026-10m.yaml", "babylm2026_10m", "BabyLM2026-10M-GPTJ-705M-s%d" % seed),
    ("configs/llama-360M-babylm2026-37m.yaml", "babylm2026_37m", "BabyLM2026-37M-Llama-360M-s%d" % seed),
    ("configs/gpt-705M-babylm2026-37m.yaml", "babylm2026_37m", "BabyLM2026-37M-GPT2-705M-s%d" % seed),
]

for base_name, group, alias in configs:
    with (project / base_name).open() as f:
        cfg = yaml.safe_load(f)
    cfg["model"]["name"] = alias
    cfg.setdefault("training", {})["seed"] = seed
    cfg.setdefault("logging", {})["output_dir"] = str(model_root / group)
    out = config_dir / f"{alias}.yaml"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    print(out)
PY

submit_teacher() {
  local job_name="$1"
  local alias="$2"
  local group="$3"
  local config="${CONFIG_DIR}/${alias}.yaml"
  local model_path="${MODEL_ROOT}/${group}/${alias}"
  local jobid
  jobid="$(
    sbatch --parsable \
      "${nice_args[@]}" \
      -p "${TRAIN_PARTITION}" \
      -J "${job_name}" \
      --export=ALL,PROJECT_DIR="${PROJECT_DIR}",CONFIG="${config}" \
      "${TEACHER_SBATCH}"
  )"
  printf "train\t%s\t%s\t-\t%s\t%s\t-\t-\n" "${jobid}" "${job_name}" "${alias}" "${model_path}" >> "${SUBMISSION_LOG}"
  printf "%s" "${jobid}"
}

submit_student_kd() {
  local job_name="$1"
  local dependency="$2"
  local alias="$3"
  local train_path="$4"
  local eval_path="$5"
  local tokenizer_path="$6"
  local teacher_llama_dir="$7"
  local teacher_gpt_dir="$8"
  local teacher_gpt_type="$9"
  local output_dir="${10}"
  local jobid
  jobid="$(
    sbatch --parsable \
      "${nice_args[@]}" \
      -p "${TRAIN_PARTITION}" \
      -J "${job_name}" \
      --dependency="${dependency}" \
      --export=ALL,PROJECT_DIR="${PROJECT_DIR}",TRAIN_PATH="${train_path}",EVAL_PATH="${eval_path}",TOKENIZER_PATH="${tokenizer_path}",TEACHER_LLAMA_DIR="${teacher_llama_dir}",TEACHER_GPT_DIR="${teacher_gpt_dir}",TEACHER_GPT_TYPE="${teacher_gpt_type}",OUTPUT_DIR="${output_dir}",SEED="${SEED}" \
      "${STUDENT_SBATCH}"
  )"
  printf "train\t%s\t%s\t-\t%s\t%s\t%s\t-\n" "${jobid}" "${job_name}" "${alias}" "${output_dir}" "${dependency}" >> "${SUBMISSION_LOG}"
  printf "%s" "${jobid}"
}

submit_student_nokd() {
  local job_name="$1"
  local alias="$2"
  local train_path="$3"
  local eval_path="$4"
  local tokenizer_path="$5"
  local output_dir="$6"
  local jobid
  jobid="$(
    sbatch --parsable \
      "${nice_args[@]}" \
      -p "${TRAIN_PARTITION}" \
      -J "${job_name}" \
      --export=ALL,PROJECT_DIR="${PROJECT_DIR}",TRAIN_PATH="${train_path}",EVAL_PATH="${eval_path}",TOKENIZER_PATH="${tokenizer_path}",OUTPUT_DIR="${output_dir}",MODEL_NAME="${alias}",SEED="${SEED}" \
      "${STUDENT_NOKD_SBATCH}"
  )"
  printf "train\t%s\t%s\t-\t%s\t%s\t-\t-\n" "${jobid}" "${job_name}" "${alias}" "${output_dir}" >> "${SUBMISSION_LOG}"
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
      --export=ALL,PROJECT_DIR="${PROJECT_DIR}",RESULTS_DIR="${RESULTS_DIR}",MODEL_PATH="${model_path}",MODEL_ALIAS="${alias}",TRACK="${track}",DO_ZERO_SHOT="${EVAL_DO_ZERO_SHOT}",DO_FINETUNE="${EVAL_DO_FINETUNE}",DO_AOA="${EVAL_DO_AOA}" \
      "${EVAL_SBATCH}"
  )"
  printf "eval128\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" "${jobid}" "${job_name}" "${track}" "${alias}" "${model_path}" "${dependency}" "${RESULTS_DIR}" >> "${SUBMISSION_LOG}"
  printf "%s" "${jobid}"
}

submit_et256() {
  local job_name="$1"
  local dependency="$2"
  local alias="$3"
  local model_path="$4"
  local jobid
  jobid="$(
    sbatch --parsable \
      "${nice_args[@]}" \
      -p "${EVAL_PARTITION}" \
      -J "${job_name}" \
      --dependency="${dependency}" \
      --export=ALL,PROJECT_DIR="${PROJECT_DIR}",RESULTS_DIR="${ET256_RESULTS_DIR}",MODEL_PATH="${model_path}",MODEL_ALIAS="${alias}" \
      "${ET256_SBATCH}"
  )"
  printf "eval256\t%s\t%s\t-\t%s\t%s\t%s\t%s\n" "${jobid}" "${job_name}" "${alias}" "${model_path}" "${dependency}" "${ET256_RESULTS_DIR}" >> "${SUBMISSION_LOG}"
  printf "%s" "${jobid}"
}

queue_model_evals() {
  local train_job="$1"
  local track="$2"
  local alias="$3"
  local model_path="$4"
  submit_eval "eval128-${alias}" "afterok:${train_job}" "${track}" "${alias}" "${model_path}" >/dev/null
  if [ "${SUBMIT_ET256}" = "1" ]; then
    submit_et256 "et256-${alias}" "afterok:${train_job}" "${alias}" "${model_path}" >/dev/null
  fi
}

# Teachers
brit10_llama_alias="Britannica10M-Llama-360M-s${SEED}"
brit10_gpt2_alias="Britannica10M-GPT2-705M-s${SEED}"
brit10_gptj_alias="Britannica10M-GPTJ-705M-s${SEED}"
brit37_llama_alias="Britannica37M-Llama-360M-s${SEED}"
brit37_gpt2_alias="Britannica37M-GPT2-705M-s${SEED}"
baby10_llama_alias="BabyLM2026-10M-Llama-360M-s${SEED}"
baby10_gpt2_alias="BabyLM2026-10M-GPT2-705M-s${SEED}"
baby10_gptj_alias="BabyLM2026-10M-GPTJ-705M-s${SEED}"
baby37_llama_alias="BabyLM2026-37M-Llama-360M-s${SEED}"
baby37_gpt2_alias="BabyLM2026-37M-GPT2-705M-s${SEED}"

brit10_llama="$(submit_teacher "train-${brit10_llama_alias}" "${brit10_llama_alias}" "britannica_10m")"
brit10_gpt2="$(submit_teacher "train-${brit10_gpt2_alias}" "${brit10_gpt2_alias}" "britannica_10m")"
brit10_gptj="$(submit_teacher "train-${brit10_gptj_alias}" "${brit10_gptj_alias}" "britannica_10m")"
brit37_llama="$(submit_teacher "train-${brit37_llama_alias}" "${brit37_llama_alias}" "britannica_37m")"
brit37_gpt2="$(submit_teacher "train-${brit37_gpt2_alias}" "${brit37_gpt2_alias}" "britannica_37m")"
baby10_llama="$(submit_teacher "train-${baby10_llama_alias}" "${baby10_llama_alias}" "babylm2026_10m")"
baby10_gpt2="$(submit_teacher "train-${baby10_gpt2_alias}" "${baby10_gpt2_alias}" "babylm2026_10m")"
baby10_gptj="$(submit_teacher "train-${baby10_gptj_alias}" "${baby10_gptj_alias}" "babylm2026_10m")"
baby37_llama="$(submit_teacher "train-${baby37_llama_alias}" "${baby37_llama_alias}" "babylm2026_37m")"
baby37_gpt2="$(submit_teacher "train-${baby37_gpt2_alias}" "${baby37_gpt2_alias}" "babylm2026_37m")"

queue_model_evals "${brit10_llama}" "strict-small" "${brit10_llama_alias}" "${MODEL_ROOT}/britannica_10m/${brit10_llama_alias}"
queue_model_evals "${brit10_gpt2}" "strict-small" "${brit10_gpt2_alias}" "${MODEL_ROOT}/britannica_10m/${brit10_gpt2_alias}"
queue_model_evals "${brit10_gptj}" "strict-small" "${brit10_gptj_alias}" "${MODEL_ROOT}/britannica_10m/${brit10_gptj_alias}"
queue_model_evals "${brit37_llama}" "strict" "${brit37_llama_alias}" "${MODEL_ROOT}/britannica_37m/${brit37_llama_alias}"
queue_model_evals "${brit37_gpt2}" "strict" "${brit37_gpt2_alias}" "${MODEL_ROOT}/britannica_37m/${brit37_gpt2_alias}"
queue_model_evals "${baby10_llama}" "strict-small" "${baby10_llama_alias}" "${MODEL_ROOT}/babylm2026_10m/${baby10_llama_alias}"
queue_model_evals "${baby10_gpt2}" "strict-small" "${baby10_gpt2_alias}" "${MODEL_ROOT}/babylm2026_10m/${baby10_gpt2_alias}"
queue_model_evals "${baby10_gptj}" "strict-small" "${baby10_gptj_alias}" "${MODEL_ROOT}/babylm2026_10m/${baby10_gptj_alias}"
queue_model_evals "${baby37_llama}" "strict" "${baby37_llama_alias}" "${MODEL_ROOT}/babylm2026_37m/${baby37_llama_alias}"
queue_model_evals "${baby37_gpt2}" "strict" "${baby37_gpt2_alias}" "${MODEL_ROOT}/babylm2026_37m/${baby37_gpt2_alias}"

# Students
brit10_kd_gpt2_alias="Britannica10M-Baby-Llama-58M-KD-GPT2-s${SEED}"
brit10_kd_gptj_alias="Britannica10M-Baby-Llama-58M-KD-GPTJ-s${SEED}"
brit10_nokd_alias="Britannica10M-Baby-Llama-58M-NoKD-s${SEED}"
brit37_kd_gpt2_alias="Britannica37M-Baby-Llama-58M-KD-GPT2-s${SEED}"
baby10_kd_gpt2_alias="BabyLM2026-10M-Baby-Llama-58M-KD-GPT2-s${SEED}"
baby10_kd_gptj_alias="BabyLM2026-10M-Baby-Llama-58M-KD-GPTJ-s${SEED}"
baby10_nokd_alias="BabyLM2026-10M-Baby-Llama-58M-NoKD-s${SEED}"
baby37_kd_gpt2_alias="BabyLM2026-37M-Baby-Llama-58M-KD-GPT2-s${SEED}"

brit10_kd_gpt2="$(submit_student_kd "train-${brit10_kd_gpt2_alias}" "afterok:${brit10_llama}:${brit10_gpt2}" "${brit10_kd_gpt2_alias}" "${BRIT10_CORPUS}/train.txt" "${BRIT10_CORPUS}/val.txt" "${BRIT10_TOKENIZER}" "${MODEL_ROOT}/britannica_10m/${brit10_llama_alias}" "${MODEL_ROOT}/britannica_10m/${brit10_gpt2_alias}" "GPT2" "${MODEL_ROOT}/britannica_10m/${brit10_kd_gpt2_alias}")"
brit10_kd_gptj="$(submit_student_kd "train-${brit10_kd_gptj_alias}" "afterok:${brit10_llama}:${brit10_gptj}" "${brit10_kd_gptj_alias}" "${BRIT10_CORPUS}/train.txt" "${BRIT10_CORPUS}/val.txt" "${BRIT10_TOKENIZER}" "${MODEL_ROOT}/britannica_10m/${brit10_llama_alias}" "${MODEL_ROOT}/britannica_10m/${brit10_gptj_alias}" "GPTJ" "${MODEL_ROOT}/britannica_10m/${brit10_kd_gptj_alias}")"
brit10_nokd="$(submit_student_nokd "train-${brit10_nokd_alias}" "${brit10_nokd_alias}" "${BRIT10_CORPUS}/train.txt" "${BRIT10_CORPUS}/val.txt" "${BRIT10_TOKENIZER}" "${MODEL_ROOT}/britannica_10m/${brit10_nokd_alias}")"
brit37_kd_gpt2="$(submit_student_kd "train-${brit37_kd_gpt2_alias}" "afterok:${brit37_llama}:${brit37_gpt2}" "${brit37_kd_gpt2_alias}" "${BRIT37_CORPUS}/train.txt" "${BRIT37_CORPUS}/val.txt" "${BRIT37_TOKENIZER}" "${MODEL_ROOT}/britannica_37m/${brit37_llama_alias}" "${MODEL_ROOT}/britannica_37m/${brit37_gpt2_alias}" "GPT2" "${MODEL_ROOT}/britannica_37m/${brit37_kd_gpt2_alias}")"

baby10_kd_gpt2="$(submit_student_kd "train-${baby10_kd_gpt2_alias}" "afterok:${baby10_llama}:${baby10_gpt2}" "${baby10_kd_gpt2_alias}" "${BABY10_CORPUS}/train.txt" "${BABY10_CORPUS}/val.txt" "${BABY10_TOKENIZER}" "${MODEL_ROOT}/babylm2026_10m/${baby10_llama_alias}" "${MODEL_ROOT}/babylm2026_10m/${baby10_gpt2_alias}" "GPT2" "${MODEL_ROOT}/babylm2026_10m/${baby10_kd_gpt2_alias}")"
baby10_kd_gptj="$(submit_student_kd "train-${baby10_kd_gptj_alias}" "afterok:${baby10_llama}:${baby10_gptj}" "${baby10_kd_gptj_alias}" "${BABY10_CORPUS}/train.txt" "${BABY10_CORPUS}/val.txt" "${BABY10_TOKENIZER}" "${MODEL_ROOT}/babylm2026_10m/${baby10_llama_alias}" "${MODEL_ROOT}/babylm2026_10m/${baby10_gptj_alias}" "GPTJ" "${MODEL_ROOT}/babylm2026_10m/${baby10_kd_gptj_alias}")"
baby10_nokd="$(submit_student_nokd "train-${baby10_nokd_alias}" "${baby10_nokd_alias}" "${BABY10_CORPUS}/train.txt" "${BABY10_CORPUS}/val.txt" "${BABY10_TOKENIZER}" "${MODEL_ROOT}/babylm2026_10m/${baby10_nokd_alias}")"
baby37_kd_gpt2="$(submit_student_kd "train-${baby37_kd_gpt2_alias}" "afterok:${baby37_llama}:${baby37_gpt2}" "${baby37_kd_gpt2_alias}" "${BABY37_CORPUS}/train.txt" "${BABY37_CORPUS}/val.txt" "${BABY37_TOKENIZER}" "${MODEL_ROOT}/babylm2026_37m/${baby37_llama_alias}" "${MODEL_ROOT}/babylm2026_37m/${baby37_gpt2_alias}" "GPT2" "${MODEL_ROOT}/babylm2026_37m/${baby37_kd_gpt2_alias}")"

queue_model_evals "${brit10_kd_gpt2}" "strict-small" "${brit10_kd_gpt2_alias}" "${MODEL_ROOT}/britannica_10m/${brit10_kd_gpt2_alias}"
queue_model_evals "${brit10_kd_gptj}" "strict-small" "${brit10_kd_gptj_alias}" "${MODEL_ROOT}/britannica_10m/${brit10_kd_gptj_alias}"
queue_model_evals "${brit10_nokd}" "strict-small" "${brit10_nokd_alias}" "${MODEL_ROOT}/britannica_10m/${brit10_nokd_alias}"
queue_model_evals "${brit37_kd_gpt2}" "strict" "${brit37_kd_gpt2_alias}" "${MODEL_ROOT}/britannica_37m/${brit37_kd_gpt2_alias}"
queue_model_evals "${baby10_kd_gpt2}" "strict-small" "${baby10_kd_gpt2_alias}" "${MODEL_ROOT}/babylm2026_10m/${baby10_kd_gpt2_alias}"
queue_model_evals "${baby10_kd_gptj}" "strict-small" "${baby10_kd_gptj_alias}" "${MODEL_ROOT}/babylm2026_10m/${baby10_kd_gptj_alias}"
queue_model_evals "${baby10_nokd}" "strict-small" "${baby10_nokd_alias}" "${MODEL_ROOT}/babylm2026_10m/${baby10_nokd_alias}"
queue_model_evals "${baby37_kd_gpt2}" "strict" "${baby37_kd_gpt2_alias}" "${MODEL_ROOT}/babylm2026_37m/${baby37_kd_gpt2_alias}"

echo "Queued full seed sweep."
echo "Seed: ${SEED}"
echo "Sweep root: ${SWEEP_ROOT}"
echo "Models: ${MODEL_ROOT}"
echo "128-token evals: ${RESULTS_DIR}"
echo "256-token Entity evals: ${ET256_RESULTS_DIR}"
echo "Submission log: ${SUBMISSION_LOG}"
