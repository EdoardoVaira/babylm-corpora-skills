#!/bin/bash

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-${PWD}}"
EVAL_REPO="${EVAL_REPO:-${PWD}/babylm-eval/strict}"
PYTHON="${PYTHON:-${PROJECT_DIR}/.venv/bin/python}"
REPLICATES="${REPLICATES:-10000}"
OUTPUT_DIR="${OUTPUT_DIR:-${PROJECT_DIR}/paper/bootstrap_uncertainty}"

cd "${PROJECT_DIR}"
mkdir -p "${OUTPUT_DIR}"

MAIN_BRIT="eval_results_2026_zero_shot"
MAIN_BABY="eval_results_2026_followup_zero_shot"
SEED43="seed_sweeps/seed43_full_sweep_acl_20260520/eval_results_128"

run_pair() {
  local label="$1"
  local first_model="$2"
  local second_model="$3"
  local result_root_first="$4"
  local result_root_second="$5"
  local metric_path="$6"
  local data_dir="$7"
  local task="$8"

  "${PYTHON}" cluster/paired_bootstrap.py \
    --first "${result_root_first}/${first_model}/main/zero_shot/causal/${metric_path}/predictions.json" \
    --second "${result_root_second}/${second_model}/main/zero_shot/causal/${metric_path}/predictions.json" \
    --data-dir "${EVAL_REPO}/evaluation_data/full_eval/${data_dir}" \
    --task "${task}" \
    --replicates "${REPLICATES}" \
    --label "${label}" \
    --output "${OUTPUT_DIR}/${label}.json"
}

for budget in 10M 37M; do
  if [ "${budget}" = "10M" ]; then
    brit_main="Britannica10M-Baby-Llama-58M"
    baby_main="BabyLM2026-10M-Baby-Llama-58M"
  else
    brit_main="Britannica38M-Baby-Llama-58M"
    baby_main="BabyLM2026-37M-Baby-Llama-58M"
  fi
  brit_s43="Britannica${budget}-Baby-Llama-58M-KD-GPT2-s43"
  baby_s43="BabyLM2026-${budget}-Baby-Llama-58M-KD-GPT2-s43"

  run_pair "${budget}-s2023-BLiMP" "${brit_main}" "${baby_main}" \
    "${MAIN_BRIT}" "${MAIN_BABY}" "blimp/blimp_filtered" "blimp_filtered" "blimp"
  run_pair "${budget}-s2023-Supplement" "${brit_main}" "${baby_main}" \
    "${MAIN_BRIT}" "${MAIN_BABY}" "blimp/supplement_filtered" "supplement_filtered" "blimp"
  run_pair "${budget}-s2023-Entity" "${brit_main}" "${baby_main}" \
    "${MAIN_BRIT}" "${MAIN_BABY}" "entity_tracking/entity_tracking" "entity_tracking" "entity_tracking"

  run_pair "${budget}-s43-BLiMP" "${brit_s43}" "${baby_s43}" \
    "${SEED43}" "${SEED43}" "blimp/blimp_filtered" "blimp_filtered" "blimp"
  run_pair "${budget}-s43-Supplement" "${brit_s43}" "${baby_s43}" \
    "${SEED43}" "${SEED43}" "blimp/supplement_filtered" "supplement_filtered" "blimp"
  run_pair "${budget}-s43-Entity" "${brit_s43}" "${baby_s43}" \
    "${SEED43}" "${SEED43}" "entity_tracking/entity_tracking" "entity_tracking" "entity_tracking"
done

echo "Wrote paired-bootstrap results to ${OUTPUT_DIR}"
