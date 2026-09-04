#!/bin/bash

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-${PWD}}"
PYTHON="${PYTHON:-python3}"
DATASET="${DATASET:-BabyLM-community/BabyLM-2026-Strict}"
SPLIT="${SPLIT:-train}"
TEXT_COLUMN="${TEXT_COLUMN:-text}"
SEED="${SEED:-42}"
CACHE_DIR="${CACHE_DIR:-${PROJECT_DIR}/.cache/huggingface/datasets}"

TRAIN_10M="${TRAIN_10M:-10000066}"
VAL_10M="${VAL_10M:-2027481}"
TRAIN_37M="${TRAIN_37M:-37002217}"
VAL_37M="${VAL_37M:-1003387}"

cd "${PROJECT_DIR}"
mkdir -p .cache models_babylm2026_10m models_babylm2026_37m

export XDG_CACHE_HOME="${PROJECT_DIR}/.cache"
export HF_HOME="${PROJECT_DIR}/.cache/huggingface"
export TRANSFORMERS_CACHE="${HF_HOME}/transformers"
export HF_DATASETS_CACHE="${CACHE_DIR}"
export TOKENIZERS_PARALLELISM=false

"${PYTHON}" 10_prepare_hf_corpus.py \
  --dataset "${DATASET}" \
  --split "${SPLIT}" \
  --text-column "${TEXT_COLUMN}" \
  --output-dir "corpus_split_babylm2026_10m" \
  --train-words "${TRAIN_10M}" \
  --val-words "${VAL_10M}" \
  --seed "${SEED}" \
  --selection random \
  --cache-dir "${CACHE_DIR}"

"${PYTHON}" 10_prepare_hf_corpus.py \
  --dataset "${DATASET}" \
  --split "${SPLIT}" \
  --text-column "${TEXT_COLUMN}" \
  --output-dir "corpus_split_babylm2026_37m" \
  --train-words "${TRAIN_37M}" \
  --val-words "${VAL_37M}" \
  --seed "${SEED}" \
  --selection random \
  --cache-dir "${CACHE_DIR}"

"${PYTHON}" 6_tokenizer.py \
  --corpus-path "corpus_split_babylm2026_10m/train.txt" \
  --output-file "models_babylm2026_10m/tokenizer-clean.json"

"${PYTHON}" 6_tokenizer.py \
  --corpus-path "corpus_split_babylm2026_37m/train.txt" \
  --output-file "models_babylm2026_37m/tokenizer-clean.json"
