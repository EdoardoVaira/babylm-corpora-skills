# Different Corpora, Different Skills? A Paired Study of Small Language Models

Code for our BabyLM 2026 workshop paper (EMNLP 2026). We train small language
models on two contrasting corpora — the 1911 *Encyclopaedia Britannica* and the
BabyLM 2026 strict corpus — at matched word budgets, holding architecture,
tokenizer-training procedure, training recipe, and evaluation protocol fixed,
and find that the corpus choice shapes *which* skills the models acquire, not
just *how well*.

**Paper:** <https://openreview.net/forum?id=r7PDTwW86h>
**Authors:** Edoardo Vaira, Georgios Chavales, Pierre Nugues (Lund University)

## What this is

A single-GPU pipeline that, for each corpus and word budget (10M / 37M):

1. prepares the corpus and a matched train/validation split,
2. trains a corpus-specific 16k BPE tokenizer,
3. trains teacher models (Llama-360M, GPT-2-705M, and — at 10M only —
   GPT-J-705M),
4. distills a 58M Baby-Llama student from a teacher ensemble, plus a matched
   no-distillation student,
5. evaluates every model zero-shot on the BabyLM 2026 suite (BLiMP, BLiMP
   Supplement, EWoK, Entity Tracking, COMPS).

The models are small enough to train from scratch on one NVIDIA A40 in hours
(≈1–6 h per teacher/student at 10M), so the study can be reproduced end-to-end
from this code; trained weights are not distributed.

## Data

- **1911 Encyclopaedia Britannica** (public domain). Available on Hugging Face at
  [`EdoVaira/Encyclopedia-Britannica`](https://huggingface.co/datasets/EdoVaira/Encyclopedia-Britannica),
  or regenerate it with steps 1–4 below (scraped from
  [Wikisource](https://en.wikisource.org/wiki/1911_Encyclop%C3%A6dia_Britannica)).
- **BabyLM 2026 strict corpus.** From the official
  [BabyLM Challenge](https://babylm.github.io/) release (`Strict` variant); we do
  not redistribute it. `10_prepare_hf_corpus.py` prepares matched splits from the
  official Hugging Face dataset.

All splits are deterministic given data-split seed 42. `10_prepare_hf_corpus.py`
also writes a `manifest.json`; see [`MANIFESTS.md`](MANIFESTS.md) for the reported
word and token counts for all tracks.

## Environment

Trained and evaluated with **Python 3.9.25**, single **NVIDIA A40** (CUDA 12.8).

```bash
pip install -r requirements.txt
```

## Reproducing the study

Scripts are numbered in run order; configs are the `*.yaml` files in `configs/`,
each naming its own tokenizer, data, and output paths. Commands below show the
**Britannica 10M** track; other tracks swap the config / paths.

> **Directory naming.** For historical reasons the 10M *Britannica* track uses
> `corpus_split_babylm/` and `models_babylm/`, the 37M *Britannica* track uses
> `corpus_split/` and `models/`, and the *BabyLM 2026* corpus uses
> `corpus_split_babylm2026_10m/` (and `_37m/`). The configs encode these paths.

**1. Britannica corpus** — either download `combined_encyclopedia.txt` from
Hugging Face and run `python3 4_cleanup.py` to produce `encyclopedia_cleaned.txt`,
*or* regenerate everything from scratch:

```bash
python3 1_scraper.py            # Wikisource -> britannica_data/ (JSON)
python3 2_convert_britannica.py # JSON -> britannica_txt/ (TXT)
python3 3_combiner.py           # -> combined_encyclopedia.txt
python3 4_cleanup.py            # -> encyclopedia_cleaned.txt
```

**2. Build matched splits** (article/document boundaries preserved, seed 42):

```bash
# Britannica: 10M and 37M tracks
python3 5_splitter.py --output-dir corpus_split_babylm \
    --train-words 10000000 --val-words 2000000 --seed 42
python3 5_splitter.py --train-words 37000000 --val-words 1000000 --seed 42

# BabyLM 2026: 10M and 37M tracks from the official HF dataset
python3 10_prepare_hf_corpus.py --dataset BabyLM-community/BabyLM-2026-Strict \
    --output-dir corpus_split_babylm2026_10m --train-words 10000000 --val-words 2000000 --seed 42
python3 10_prepare_hf_corpus.py --dataset BabyLM-community/BabyLM-2026-Strict \
    --output-dir corpus_split_babylm2026_37m --train-words 37000000 --val-words 1000000 --seed 42
```

**3. Train a per-track 16k BPE tokenizer:**

```bash
python3 6_tokenizer.py --corpus-path corpus_split_babylm/train.txt \
    --output-file models_babylm/tokenizer-clean.json
```

**4. Train teachers** (GPT-J only at the 10M budget):

```bash
python3 7_train_teachers.py --config configs/llama-360M-babylm.yaml
python3 7_train_teachers.py --config configs/gpt-705M-babylm.yaml
python3 7_train_teachers.py --config configs/gptj-705M-babylm.yaml   # 10M only
```

**5. Distill the 58M student, and train the no-distillation baseline:**

```bash
python3 8_train_student.py \
    --train-path corpus_split_babylm/train.txt \
    --eval-path  corpus_split_babylm/val.txt \
    --tokenizer-path models_babylm/tokenizer-clean.json \
    --teacher-llama-dir models_babylm/Llama-360M \
    --teacher-gpt-dir   models_babylm/GPT2-705M --teacher-gpt-type GPT2 \
    --output-dir models_babylm/Baby-Llama-58M

python3 11_train_student_nokd.py \
    --train-path corpus_split_babylm/train.txt \
    --eval-path  corpus_split_babylm/val.txt \
    --tokenizer-path models_babylm/tokenizer-clean.json \
    --output-dir models_babylm/Baby-Llama-58M-NoKD
```

The configs for the 37M and BabyLM 2026 tracks (`*-babylm2026-*.yaml`) follow
the same pattern.

### Evaluation

We evaluate with the BabyLM 2026 strict evaluation pipeline, pinned to the exact
checkout we used:

```bash
git clone https://github.com/babylm-org/babylm-eval
git -C babylm-eval checkout 467793f8809fe56f68b0d26f170da5a0cfcb7e0b

export EVAL_REPO=babylm-eval/strict   # the strict-track subdirectory
python3 cluster/patch_babylm_eval_context_limit.py  # left-truncate at the model's context limit
python3 cluster/patch_babylm_eval_py39.py           # match/case -> if/elif for Python 3.9
```

Both patch scripts edit files inside `$EVAL_REPO` in place. `cluster/eval_2026_strict.slurm`
then wraps the zero-shot invocation.

### Matched-exposure control

`cluster/queue_stepmatch_pipeline.sh` and the `*-stepmatch.yaml` configs retrain
the BabyLM 2026 10M family with optimizer steps capped to the Britannica counts,
matching total training exposure while keeping the corpus and tokenizer fixed
(appendix of the paper).

## Repository layout

```
1_scraper.py … 11_train_student_nokd.py   numbered pipeline (data → train)
custom_dataset.py                          128-token slice dataset
configs/                                   model + track configs
cluster/                                   Slurm wrappers + analysis scripts
MANIFESTS.md                               split word/token counts, main results
requirements.txt
```

`cluster/` also holds the paper's analysis code: `paired_bootstrap.py`
(hierarchical bootstrap CIs), `ensemble_entity_tracking.py` (teacher-ensemble
baseline), and the 256-token context re-evaluation scripts. The cluster scripts
take their paths from environment variables (`PROJECT_DIR`, `EVAL_REPO`,
`RESULTS_DIR`), defaulting to the current directory.

## Citation

```bibtex
@inproceedings{vaira2026corpora,
  title     = {Different Corpora, Different Skills? A Paired Study of Small Language Models},
  author    = {Vaira, Edoardo and Chavales, Georgios and Nugues, Pierre},
  booktitle = {Proceedings of the BabyLM Workshop (EMNLP 2026)},
  year      = {2026}
}
```

## License

Code released under the MIT License (see `LICENSE`). The distillation recipe and
teacher architectures follow BabyLlama (also MIT). The 1911 Britannica text is
public domain; the BabyLM 2026 corpus is governed by the BabyLM Challenge's
terms.
