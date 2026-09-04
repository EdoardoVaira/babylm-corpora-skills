# Split manifests and results

All numbers are seed 2023 for models and data-split seed 42 for corpora, matching
the paper. Splits regenerate deterministically from this code; `10_prepare_hf_corpus.py`
also writes a `manifest.json` next to each split it produces.

## Training-token counts

Word budgets count source words before document-boundary markers; BPE token
counts use each track's own tokenizer and include the `<s>`/`</s>` markers.

| Corpus       | Budget | Source words | Boundary markers | BPE train tokens | Tokens/word |
|--------------|-------:|-------------:|-----------------:|-----------------:|:-----------:|
| Britannica   | 10M    |  10,000,066  |          18,362  |     14,216,855   |    1.42     |
| BabyLM 2026  | 10M    |  10,000,092  |       2,331,378  |     19,518,278   |    1.95     |
| Britannica   | 37M    |  37,002,217  |          68,590  |     52,559,454   |    1.42     |
| BabyLM 2026  | 37M    |  37,002,217  |       8,605,126  |     72,172,588   |    1.95     |

At a matched word budget, BabyLM 2026 yields ~1.37× as many BPE tokens as
Britannica (partly from many more short documents / boundary markers).

## BabyLM 2026 split manifests

| Split           | Train words | Train docs | Val words | Val docs | Source rows |
|-----------------|------------:|-----------:|----------:|---------:|------------:|
| BabyLM 2026 10M |  10,000,092 |  1,165,689 | 2,027,481 |  236,073 |   1,401,762 |
| BabyLM 2026 37M |  37,002,217 |  4,302,563 | 1,003,428 |  116,690 |   4,419,253 |

## Main results — 58M students (zero-shot, seed 2023)

| Corpus / budget  | Student            | BLiMP | Supp  | EWoK  | Entity | COMPS |
|------------------|--------------------|------:|------:|------:|-------:|------:|
| Britannica 10M   | KD (Llama+GPT-2)   | 64.69 | 46.60 | 49.81 |  37.10 | 51.23 |
| Britannica 10M   | KD (Llama+GPT-J)   | 64.19 | 46.27 | 51.02 |  37.26 | 51.21 |
| Britannica 10M   | no KD              | 63.01 | 47.45 | 50.84 |  26.11 | 50.63 |
| BabyLM 2026 10M  | KD (Llama+GPT-2)   | 71.76 | 56.83 | 50.08 |  14.83 | 52.00 |
| BabyLM 2026 10M  | KD (Llama+GPT-J)   | 71.10 | 56.42 | 50.26 |  14.68 | 52.22 |
| BabyLM 2026 10M  | no KD              | 69.89 | 57.40 | 50.97 |  23.14 | 51.68 |
| Britannica 37M   | KD (Llama+GPT-2)   | 65.95 | 51.08 | 50.36 |  21.80 | 53.42 |
| Britannica 37M   | no KD              | 64.66 | 47.87 | 50.58 |  22.22 | 53.27 |
| BabyLM 2026 37M  | KD (Llama+GPT-2)   | 76.27 | 56.82 | 51.24 |  17.10 | 54.66 |
| BabyLM 2026 37M  | no KD              | 74.57 | 56.47 | 50.93 |  16.73 | 54.18 |

## Matched-exposure control — BabyLM 2026 10M (seed 2023)

Optimizer steps capped to the corresponding Britannica 10M runs.

| Model               | Steps  | Eff. epochs | BLiMP | Supp  | EWoK  | Entity | COMPS |
|---------------------|-------:|:-----------:|------:|------:|------:|-------:|------:|
| Llama-360M teacher  |  3,472 |    2.91     | 68.91 | 57.59 | 50.60 |  20.52 | 51.51 |
| GPT-2-705M teacher  |  2,604 |    4.37     | 69.14 | 53.66 | 50.12 |  14.24 | 51.65 |
| Baby-Llama-58M (KD) | 20,826 |    4.37     | 70.22 | 56.39 | 50.95 |  16.40 | 51.66 |
| Baby-Llama-58M (no KD) | 20,826 | 4.37     | 68.82 | 56.36 | 50.40 |  27.39 | 51.64 |

See the paper for the full sweep (teachers, second seed, bootstrap intervals, and
256-token-context Entity Tracking).
