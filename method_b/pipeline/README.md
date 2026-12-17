# Pipeline: from the raw data to v3, on one machine

One shell script per step, run from anywhere (each one moves to the repo root). They use `.venv/bin/python` when it
exists (step 0), otherwise `python3`; set `PYTHON=...` to use another one, and `WORKERS=n` for the number of
parallel media decoders (default: the CPU count, at most 8). Every step can be run again: downloads and the token
extraction resume, and the training steps skip a run whose checkpoint (`outputs/stage1/<name>/best.pt`) already
exists on this machine.

| Step | Script | What it does | Needs | Time (estimate) |
|---|---|---|---|---|
| 0 | `00_setup.sh` | `.venv` with PyTorch and this package (`TORCH_INDEX_URL=...` for a CUDA build) | Python ≥ 3.10 | ~5 min |
| 1 | `01_download_data.sh` | VGGSounder labels + VGGSound media (31 parquet shards), checksummed | 31 GB of disk | ~30 min |
| 2 | `02_prepare_data.sh` | Unpack the clips, probe them, check the labels | CPU | ~20–60 min |
| 3 | `03_download_models.sh [ast-audioset]` | PE-AV large (8.9 GB), or the AST tagger (346 MB) | | ~5–15 min |
| 4 | `04_extract_pe_av.sh smoke\|full [n i]` | PE-AV tokens of every clip → `data/embeddings/pe-av-large` (~30 GB); `smoke` tries 160 clips end to end | GPU | ~8 h on one A100 |
| 5 | `05_v0.sh` | v0, zero-shot PE-AV on val | | ~1 min |
| 6 | `06_train_v1.sh <name> [key=value ...]` | v1: the A and V decoders | GPU | ~10–40 min |
| 7 | `07_train_v2.sh <name> [key=value ...]` | v2: the sync decoder on PE-AV's fusion, over a v1 run | GPU | ~20–40 min |
| 8 | `08_extract_ast.sh` | AST tokens, only for v1 runs with `audio_extra=ast` | GPU | ~15–45 min |
| 9 | `09_v3_answers.sh [folds\|insample [run]]` | The A / V answers v3 trains on: 4 cross-fit v1 runs, or a run's in-sample answers | GPU | ~4 × 20 min |
| 10 | `10_train_v3.sh <name> [key=value ...]` | v3: the off-screen decoder over the answers | GPU | ~5–15 min |
| 11 | `11_evaluate.sh` | Re-score every run → `evaluation/results/summary.md`, the results table figure | CPU | seconds |
| 12 | `12_final_test.sh check\|final` | The one-time test evaluation of the baseline and the off-screen classifier, at the val thresholds → `evaluation/results/final_test/` (`check` runs val through the same code first) | GPU | ~5 min |

`reproduce.sh` runs them in order for every run of the talk's table. The `key=value` overrides change the model
config (`configs/model/v1_av.yaml`, `v2_sync.yaml`, `v3.yaml`); each run writes `evaluation/results/<name>/` and its
checkpoint `outputs/stage1/<name>/`.

## The runs of the talk's table

| Row | Runs | Command |
|---|---|---|
| v1 (A + V decoders) | `v1_base_r2`, `v1_base_r2_s1` | `06_train_v1.sh v1_base_r2` (seed 1: `train.seed=1`) |
| v2 (+ sync decoder) | `v2_fusion` | `07_train_v2.sh v2_fusion base_run=v1_base_r2_s1` |
| v3 (+ off-screen decoder) | `v3_plain`, `v3_plain_s1` | `09_v3_answers.sh insample v1_base_r2`, then `10_train_v3.sh v3_plain answers.source=insample answers.insample_run=v1_base_r2` |
| v3 + mixup in A / V | `v3_insample`, `v3_insample_s1` | `06_train_v1.sh v1_r5_off_mixup offscreen_head=true augment.mixup=0.4`, `09_v3_answers.sh insample`, then `10_train_v3.sh v3_insample answers.source=insample` |
| v3 + mixup + cross-fit answers | `v3`, `v3_s1` | `09_v3_answers.sh folds`, then `10_train_v3.sh v3` |
| v3 + mixup in v3 | `v3_mix`, `v3_mix_s1` | `10_train_v3.sh v3_mix augment.mixup=0.4` |

The other runs in `evaluation/results/` (rounds 1–4 of v1, `v2_learned`) were the exploration behind these rows;
their configs are in each run's `run.json`, and [docs/development_log.md](../../docs/development_log.md) says what
each one asked.

## Smaller machines

Without a GPU or the full download, use the val split only: `python data/scripts/download_split.py --split val`
(765 clips, 1.4 GB) and step 3. The notebooks in `method_b/notebooks/pe-av/` then run PE-AV and the trained
decoders on single val clips (Apple silicon and CPU work; ~2 min per clip), and read every run's val results from
`evaluation/results/`. The checkpoints are not in the repo (~85–130 MB each): train the run (step 6) to get one.
