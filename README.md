# V2A Knows What It Sees

DL4M final project: **finding and removing off-screen sounds in video** to give video-to-audio (V2A) models cleaner training data.

Many VGGSound clips contain a sound whose source is not in the picture. Example: a goat bleats on screen while the person behind the camera laughs. A V2A model trained on such clips learns to "hallucinate" laughter for goat videos. This project builds a tool that flags these off-screen sounds and removes them. In VGGSounder, **56% of clips** have at least one audible-only label ([results/data/labels_summary.md](results/data/labels_summary.md)).

Full design: [docs/project_overview.md](docs/project_overview.md)

## Pipeline

| Stage | Question | Trained? |
|---|---|---|
| **Stage 1: Find** | Which sounds in this clip are off-screen? | Yes (main work) |
| **Stage 2: Remove** | Take that sound out of the audio | No (existing tools) |

**Stage 1.** Frozen PE-AV encoders produce video, audio, fused-AV, and class-name embeddings. Trained class-query decoders then score every one of the 309 VGGSound classes:

- **A** (audible): can I hear it? Uses audio only.
- **V** (visible): can I see its source? Uses video only.
- **S** (in sync): is the visible thing the one making the sound? Uses fused AV. *Added in phase 4.*

Decision rule: a class is **off-screen** if its off-screen score `O = σ(z_A)·(1−σ(z_V))` (heard and not seen; with S in phase 4, `σ(z_A)·(1−σ(z_V)·σ(z_S))`) clears one threshold `t_O`, the same for all 309 classes, tuned on val by best off-screen F1. Stage 1 is scored with plain metrics: mAP (no threshold), F1 and accuracy at the threshold ([src/v2a_offscreen/eval/metrics.py](src/v2a_offscreen/eval/metrics.py)).

![Stage 1](docs/figures/stage1_overview.png)

**Stage 2.** Stem separator, then PE-A-Frame (span), then SAM Audio (separate), then verifier.

## Workflow

| Phase | What | Status |
|---|---|---|
| 1 | Download VGGSounder labels (v1.0) and media | labels: done · media: [cluster steps 1–2](cluster/README.md) |
| 2 | Check and verify labels and media. All 15k clips live on the GPU server; ~30 train clips live on the laptop | done: [labels](results/data/labels_summary.md) · [splits](results/data/splits_summary.md) · [samples](results/data/media_samples.md) · [all media](results/data/media_all.md) · [exclusions](results/data/exclusions.md) |
| 3 | **Baseline Stage 1 without sync**: v0 zero-shot, then v1 (A + V decoders) with analysis and training exploration | v0 and 24 v1 runs scored on val, all the same way: [results/stage1/summary.md](results/stage1/summary.md) · team notebooks, one per version: [02](notebooks/method_b/01_v0_zero_shot.ipynb) (v0), [03](notebooks/method_b/02_v1_av_decoders.ipynb) (v1 vs v0) · evaluation simplified on 2026-12-02 (global thresholds, plain metrics; the calibrations are gone) · round 4 (2026-12-04, 2 seeds each, [commands](cluster/README.md#v1-round-4-steps-6-and-8)): only the learned off-screen score helps (off-screen F1 0.460 / 0.444 against the defaults' 0.426 / 0.416); AST as a second audio encoder, token masking and mixup leave off-screen F1 where it was; the asymmetric loss lowers it (0.374 / 0.366) · round 5 (2026-12-04): learned off-screen score + mixup is the best single setting so far (mAP off 0.446 / 0.438, F1 off 0.457 / 0.464) |
| 4 | Add the AV fusion encoder + Sync decoder (v2); measure the gain over the baseline | design: [docs/v2_sync_design.md](docs/v2_sync_design.md) · code ready ([cluster step 7](cluster/README.md#v2-round-1-step-7): PE-AV fusion vs learned-fusion control) · round 1 (2026-12-03, on `v1_base_r2_s1`): S did not learn sync from either input (matching vs shifted AUC 0.50, vs swapped 0.54) and settled on a per-class prior; off-screen F1 0.411 / 0.410 against the base's 0.416: [v2_fusion](results/stage1/v2_fusion/summary.md), [v2_learned](results/stage1/v2_learned/summary.md) |
| 4b | v3: an off-screen decoder that reads the A / V answers of the frozen v1 decoders (query: class text + its own A, V; keys / values: all 618 answers; no product rule) | design: [docs/v3_design.md](docs/v3_design.md) · pre-check (2026-12-05): v1 fits its own training clips 1.4–1.8× more tightly than val, so v3 trains on cross-fit answers · code ready (2026-12-05): [cluster steps 9–10](cluster/README.md#v3-steps-9-and-10) · step 9 (2026-12-07): held-out answers have val-like BCE (A 0.018–0.021 vs val 0.018; own training clips 0.003–0.009), the first 4 jobs drew different folds (set order varies with Python's hash seed), fixed and re-run · in-sample control (2026-12-07): mAP off 0.485 / 0.467, F1 off 0.476 / 0.472 against `v1_r5_off_mixup`'s 0.446 / 0.438 and 0.457 / 0.464 on the same A / V; overfits after ~epoch 15 · **v3 (cross-fit, 2026-12-07): mAP off 0.515 / 0.505, F1 off 0.485 / 0.472** against `v1_r5_off_mixup`'s 0.446 / 0.438 and 0.457 / 0.464. Its val answers are the mean of the 4 fold models, which are better than one model's (mAP A 0.650 vs 0.610, V 0.704 vs 0.680; the product rule on them: mAP off 0.432); over that product rule v3 adds +0.083 / +0.073, like the in-sample control over its own (+0.075 / +0.057). It also beats averaging the v1 heads' logits (2 seeds 0.461, 4 runs 0.467). Val mAP off peaks between epochs 3 and 14 (0.50 ± 0.01) and falls to 0.40 by epoch 30 (val loss lowest at epochs 3–6), so the best-epoch pick flatters it by ~0.01: [v3](results/stage1/v3/summary.md) · all runs with Pooled / Macro AP, P, R, F1: [summary_ap.md](results/stage1/summary_ap.md) · ablation (2026-12-07): structure first (v1, v2, v3 on the same plain A / V decoders), then one technique per row on v3 ([table](docs/figures/results_table.png), [commands](cluster/README.md#v3-ablation-structure-first-then-one-technique-at-a-time)); ablation results (2026-12-07, Macro AP / F1, mean of 2 seeds): structure on the plain decoders v1 0.403 / 0.421, v2 0.407 / 0.411 (1 seed), v3 0.434 / 0.437 (+0.040 over the product rule on the same answers); then + mixup in A / V 0.476 / 0.474, + cross-fit 0.510 / 0.478, + mixup in v3 0.519 / 0.475 (+0.009 Macro AP, within seed noise; Pooled AP and F1 slightly down) |
| 5 | Stage 2: removal with frozen tools, plus Test-Mix and Test-Listen | |

**Where things run.** The laptop holds the **val split** (765 clips, 1.4 GB) and the PE-AV weights, and is where results get checked by eye in notebooks ([notebooks/01_explore_v0.ipynb](notebooks/01_explore_v0.ipynb): random val clips → what the encoder sees → zero-shot A/V against the answer key). Notebooks 02 (v0) and 03 (v1) are for the team, one per Stage 1 version: one val clip through the whole pipeline (how the data is represented, how the version is trained, how its threshold is picked, what it decides) and its val results, v1 against v0. They read what cluster steps 5 and 6 wrote and train nothing themselves. The GPU cluster holds all 15k clips (31 GB), the cached embeddings (~30 GB) and the training runs. Claude has no server access: you run `cluster/<step>.sh`, push the small summaries in `results/`, and Claude reads them ([cluster/README.md](cluster/README.md)). The test split never leaves the cluster and isn't opened until the final evaluation.

## Data in one paragraph

VGGSounder v1.0 has **15,069 labeled clips**, 309 classes, and 37,395 (clip, label) rows. Each label is marked **AV** (21,914), **A**-only (14,236), or **V**-only (1,245), and each clip has background-music, voice-over, and static-image flags. Media (10 s each, 16 kHz mono wav, h264 video at mixed fps and resolution) come from HF `11hu83/vggsound`. The split is **by YouTube video** (565 videos hold more than one clip) and stratified over classes: train 12,798 / val 778 / test 1,493, and all 309 classes appear in test. The test split is locked. The server media check ([results/data/media_all.md](results/data/media_all.md)) found 174 labeled clips with silent audio or less than 8 s of media. They are excluded at load time ([results/data/exclusions.md](results/data/exclusions.md)); shorter clips that remain are padded and masked.

## Repository layout

```
cluster/            GPU scripts (setup, DTN download, Slurm jobs), see cluster/README.md
configs/            YAML configs (data, model v0/v1/v2, stage 2)
data/               labels, media, embeddings (git-ignored); splits/ and samples/samples.csv tracked
results/            small summaries, tracked (label check, splits, media checks, later: metrics)
annotations/        hand labels (Test-Sync)
docs/               project overview + figures
notebooks/          exploration
scripts/            entry points, see scripts/README.md
src/v2a_offscreen/
  data/             VGGSounder answer key, stratified video-level splits, sync examples
  encoders/         frozen PE-AV wrapper
  models/           class-query decoder, Stage 1 model (A / V / S)
  training/         BCE loss, training loop
  inference/        decision rule
  stage2/           removal pipeline (frozen tools)
  eval/             metrics, Test-Mix builder
tests/              unit tests
outputs/            checkpoints, predictions, cleaned clips (git-ignored)
```

## Setup (laptop)

```bash
uv venv --python 3.12 && uv pip install -e ".[dev]"
.venv/bin/python scripts/data/download_labels.py      # labels, pinned + checksummed
.venv/bin/python scripts/data/download_samples.py     # ~30 train clips -> data/samples/
.venv/bin/python -m pytest
```

## Key references

VGGSound · VGGSounder · PE-AV · SAM Audio · Query2Label / ML-Decoder · Synchformer · Diff-Foley. Full list in [docs/project_overview.md](docs/project_overview.md#references).
