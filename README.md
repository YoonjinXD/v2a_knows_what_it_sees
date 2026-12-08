# Detecting Sounds You Hear but Cannot See

DL4M final project (Yoonjin Chung, Yuehan Huang, Yu-min Wang).

**Problem.** Video-to-audio (V2A) models learn from real videos, and many VGGSound clips contain **off-screen
sounds**: sounds whose source is not in the picture. A goat bleats on screen while the person behind the camera
laughs; a V2A model trained on that clip learns "goat ⇒ laughter" and later adds sounds with no visible source.
In VGGSounder, **56% of clips** have at least one audible-only label
([results/data/labels_summary.md](results/data/labels_summary.md)).

**Approach.** Two stages:

| Stage | Question | How |
|---|---|---|
| **1 · Detection** | Which of the 309 VGGSound classes are heard but not seen in this clip? | **Method A**: frozen taggers + an LLM judge (no training) · **Method B**: trained class-query decoders on frozen encoders |
| **2 · Removal** | Take that sound out of the audio | SAM Audio, prompted with the class name; the residual is the cleaned soundtrack |

## Dataset: VGGSounder

15,069 labeled 10 s clips, 309 classes. Each label says whether the sound is **A** (audible only, i.e.
off-screen), **V** (visible only) or **AV** (both); labels have no time span. Clips are split **by YouTube video**
(all clips of one video in one split), stratified over classes. After dropping 174 clips with silent or too short
media: **train 12,656 / val 765 / test 1,474**. Model selection uses val only; the test split is locked
(`data/splits/test.txt`, sha256 in [results/data/splits_summary.md](results/data/splits_summary.md)).

Off-screen pair = class labeled A in the clip. Every method outputs an off-screen score per (clip, class) pair and
is scored with the same metrics ([src/v2a_offscreen/eval/](src/v2a_offscreen/eval/)): **Pooled AP** (all pairs
together), **Macro AP** (AP per class, mean over classes), and **Precision / Recall / F1** at one threshold for all
classes, tuned on val.

## Method A: taggers + LLM judge ([method_a/](method_a/README.md), Yu-min Wang)

Training-free. Audio taggers (PANNs + BEATs), an audio captioner (Audio Flamingo 3) and a video tagger
(Qwen2.5-VL) describe the clip; an LLM judge (Claude) decides for each heard sound whether its source is on screen.
The judged sounds are then placed in VGGSound classes.

![Method A](method_a/figures/pipeline.png)

| Method A (**test**, 1,474 clips) | Macro AP | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Audio + video taggers | 0.114 | 0.202 | 0.257 | 0.226 |
| Audio + video taggers, classes placed by an LLM | 0.214 | 0.347 | 0.199 | 0.253 |
| + audio captioner as reviewer | 0.218 | 0.385 | 0.247 | 0.301 |

Reproduce from the saved judge outputs: `method_a/code/evaluate.py` (commands in
[method_a/README.md](method_a/README.md#step-by-step)); full analysis in
[method_a/outputs/test/eval/RESULTS.md](method_a/outputs/test/eval/RESULTS.md).

## Method B: trained decoders on frozen encoders ([src/v2a_offscreen/](src/v2a_offscreen/), Yoonjin Chung, Yuehan Huang)

Frozen **PE-AV** encodes 10 s of video (300 frame tokens) and audio (250 tokens); its text encoder embeds the 309
class names. Class-query transformer decoders (2 layers, d = 512) ask per class:

- **v1**: an audio decoder (*can class k be heard?*, A) and a video decoder (*can it be seen?*, V);
  off-screen score O = σ(z_A)·(1 − σ(z_V)).
- **v2**: v1 + a sync decoder on PE-AV's fused tokens (*is the visible thing the one making the sound?*).
  Design: [docs/v2_sync_design.md](docs/v2_sync_design.md).
- **v3**: v1's decoders frozen; a third decoder reads all 618 A / V answers and outputs O directly.
  Design: [docs/v3_design.md](docs/v3_design.md).

![Method B (v3)](docs/figures/v3_pipeline.png)

| Method B (**val**, 765 clips; mean of 2 seeds) | Pooled AP | Macro AP | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| v1 (A + V decoders) | 0.370 | 0.403 | 0.441 | 0.403 | 0.421 |
| v2 (+ sync decoder; 1 seed) | 0.363 | 0.407 | 0.454 | 0.375 | 0.411 |
| v3 (+ off-screen decoder) | 0.380 | 0.434 | 0.460 | 0.419 | 0.437 |
| v3 + mixup in A / V | 0.437 | 0.476 | 0.479 | 0.475 | 0.474 |
| v3 + mixup + cross-fit answers | **0.458** | **0.510** | **0.526** | 0.449 | **0.478** |

Every run: [results/stage1/summary_ap.md](results/stage1/summary_ap.md) (`scripts/method_b/evaluate.py`); table
figure: `scripts/figures/results_table.py`. How each row was found: [docs/development_log.md](docs/development_log.md).

**Other encoders** (Yuehan Huang, [notebooks/method_b/dacvae_pe_core/](notebooks/method_b/dacvae_pe_core/README.md)):
the same v1 recipe with the learned off-screen head on DAC-VAE audio + PE-Core video tokens reaches val Macro AP
0.219 / F1 0.275 (test 0.182 / 0.274), against 0.430 / 0.452 for PE-AV with the same head. The gap is in hearing
(mAP A 0.18 vs 0.60).

> Method A is scored on test and Method B on val, so the two tables are not a head-to-head comparison.

## Stage 2: removal with SAM Audio (Yuehan Huang)

SAM Audio takes the original audio and a text prompt (the off-screen class from Stage 1) and returns the target
(the separated sound) and the residual (everything else), which is the cleaned soundtrack. Nothing is trained.
It runs in Colab notebooks: [06_inspect_clip_and_sam_audio_colab.ipynb](notebooks/method_b/dacvae_pe_core/06_inspect_clip_and_sam_audio_colab.ipynb)
(Method B scores → SAM Audio) and [method_a/run_sam_audio_colab.ipynb](method_a/run_sam_audio_colab.ipynb).
Separation quality was judged by listening, not measured.

## Repository layout

```
method_a/                 Method A (taggers + LLM judge), self-contained: code/, Colab notebooks, outputs/, README
src/v2a_offscreen/        Method B as a package
  data/                   answer key, splits, media decoding, HF downloads, embedding store, sync examples (v2)
  encoders/               frozen PE-AV wrapper (+ fusion), AST
  models/                 query_decoder (shared), v1, v2 (sync), v3
  training/               train_v1 / train_v2 / train_v3, common helpers, losses, augmentation, v3 answers
  eval/                   metrics (AP, F1, thresholds) and run reports
  inference/              decision rule, Predictor (run a checkpoint on any video)
  viz/                    figures for the notebooks only
scripts/
  data/                   download labels / media / models, check labels and media, make the (locked) splits
  features/               extract PE-AV, AST, DAC-VAE + PE-Core tokens
  method_b/               run_v0, train_v1, train_v2, answer_split, train_v3, evaluate
  figures/                talk figures (results table, v3 pipeline)
cluster/                  one script per step for the GPU cluster (cluster/README.md)
configs/                  data config; model configs v0 / v1 / v2 / v3
notebooks/method_b/       01 v0 zero-shot · 02 v1 decoders · 03 inference on any video · walkthrough · dacvae_pe_core/
results/                  small, tracked summaries: data checks, every Method B run (results/stage1/<run>/)
docs/                     project overview (design notes), v2 / v3 designs, development log, figures
tests/                    unit tests (pytest)
data/                     splits/ and samples.csv tracked; media, embeddings and models git-ignored
```

The code as it was during development (before this layout) is kept on the branch `archive/pre-submission`; the
teammates' original work is on the branches `Tagger` (Method A) and `DACVAE&PE-Core` (DAC-VAE + PE-Core).

## Running Method B

Laptop (val split only; Python 3.12, [uv](https://docs.astral.sh/uv/)):

```bash
uv venv --python 3.12 && uv pip install -e ".[dev]"
.venv/bin/python scripts/data/download_labels.py          # labels, pinned + checksummed
.venv/bin/python scripts/data/download_split.py --split val
.venv/bin/python -m pytest
.venv/bin/python scripts/method_b/evaluate.py             # re-score every run from its saved val logits
```

Training runs on the cluster, one step per script: download (1–3), extract PE-AV tokens (4), v0 (5), v1 (6),
v2 (7), AST (8), cross-fit answers for v3 (9), v3 (10). Commands and run lists: [cluster/README.md](cluster/README.md).
The best Stage 1 model is `v3` (`scripts/method_b/train_v3.py --name v3`, on the answers of
`cluster/09_v3_answers.sh`). To run a trained v1 checkpoint on any video: `notebooks/method_b/03_inference.ipynb`.

## References

VGGSound · VGGSounder (Zverev et al., ICCV 2025) · PE-AV · SAM Audio · Query2Label / ML-Decoder · Synchformer.
Full list in [docs/project_overview.md](docs/project_overview.md#references).
