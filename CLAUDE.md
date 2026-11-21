# CLAUDE.md: V2A Knows What It Sees

Context for Claude Code in this repository. Read this first.

## What this project is

DL4M final project. Stage 1 finds which sounds in a VGGSound clip are **off-screen**, by scoring each of the 309 classes for A (audible), V (visible) and S (in sync) with frozen PE-AV encoders and trained class-query decoders. Stage 2 removes those sounds with frozen tools. Design: [docs/project_overview.md](docs/project_overview.md) (the meeting notes; section numbers below refer to it).

## Workflow (agreed with the user, 2026-11-15)

1. Download VGGSounder data and labels.
2. Check and verify the labels. All clips go on the GPU server; only ~30 train clips go on the laptop.
3. Stage 1 **baseline without the sync encoder/decoder** (v0 zero-shot, then v1 A + V decoders), with thorough analysis and training exploration.
4. Then add the AV fusion encoder + Sync decoder (v2) and measure how much it helps over the baseline.
5. Only after Stage 1 exploration is done: Stage 2.

Current status is in the README's Workflow table. Keep it up to date.

## Hard rules

1. **The test split is locked** (`data/splits/test.txt`, sha256 in `results/data/splits_summary.md`). Never regenerate it. Never look at test clips, and never report test scores during development. Model selection uses val only.
2. **Splits group by YouTube id** (first 11 chars of the clip id), never by clip id. 174 labeled clips with unusable media (silent audio, or shorter than 8 s) are listed in `data/splits/exclude.csv` and dropped at load time by `split_ids`. The rule was fixed from the media check alone; never extend it based on model outputs.
3. **Claude has no server access.** Cluster work is a `cluster/<step>.sh` the user runs, which leaves small summaries in `results/` for the user to push. Big files (media, embeddings, checkpoints, logs) never go into git. See [cluster/README.md](cluster/README.md).
4. **Large downloads run on the data transfer node** (`dtn.torch.hpc.nyu.edu`), not the login node. Compute jobs go through Slurm and never pass `--partition`.
5. **Data sources are pinned** (VGGSounder commit, HF revision, sha256 manifests). If one changes, update the pin and the checksum together.
6. The sync decoder (S) stays out of everything until phase 4. The baseline must be a clean A + V comparison point.

## Data facts (from results/data/)

- Labels: `vggsounder+background-music.csv` (v1.0, all 15,069 labeled clips). `modality` A / V / AV gives the answer key: A ⇒ A=1, V=0; AV ⇒ A=1, V=1; unlisted classes are 0.
- Meta flags per clip: background_music 20%, voice_over 20%, static_image 11%. These are useful evaluation slices; voice-over and background music are typical off-screen sounds.
- Media: 10 s clips, 16 kHz mono wav, h264 video at **mixed fps (25 / 29.97 / 30) and resolution**. Resample frames to a fixed rate before encoding; don't assume 300 frames.

## Encoder facts (PE-AV, phase 3)

- `facebook/pe-av-large` (2.2B, pinned in `cluster/manifests/pe-av-large.txt`) loads through HF transformers ≥ 5.23. **timm must be < 1.0.31**: 1.0.31 added a `rope.bands` buffer that the PE-AV tied-weights regex catches, and loading crashes.
- **Always load through `PEAV` / `load_config`**, never plain `from_pretrained`. transformers 5.23 rebuilds the nested timm vision config with 2 outputs instead of 1024, so the real checkpoint fails with a size mismatch. `load_config` reads the true head size from the safetensors header. Tiny random test models can hide this bug.
- fp16 on a Mac matches fp32 with the real weights (cosine ≥ 0.99999 on pooled embeddings, identical rankings).
- v0 raw probabilities are tiny for class-name prompts (bias ≈ −10, so ~1e-4 to 5e-3), which makes `A·(1−V) ≈ A`. Use ranks or calibrate before applying the decision rule. On the first 6 val clips, off-screen sounds had much worse V ranks than A ranks, and speech ranked poorly in A (20–32).
- Inputs: 48 kHz mono audio (→ 25 tokens/s, so 250 per 10 s) and 30 fps video squashed to 336×336, normalized with mean 0.5 / std 0.5. `src/v2a_offscreen/data/media.py` matches the HF processor to within one uint8 step.
- Cached per clip: audio/video encoder tokens (H = 1792), pooled embeddings in the 1024-d text space, and class-prompt text embeddings (`text_audio`, `text_video`, `text_av`). PE-AV uses a sigmoid loss, so `sigmoid(emb·text·scale + bias)` is v0's per-class probability.
- The decoder readout must be class-specific (`w_k = W q_k + u_k`). A shared linear head can't read class presence from pooled evidence; on synthetic data it stalled at the class-prior solution.

## Environment

- Laptop: `.venv/` (uv, Python 3.12), Apple M4 with 24 GB. Run scripts from the repo root with `.venv/bin/python`. It holds the **val split only** (765 clips in `data/raw/vggsounder/clips/`, from `scripts/download_split.py`; never test) and, once downloaded, `data/models/pe-av-large` (`scripts/download_model.py`).
- Sanity checks happen **by eye in local notebooks** (`notebooks/`) on random val clips, not in repeated cluster smoke jobs (user preference). PE-AV on the Mac runs in float16 with `vision_chunk=16`.
- Cluster: NYU Torch, conda env `/scratch/$USER/envs/v2a_offscreen`, repo at `/scratch/$USER/projects/v2a_knows_what_it_sees`. The user's sister project `~/Desktop/nextlat_music` uses the same cluster conventions.
- Git identity for this repo: `YoonjinXD <45695271+YoonjinXD@users.noreply.github.com>` (repo-local config).
