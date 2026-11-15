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
2. **Splits group by YouTube id** (first 11 chars of the clip id), never by clip id.
3. **Claude has no server access.** Cluster work is a `cluster/<step>.sh` the user runs, which leaves small summaries in `results/` for the user to push. Big files (media, embeddings, checkpoints, logs) never go into git. See [cluster/README.md](cluster/README.md).
4. **Large downloads run on the data transfer node** (`dtn.torch.hpc.nyu.edu`), not the login node. Compute jobs go through Slurm and never pass `--partition`.
5. **Data sources are pinned** (VGGSounder commit, HF revision, sha256 manifests). If one changes, update the pin and the checksum together.
6. The sync decoder (S) stays out of everything until phase 4. The baseline must be a clean A + V comparison point.

## Data facts (from results/data/)

- Labels: `vggsounder+background-music.csv` (v1.0, all 15,069 labeled clips). `modality` A / V / AV gives the answer key: A ⇒ A=1, V=0; AV ⇒ A=1, V=1; unlisted classes are 0.
- Meta flags per clip: background_music 20%, voice_over 20%, static_image 11%. These are useful evaluation slices; voice-over and background music are typical off-screen sounds.
- Media: 10 s clips, 16 kHz mono wav, h264 video at **mixed fps (25 / 29.97 / 30) and resolution**. Resample frames to a fixed rate before encoding; don't assume 300 frames.

## Environment

- Laptop: `.venv/` (uv, Python 3.12), Apple Silicon. Run scripts from the repo root with `.venv/bin/python`.
- Cluster: NYU Torch, conda env `/scratch/$USER/envs/v2a_offscreen`, repo at `/scratch/$USER/projects/v2a_knows_what_it_sees`. The user's sister project `~/Desktop/nextlat_music` uses the same cluster conventions.
- Git identity for this repo: `YoonjinXD <45695271+YoonjinXD@users.noreply.github.com>` (repo-local config).
