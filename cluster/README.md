# Running on the NYU Torch cluster

Claude cannot reach the server. You run each step as a single command, which leaves a small summary in `results/`, and then you push that summary back. Media, embeddings, checkpoints and Slurm logs stay under `data/` and `outputs/` (git-ignored).

## Loop

```bash
cd /scratch/$USER/projects/v2a_knows_what_it_sees
git pull                                     # get the latest scripts
bash cluster/<step>.sh ...                   # runs or submits the step
squeue --me                                  # wait until the jobs are gone
git add results/ && git commit -m "<step> results" && git push
```

Then tell Claude the step finished; it pulls `results/` and decides the next step.

## One-time

```bash
ssh <NetID>@login.torch.hpc.nyu.edu                       # NYU network or VPN
mkdir -p /scratch/$USER/projects && cd /scratch/$USER/projects
git clone https://github.com/YoonjinXD/v2a_knows_what_it_sees.git && cd v2a_knows_what_it_sees
cp ../nextlat_music/cluster/env.local.sh cluster/         # same Slurm account as nextlat_music
bash cluster/00_setup.sh
```

`env.local.sh` is git-ignored. If you don't have one, run `echo 'export SLURM_ACCOUNT=torch_pr_<ID>_general' > cluster/env.local.sh`; `sacctmgr -nP show assoc user=$USER format=account` lists your accounts. All other defaults (conda module, GPU types, env path `/scratch/$USER/envs/v2a_offscreen`) are in [env.sh](env.sh).

## Steps

| # | Command | Where it runs | Time | Writes |
|---|---|---|---|---|
| 0 | `bash cluster/00_setup.sh` | login node | ~10 min | `results/setup/` |
| 1 | `bash cluster/01_download.sh` | **data transfer node**: `ssh <NetID>@dtn.torch.hpc.nyu.edu` | ~10–30 min (31 GB, estimate) | `data/raw/vggsounder/{parquet,labels}/`, `results/download/summary.md` |
| 2 | `bash cluster/02_prepare_data.sh` | login node submits 1 CPU job (8 cores, no GPU) | ~20–60 min (estimate) | `data/raw/vggsounder/clips/`, `results/data/media_all.md`, `media_all_problems.csv`, `prepare_data_status.md` |
| 3 | `bash cluster/03_download_model.sh` | **data transfer node** | ~5–15 min (8.9 GB, estimate) | `data/models/pe-av-large/`, `results/download/model.md` |
| 4a | `bash cluster/04_extract.sh smoke` | 1 GPU job | ~20 min (estimate) | `results/smoke/`, `results/stage1/v0/smoke/`, `results/stage1/smoke_v1/` |
| 4b | `bash cluster/04_extract.sh full` | 8 GPU array tasks + 1 check job | ~1–3 h per task (estimate; 4a measures it) | `data/embeddings/pe-av-large/` (~30 GB), `results/embeddings/pe-av-large.md` |
| 5 | `bash cluster/05_v0.sh` | 1 CPU job | ~5 min | `results/stage1/v0/pe-av-large/` |
| 6 | `bash cluster/06_train.sh <name> [key=value ...]` | 1 GPU job per call | ~10–40 min (estimate) | `results/stage1/<name>/`, checkpoints in `outputs/stage1/<name>/` |

**Before step 3 (phase 3), re-run `bash cluster/00_setup.sh`** once: it installs the new dependencies (transformers ≥ 5.23, timm < 1.0.31, scikit-learn, tensorboard) into the existing env. timm 1.0.31 breaks PE-AV loading, so the pin matters.

Notes:

- **Step 1 is on the DTN** because NYU asks that large transfers not run on login nodes. It needs only `curl`, `sha256sum` and `python3`, and it is resumable: if the connection drops, run it again. Running it inside `tmux` keeps it alive if your ssh session ends. It downloads the 31 parquet shards of [11hu83/vggsound](https://huggingface.co/datasets/11hu83/vggsound) at a pinned revision, checking each against [manifests/vggsound_hf_parquet.txt](manifests/vggsound_hf_parquet.txt), and the VGGSounder v1.0 labels.
- **Step 2** unpacks the shards to `clips/<clip id>/{video.mp4,audio.wav}` (another 31 GB). It probes every clip (length, fps, resolution, sample rate, silence) and re-runs `scripts/check_labels.py` on the server's copy. After pushing, `git diff` on `results/data/labels_summary.md` should be empty, which means the server and the laptop see the same labels. Once step 2 passes, you can delete `data/raw/vggsounder/parquet/` to free 31 GB.

Phase 3 notes:

- **Sanity checks happen on the laptop**, in `notebooks/01_explore_v0.ipynb` on random val clips (the laptop holds the val split). 4a is optional: run it once only if you want the GPU extraction speed before launching 4b. It checks real weights end to end on 160 clips and reports clips/s, v0 top-1 against the PE-AV paper (~47% on VGGSound) and 3 epochs of v1.
- **4b is resumable.** Each shard records finished clips. If a task times out or is preempted, run the same command again and it continues where it stopped. The check job writes counts, NaN checks and speed to `results/embeddings/pe-av-large.md`.
- **Step 6** runs only the A + V baseline (no sync) and picks the best epoch on val. The test split is never used. Name each run and pass overrides for exploration, e.g. `model.kind=linear`, `train.lr=1e-4`, `pool.video=6`, `queries=cls`.

## If something fails

Push anyway. `results/data/prepare_data_status.md` has each step's exit code and the log tail. If a script failed before writing anything, paste its terminal output instead.
