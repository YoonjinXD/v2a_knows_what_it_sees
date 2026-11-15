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

Notes:

- **Step 1 is on the DTN** because NYU asks that large transfers not run on login nodes. It needs only `curl`, `sha256sum` and `python3`, and it is resumable: if the connection drops, run it again. Running it inside `tmux` keeps it alive if your ssh session ends. It downloads the 31 parquet shards of [11hu83/vggsound](https://huggingface.co/datasets/11hu83/vggsound) at a pinned revision, checking each against [manifests/vggsound_hf_parquet.txt](manifests/vggsound_hf_parquet.txt), and the VGGSounder v1.0 labels.
- **Step 2** unpacks the shards to `clips/<clip id>/{video.mp4,audio.wav}` (another 31 GB). It probes every clip (length, fps, resolution, sample rate, silence) and re-runs `scripts/check_labels.py` on the server's copy. After pushing, `git diff` on `results/data/labels_summary.md` should be empty, which means the server and the laptop see the same labels. Once step 2 passes, you can delete `data/raw/vggsounder/parquet/` to free 31 GB.

## If something fails

Push anyway. `results/data/prepare_data_status.md` has each step's exit code and the log tail. If a script failed before writing anything, paste its terminal output instead.
