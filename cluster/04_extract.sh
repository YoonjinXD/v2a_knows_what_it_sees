#!/bin/bash
# Step 4: run frozen PE-AV over the clips and cache its outputs (phase 3). Run on the login node:
#   bash cluster/04_extract.sh smoke        # 1 GPU job, ~20 min: 96 train + 64 val clips, then v0 and a 3-epoch v1
#   bash cluster/04_extract.sh full [N]     # N GPU array tasks (default 8) over all 15,069 clips + a check job
source "$(dirname "$0")/common.sh"
require_account
MODE="${1:-smoke}"
NSHARDS="${2:-8}"
cd "$REPO_ROOT"
[[ -f data/models/pe-av-large/model.safetensors ]] || { echo "ERROR: run cluster/03_download_model.sh on the DTN first" >&2; exit 1; }
[[ -d data/raw/vggsounder/clips ]] || { echo "ERROR: run cluster/02_prepare_data.sh first" >&2; exit 1; }
LOGS=data/embeddings/slurm
mkdir -p "$LOGS"
gpu_args
case "$MODE" in
    smoke)
        JOB=$(sbatch --parsable "${GPU_ARGS[@]}" --time=01:00:00 --cpus-per-task=8 --mem=64G \
            --job-name=v2a_extract_smoke --output="$LOGS/%x_%j.out" cluster/slurm/extract_smoke.sbatch)
        echo "Submitted smoke job $JOB (log: $LOGS/v2a_extract_smoke_$JOB.out). When it is gone:"
        echo "  git add results/ && git commit -m 'extract smoke results' && git push"
        ;;
    full)
        JOB=$(sbatch --parsable "${GPU_ARGS[@]}" --time=06:00:00 --cpus-per-task=8 --mem=64G \
            --array=0-$((NSHARDS - 1)) --job-name=v2a_extract --output="$LOGS/%x_%a_%A.out" \
            --export=ALL,NSHARDS="$NSHARDS" cluster/slurm/extract_full.sbatch)
        CHECK=$(sbatch --parsable --account="$SLURM_ACCOUNT" --time=00:30:00 --cpus-per-task=2 --mem=16G \
            --dependency=afterany:"$JOB" --job-name=v2a_extract_check --output="$LOGS/%x_%j.out" \
            cluster/slurm/extract_check.sbatch)
        echo "Submitted extraction array $JOB ($NSHARDS shards) and check job $CHECK. Watch with: squeue --me"
        echo "Shards resume where they stopped: if one fails or times out, re-run this command."
        echo "When the check job is gone:"
        echo "  git add results/ && git commit -m 'embedding results' && git push"
        ;;
    *) echo "usage: bash cluster/04_extract.sh smoke|full [num_shards]" >&2; exit 1 ;;
esac
