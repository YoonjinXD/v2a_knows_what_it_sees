#!/bin/bash
# Step 2: unpack the shards into data/raw/vggsounder/clips/<clip id>/{video.mp4,audio.wav}, probe every clip,
# and re-run the label check on the server's copy. Run on the login node; it submits one CPU job (no GPU):
#   bash cluster/02_prepare_data.sh
source "$(dirname "$0")/common.sh"
require_account
cd "$REPO_ROOT"
ls data/raw/vggsounder/parquet/*.parquet >/dev/null 2>&1 || { echo "ERROR: no shards; run cluster/01_download.sh on the DTN first" >&2; exit 1; }
LOGS=data/raw/vggsounder/slurm
mkdir -p "$LOGS"
JOB=$(sbatch --parsable --account="$SLURM_ACCOUNT" --time=03:00:00 --cpus-per-task=8 --mem=32G \
    --job-name=v2a_prepare_data --output="$LOGS/%x_%j.out" cluster/slurm/prepare_data.sbatch)
echo "Submitted CPU job $JOB. Watch with: squeue --me   (log: $LOGS/v2a_prepare_data_$JOB.out)"
echo "When it is gone:"
echo "  git add results/ && git commit -m 'data check results' && git push"
