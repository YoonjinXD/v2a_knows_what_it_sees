#!/bin/bash
# Step 5: v0 zero-shot on val (no training). Run on the login node; submits one small CPU job:
#   bash cluster/05_v0.sh
source "$(dirname "$0")/common.sh"
require_account
cd "$REPO_ROOT"
mkdir -p outputs/slurm
JOB=$(sbatch --parsable --account="$SLURM_ACCOUNT" --time=00:30:00 --cpus-per-task=4 --mem=32G \
    --job-name=v2a_v0 --output=outputs/slurm/%x_%j.out cluster/slurm/v0.sbatch)
echo "Submitted v0 job $JOB. When it is gone:"
echo "  git add results/ && git commit -m 'v0 results' && git push"
