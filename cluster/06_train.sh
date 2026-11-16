#!/bin/bash
# Step 6: train the Stage 1 baseline (v1: A + V decoders, no sync). Run on the login node:
#   bash cluster/06_train.sh v1_base                              # configs/model/v1_av.yaml as is
#   bash cluster/06_train.sh v1_lr1e-4 train.lr=1e-4              # any dotted overrides
#   bash cluster/06_train.sh v1_linear model.kind=linear
# One GPU job per call (~10-40 min). Results: results/stage1/<name>/; checkpoints: outputs/stage1/<name>/.
source "$(dirname "$0")/common.sh"
require_account
NAME="${1:?usage: bash cluster/06_train.sh <name> [key=value ...]}"
shift
cd "$REPO_ROOT"
[[ -e "results/stage1/$NAME" ]] && { echo "ERROR: results/stage1/$NAME exists; pick another name" >&2; exit 1; }
mkdir -p outputs/slurm
gpu_args
JOB=$(sbatch --parsable "${GPU_ARGS[@]}" --time=04:00:00 --cpus-per-task=4 --mem=64G \
    --job-name="v2a_train_$NAME" --output="outputs/slurm/%x_%j.out" \
    --export=ALL,NAME="$NAME",OVERRIDES="$*" cluster/slurm/train.sbatch)
echo "Submitted $JOB (log: outputs/slurm/v2a_train_${NAME}_$JOB.out). When it is gone:"
echo "  git add results/ && git commit -m 'train $NAME' && git push"
