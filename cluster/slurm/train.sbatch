#!/bin/bash
# Submitted by cluster/06_train.sh (passes NAME, OVERRIDES).
source "$SLURM_SUBMIT_DIR/cluster/common.sh"
activate_env
cd "$REPO_ROOT"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
mkdir -p "outputs/stage1/$NAME"
start_gpu_monitor "outputs/stage1/$NAME/gpu_util.csv"
# shellcheck disable=SC2086  # OVERRIDES is a space-separated list of key=value
python scripts/train.py --name "$NAME" $OVERRIDES
