# Shared helpers. Sourced, not executed.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

activate_env() {
    set +u   # conda's activate scripts read unset variables
    if [[ -n "$CONDA_MODULE" ]]; then module load "$CONDA_MODULE"; fi
    eval "$(conda shell.bash hook)"
    conda activate "$CONDA_ENV_PREFIX"
    set -u
}

# GPU job arguments, as an array: sbatch "${GPU_ARGS[@]}" ...
gpu_args() {
    GPU_ARGS=(--account="$SLURM_ACCOUNT" --gres="$SLURM_GRES" --constraint="$SLURM_CONSTRAINT")
    [[ -n "$SLURM_COMMENT" ]] && GPU_ARGS+=(--comment="$SLURM_COMMENT")
    return 0
}

# Log GPU utilization every 60 s to $1 in the background (Torch auto-cancels low-utilization jobs).
start_gpu_monitor() {
    nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader -l 60 > "$1" &
}

require_account() {
    if [[ "$SLURM_ACCOUNT" == "CHANGE_ME" ]]; then
        echo "ERROR: set SLURM_ACCOUNT first, e.g.:" >&2
        echo "  echo 'export SLURM_ACCOUNT=torch_pr_123_general' > cluster/env.local.sh" >&2
        echo "Your accounts: sacctmgr -nP show assoc user=\$USER format=account" >&2
        exit 1
    fi
}
