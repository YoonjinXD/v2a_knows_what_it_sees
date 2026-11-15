# Cluster settings for NYU Torch. Sourced by every script in cluster/.
# Put your own values in cluster/env.local.sh (git-ignored, so `git pull` never conflicts), e.g.
#   cp /scratch/$USER/projects/nextlat_music/cluster/env.local.sh cluster/   # same account works
_here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[[ -f "$_here/env.local.sh" ]] && source "$_here/env.local.sh"

# Required on Torch: torch_pr_<ProjectID>_<resource>. Find yours with
#   sacctmgr -nP show assoc user=$USER format=account
export SLURM_ACCOUNT="${SLURM_ACCOUNT:-CHANGE_ME}"
# Torch rule: never pass --partition; the scheduler picks from what the account can use.
export SLURM_GRES="${SLURM_GRES:-gpu:1}"
# Torch cancels jobs whose GPU utilization stays low (L40S/A100/RTX Pro 6000: below 50% after a 2-h grace).
export SLURM_CONSTRAINT="${SLURM_CONSTRAINT:-l40s|a100|rtx6000}"
export SLURM_COMMENT="${SLURM_COMMENT:-}"

# Conda env lives on /scratch (home quota is small).
export CONDA_ENV_PREFIX="${CONDA_ENV_PREFIX:-/scratch/$USER/envs/v2a_offscreen}"
export CONDA_MODULE="${CONDA_MODULE:-anaconda3/2026.07}"  # Torch: conda comes from `module load`
export TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu128}"

export REPO_ROOT="$(cd "$_here/.." && pwd)"
