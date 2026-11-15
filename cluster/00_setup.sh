#!/bin/bash
# One-time setup. Run on the login node:  bash cluster/00_setup.sh
# Creates the conda env on /scratch, installs torch (CUDA wheels) and this package, records the environment.
source "$(dirname "$0")/common.sh"
cd "$REPO_ROOT"

echo "== disk space (home, scratch)"
df -h "$HOME" "/scratch/$USER" 2>/dev/null || true

echo "== conda env at $CONDA_ENV_PREFIX"
if [[ ! -d "$CONDA_ENV_PREFIX" ]]; then
    set +u
    if [[ -n "$CONDA_MODULE" ]]; then module load "$CONDA_MODULE"; fi
    eval "$(conda shell.bash hook)"
    # conda-forge only: Anaconda's default channels require an interactive ToS acceptance.
    export CONDA_PKGS_DIRS="/scratch/$USER/conda_pkgs"
    conda create -y -p "$CONDA_ENV_PREFIX" --override-channels -c conda-forge python=3.12
    set -u
fi
activate_env
# pip cache and temp files on /scratch: the login node's /tmp and the home quota are too small for CUDA wheels.
export PIP_CACHE_DIR="/scratch/$USER/pip_cache"
export TMPDIR="/scratch/$USER/tmp"
mkdir -p "$PIP_CACHE_DIR" "$TMPDIR"
pip install --upgrade pip
pip install torch torchaudio --index-url "$TORCH_INDEX_URL"
pip install -e ".[dev]"

echo "== record environment"
mkdir -p results/setup
{
    echo "date: $(date -Is)"
    echo "host: $(hostname)"
    echo "repo: $(git rev-parse --short HEAD)"
    python -c "import sys, torch, av, pyarrow; print('python:', sys.version.split()[0]); print('torch:', torch.__version__, 'cuda build:', torch.version.cuda); print('av:', av.__version__, 'pyarrow:', pyarrow.__version__)"
} | tee results/setup/environment.txt
pip freeze > results/setup/pip_freeze.txt

echo
echo "Setup done. Next, on the data transfer node: bash cluster/01_download.sh (see cluster/README.md)"
