#!/bin/bash
# Submitted by cluster/05_v0.sh.
source "$SLURM_SUBMIT_DIR/cluster/common.sh"
activate_env
cd "$REPO_ROOT"
python scripts/run_v0.py --embeddings data/embeddings/pe-av-large --split val
