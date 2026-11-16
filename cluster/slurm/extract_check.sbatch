#!/bin/bash
# Runs after all extraction shards end. Submitted by cluster/04_extract.sh full.
source "$SLURM_SUBMIT_DIR/cluster/common.sh"
activate_env
cd "$REPO_ROOT"
python scripts/check_embeddings.py --embeddings data/embeddings/pe-av-large --logs data/embeddings/slurm \
    --out results/embeddings/pe-av-large.md
