#!/bin/bash
# One shard per array task. Submitted by cluster/04_extract.sh full (passes NSHARDS).
source "$SLURM_SUBMIT_DIR/cluster/common.sh"
activate_env
cd "$REPO_ROOT"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
start_gpu_monitor "data/embeddings/slurm/gpu_util_${SLURM_ARRAY_TASK_ID}.csv"
python scripts/extract_embeddings.py --model data/models/pe-av-large --out data/embeddings/pe-av-large \
    --shard "$SLURM_ARRAY_TASK_ID" --num_shards "$NSHARDS" --batch_size 2 --workers "$SLURM_CPUS_PER_TASK"
