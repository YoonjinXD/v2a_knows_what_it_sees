#!/bin/bash
# Step 4: run frozen PE-AV over the clips and cache its tokens, pooled embeddings and class-prompt text embeddings.
#   bash method_b/pipeline/04_extract_pe_av.sh smoke         # 96 train + 64 val clips, then v0 and a 3-epoch v1
#   bash method_b/pipeline/04_extract_pe_av.sh full          # every clip -> data/embeddings/pe-av-large (~30 GB)
#   bash method_b/pipeline/04_extract_pe_av.sh full 4 1      # shard 1 of 4 (run the shards on several GPUs at once)
# Needs a GPU for the full run (~0.5 clips/s on one A100). Resumable: run it again and it continues.
source "$(dirname "$0")/common.sh"
MODE="${1:-smoke}"
[[ -f data/models/pe-av-large/model.safetensors ]] || { echo "ERROR: run 03_download_models.sh first" >&2; exit 1; }
[[ -d data/raw/vggsounder/clips ]] || { echo "ERROR: run 02_prepare_data.sh first" >&2; exit 1; }
case "$MODE" in
    smoke)
        OUT=data/embeddings/smoke-pe-av-large
        { head -n 96 data/splits/train.txt; head -n 64 data/splits/val.txt; } > "$OUT.ids.txt"
        "$PYTHON" method_b/scripts/features/extract_embeddings.py --ids "$OUT.ids.txt" --out "$OUT" --workers "$WORKERS"
        "$PYTHON" method_b/scripts/features/check_embeddings.py --embeddings "$OUT" --out "$OUT/report.md"
        "$PYTHON" method_b/scripts/run_v0.py --embeddings "$OUT" --split val --name smoke
        "$PYTHON" method_b/scripts/train_v1.py --name smoke_v1 --overwrite embeddings="$OUT" train.epochs=3
        echo "Smoke run done: $OUT/report.md, evaluation/results/v0/smoke/, evaluation/results/smoke_v1/"
        ;;
    full)
        NSHARDS="${2:-1}"
        SHARD="${3:-0}"
        mkdir -p data/embeddings/logs
        "$PYTHON" method_b/scripts/features/extract_embeddings.py --out data/embeddings/pe-av-large \
            --shard "$SHARD" --num_shards "$NSHARDS" --workers "$WORKERS" 2>&1 \
            | tee "data/embeddings/logs/extract_${SHARD}_of_${NSHARDS}.log"
        "$PYTHON" method_b/scripts/features/check_embeddings.py --embeddings data/embeddings/pe-av-large \
            --logs data/embeddings/logs --out data/reports/embeddings_pe-av-large.md
        echo "Next: bash method_b/pipeline/05_v0.sh"
        ;;
    *) echo "usage: bash method_b/pipeline/04_extract_pe_av.sh smoke|full [num_shards shard]" >&2; exit 1 ;;
esac
