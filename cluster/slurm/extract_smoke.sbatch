#!/bin/bash
# Submitted by cluster/04_extract.sh smoke: real weights end to end on a few clips.
source "$SLURM_SUBMIT_DIR/cluster/common.sh"
activate_env
cd "$REPO_ROOT"
set +e
OUT=data/embeddings/smoke-pe-av-large
RES=results/smoke
mkdir -p "$RES"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
start_gpu_monitor "$RES/gpu_util.csv"
{ head -n 96 data/splits/train.txt; head -n 64 data/splits/val.txt; } > "$OUT.ids.txt"
rm -rf "$OUT"
T0=$(date +%s)
python scripts/extract_embeddings.py --model data/models/pe-av-large --ids "$OUT.ids.txt" --out "$OUT" \
    --batch_size 2 --workers "$SLURM_CPUS_PER_TASK"; S_EXTRACT=$?
T1=$(date +%s)
python scripts/check_embeddings.py --embeddings "$OUT" --out "$RES/embeddings.md"; S_CHECK=$?
python scripts/run_v0.py --embeddings "$OUT" --split val --name smoke; S_V0=$?
python scripts/train.py --name smoke_v1 embeddings="$OUT" train.epochs=3; S_TRAIN=$?
{
    echo "# Smoke test (real PE-AV large weights)"
    echo
    echo "- date: $(date -Is); host: $(hostname); job: $SLURM_JOB_ID; repo: $(git rev-parse --short HEAD)"
    echo "- GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1)"
    echo "- exit codes: extract $S_EXTRACT, check $S_CHECK, v0 $S_V0, train $S_TRAIN"
    echo "- extraction of 160 clips took $((T1 - T0)) s including model load"
    echo
    echo "See embeddings.md, ../stage1/v0/smoke/summary.md (top-1 sanity check) and ../stage1/smoke_v1/summary.md."
    echo
    echo '```'
    grep -E "loaded|clips/s|shard done|WARNING|Error|error" "data/embeddings/slurm/v2a_extract_smoke_${SLURM_JOB_ID}.out" | tail -n 30
    echo '```'
} > "$RES/summary.md"
