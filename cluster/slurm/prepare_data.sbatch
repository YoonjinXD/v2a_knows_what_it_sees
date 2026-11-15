#!/bin/bash
# Submitted by cluster/02_prepare_data.sh. CPU only.
source "$SLURM_SUBMIT_DIR/cluster/common.sh"
activate_env
cd "$REPO_ROOT"
set +e   # run every step and report each one's status
W="${SLURM_CPUS_PER_TASK:-8}"
declare -A STATUS
echo "== extract";  python scripts/extract_parquet.py --workers "$W";                                             STATUS[extract]=$?
echo "== media";    python scripts/verify_media.py --clips_dir data/raw/vggsounder/clips --name all --workers "$W"; STATUS[media]=$?
echo "== labels";   python scripts/check_labels.py;                                                               STATUS[labels]=$?
{
    echo "# prepare_data status"
    echo
    echo "- date: $(date -Is); host: $(hostname); job: $SLURM_JOB_ID; repo: $(git rev-parse --short HEAD)"
    for k in extract media labels; do echo "- $k: exit ${STATUS[$k]}"; done
    echo "- clips on disk: $(find data/raw/vggsounder/clips -name video.mp4 | wc -l); size: $(du -sh data/raw/vggsounder/clips | cut -f1)"
    echo
    echo "Log tail:"
    echo
    echo '```'
    tail -n 40 "data/raw/vggsounder/slurm/v2a_prepare_data_${SLURM_JOB_ID}.out"
    echo '```'
} > results/data/prepare_data_status.md
