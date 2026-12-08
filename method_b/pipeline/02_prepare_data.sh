#!/bin/bash
# Step 2: unpack the shards into data/raw/vggsounder/clips/<clip id>/{video.mp4,audio.wav}, probe every clip and
# check the labels. CPU only (~20-60 min).
#   bash method_b/pipeline/02_prepare_data.sh
# The media check is where data/splits/exclude.csv comes from (data/scripts/make_exclusions.py); the splits in
# data/splits/ are fixed and are never regenerated.
source "$(dirname "$0")/common.sh"
ls data/raw/vggsounder/parquet/*.parquet >/dev/null 2>&1 || { echo "ERROR: run 01_download_data.sh first" >&2; exit 1; }
"$PYTHON" data/scripts/extract_parquet.py --workers "$WORKERS"
"$PYTHON" data/scripts/verify_media.py --clips_dir data/raw/vggsounder/clips --name all --workers "$WORKERS"
"$PYTHON" data/scripts/check_labels.py
echo "Next: bash method_b/pipeline/03_download_models.sh"
