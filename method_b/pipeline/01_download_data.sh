#!/bin/bash
# Step 1: VGGSounder labels and the VGGSound media (31 parquet shards, 31 GB), pinned and checksummed.
#   bash method_b/pipeline/01_download_data.sh
# Resumable: run it again after an interruption. Only val is needed to look around (no training)? Then skip this step
# and run: python data/scripts/download_split.py --split val   (765 clips, 1.4 GB)
source "$(dirname "$0")/common.sh"
"$PYTHON" data/scripts/download_labels.py
"$PYTHON" data/scripts/download_pinned.py media
echo "Next: bash method_b/pipeline/02_prepare_data.sh"
