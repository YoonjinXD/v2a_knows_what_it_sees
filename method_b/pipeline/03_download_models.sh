#!/bin/bash
# Step 3: the frozen encoders, pinned and checksummed: PE-AV large (8.9 GB), and the AST AudioSet tagger (346 MB,
# only for the v1 runs with audio_extra=ast, step 8).
#   bash method_b/pipeline/03_download_models.sh            # PE-AV
#   bash method_b/pipeline/03_download_models.sh ast-audioset
source "$(dirname "$0")/common.sh"
"$PYTHON" data/scripts/download_pinned.py "${1:-pe-av-large}"
echo "Next: bash method_b/pipeline/04_extract_pe_av.sh smoke"
