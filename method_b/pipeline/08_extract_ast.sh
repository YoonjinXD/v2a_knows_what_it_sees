#!/bin/bash
# Step 8 (optional): the AST AudioSet tagger over every clip's audio, for v1 runs with audio_extra=ast (~15-45 min).
#   bash method_b/pipeline/03_download_models.sh ast-audioset && bash method_b/pipeline/08_extract_ast.sh
source "$(dirname "$0")/common.sh"
[[ -f data/models/ast-audioset/model.safetensors ]] || { echo "ERROR: run 03_download_models.sh ast-audioset" >&2; exit 1; }
"$PYTHON" method_b/scripts/features/extract_ast.py --workers "$WORKERS"
