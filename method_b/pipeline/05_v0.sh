#!/bin/bash
# Step 5: v0, PE-AV zero-shot on val (no training): -> evaluation/results/v0/pe-av-large/. A minute on CPU.
#   bash method_b/pipeline/05_v0.sh
source "$(dirname "$0")/common.sh"
"$PYTHON" method_b/scripts/run_v0.py --embeddings data/embeddings/pe-av-large --split val
