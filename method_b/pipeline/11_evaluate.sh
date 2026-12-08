#!/bin/bash
# Step 11: re-score every run from its saved val logits -> evaluation/results/summary.md, summary_ap.md (seconds).
#   bash method_b/pipeline/11_evaluate.sh
source "$(dirname "$0")/common.sh"
"$PYTHON" evaluation/evaluate.py
"$PYTHON" evaluation/results_table.py
