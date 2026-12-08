#!/bin/bash
# Step 10: train v3, the off-screen decoder over the frozen v1 answers of step 9 (configs/model/v3.yaml; ~5-15 min).
#   bash method_b/pipeline/10_train_v3.sh v3                                   # cross-fit answers: the best model
#   bash method_b/pipeline/10_train_v3.sh v3_insample answers.source=insample  # in-sample answers (step 9 insample)
source "$(dirname "$0")/common.sh"
NAME="${1:?usage: bash method_b/pipeline/10_train_v3.sh <name> [key=value ...]}"
shift
train train_v3.py "$NAME" "$@"
