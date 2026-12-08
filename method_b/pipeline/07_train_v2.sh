#!/bin/bash
# Step 7: train v2, the Sync decoder on PE-AV's frozen fusion, on top of a trained v1 run (base_run) (~20-40 min).
#   bash method_b/pipeline/07_train_v2.sh v2_fusion                       # configs/model/v2_sync.yaml as is
#   bash method_b/pipeline/07_train_v2.sh v2_learned input=learned        # the learned-fusion control
#   bash method_b/pipeline/07_train_v2.sh v2_x base_run=v1_base_r2        # on another v1 run
source "$(dirname "$0")/common.sh"
NAME="${1:?usage: bash method_b/pipeline/07_train_v2.sh <name> [key=value ...]}"
shift
train train_v2.py "$NAME" "$@"
