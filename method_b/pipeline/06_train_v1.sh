#!/bin/bash
# Step 6: train v1, the A and V class-query decoders (configs/model/v1_av.yaml), on one GPU (~10-40 min).
#   bash method_b/pipeline/06_train_v1.sh v1_base_r2                                    # the config as is
#   bash method_b/pipeline/06_train_v1.sh v1_r5_off_mixup offscreen_head=true augment.mixup=0.4   # the best v1
#   bash method_b/pipeline/06_train_v1.sh v1_r4_ast audio_extra=ast                     # needs step 8 first
# Results: evaluation/results/<name>/; checkpoint: outputs/stage1/<name>/best.pt.
source "$(dirname "$0")/common.sh"
NAME="${1:?usage: bash method_b/pipeline/06_train_v1.sh <name> [key=value ...]}"
shift
train train_v1.py "$NAME" "$@"
