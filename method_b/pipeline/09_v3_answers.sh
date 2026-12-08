#!/bin/bash
# Step 9: the A / V answers v3 trains on (docs/v3_design.md). Every training clip is answered by a v1 model that
# never trained on it: the best v1 setting (v1_r5_off_mixup) is trained 4 times, each on 3 of 4 train folds (whole
# YouTube videos per fold), and answers the fold it left out -> outputs/stage1/v1_r5_fold<i>/heldout_logits.npz.
#   bash method_b/pipeline/09_v3_answers.sh                      # the 4 fold runs (~15-25 min each)
#   bash method_b/pipeline/09_v3_answers.sh insample [run]       # the control: a trained v1 run (default
#                                                               # v1_r5_off_mixup) answers its own training clips
source "$(dirname "$0")/common.sh"
WHAT="${1:-folds}"
case "$WHAT" in
    folds)
        for i in 0 1 2 3; do
            train train_v1.py "v1_r5_fold$i" offscreen_head=true augment.mixup=0.4 crossfit.folds=4 crossfit.index="$i"
        done
        ;;
    insample)
        RUN="${2:-v1_r5_off_mixup}"
        if [[ -f "outputs/stage1/$RUN/train_logits.npz" ]]; then echo "skip: outputs/stage1/$RUN/train_logits.npz exists"
        else "$PYTHON" method_b/scripts/answer_split.py --run "$RUN" --split train; fi
        ;;
    *) echo "usage: bash method_b/pipeline/09_v3_answers.sh [folds|insample [run]]" >&2; exit 1 ;;
esac
echo "Next: bash method_b/pipeline/10_train_v3.sh v3"
