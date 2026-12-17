#!/bin/bash
# Step 12: the final, one-time evaluation on the locked test split (method_b/scripts/final_test.py; a few minutes).
#   bash method_b/pipeline/12_final_test.sh check   # first: val through the same code, must match the saved val scores
#   bash method_b/pipeline/12_final_test.sh final   # then once: test -> evaluation/results/final_test/
# Baseline (v0) and the off-screen classifier (v3, v3_s1 over the 4 cross-fit v1 runs' answers), with every
# threshold taken from val. Needs step 4's embeddings and the checkpoints of steps 9-10.
source "$(dirname "$0")/common.sh"
case "${1:-}" in
    check) "$PYTHON" method_b/scripts/final_test.py --split val ;;
    final)
        "$PYTHON" method_b/scripts/final_test.py --split val
        "$PYTHON" method_b/scripts/final_test.py --split test --final
        echo "Done. Commit evaluation/results/final_test/ (summary.md, results.json, logits.npz) and push."
        ;;
    *) echo "usage: bash method_b/pipeline/12_final_test.sh check|final" >&2; exit 1 ;;
esac
