# Evaluation

Every method outputs an off-screen score per (clip, class) pair; a pair is off-screen when VGGSounder labels the class
A (heard, not seen). Metrics (definitions in `method_b/v2a_offscreen/eval/metrics.py`):

- **Pooled AP**: AP over all (clip, class) pairs at once.
- **Macro AP**: AP per class, mean over the classes with a positive (= mAP off).
- **Precision / Recall / F1**: at one threshold t_O for all 309 classes, tuned on val for best F1.

Method B is scored on val (model selection uses val only; the test split is locked). Method A, which has no training
or tuning, was scored on test: [method_a/outputs/test/eval/RESULTS.md](../method_a/outputs/test/eval/RESULTS.md).

| Script | What it does | Where |
|---|---|---|
| `evaluate.py [run ...]` | Re-score runs from their saved val logits (one global threshold on O) and rewrite their eval files; then write `evaluation/results/summary.md` (mAP, F1, accuracy) and `summary_ap.md` / `.csv` (Pooled AP, Macro AP, Precision, Recall, F1: the talk's table) | laptop |
| `results_table.py` | The talk's Method B table from each run's val logits → `docs/figures/results_table.{pdf,png,svg}` | laptop |

`results/` holds one folder per Method B run (`run.json`, `metrics.jsonl`, `eval.json`, `per_class.csv`,
`val_logits.npz`, `summary.md`), v0's zero-shot scores (`v0/`), the v3 checks (`v3_check/`), and two tables of every
run: [summary.md](results/summary.md) (mAP, F1, accuracy) and [summary_ap.md](results/summary_ap.md) (the talk's
Pooled AP, Macro AP, P, R, F1).
