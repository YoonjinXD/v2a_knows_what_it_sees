# v1 calibration: v1 decoder `v1_e10`, epoch 7 (fit 1,250 → val 765 clips)

v1 decoder logits (best epoch 7 by val `offscreen_ap`), turned into scores four ways (`src/v2a_offscreen/calibration.py`). Fitted on 1,250 held-out train clips (10% of the train videos, never trained on); thresholds (and per_class's shrinkage) tuned on val, so the F1 values are optimistic. mAP: per-class AP across clips. LRAP: within-clip ranking of the true classes. NLL / ECE: calibration of the probabilities (lower is better; not defined for rank).

| | map_a | map_v | lrap_a | lrap_v | offscreen_ap | offscreen_ap_given_audible | tuned_f1 | tuned_precision | tuned_recall | nll_a | nll_v | ece_a | ece_v |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v1 σ(z) (`raw`) | 0.602 | 0.673 | 0.721 | 0.753 | 0.368 | 0.784 | 0.403 | 0.421 | 0.386 | 0.018 | 0.011 | 0.002 | 0.001 |
| rank within clip (`rank`) | 0.519 | 0.541 | 0.721 | 0.753 | 0.002 | 0.718 | 0.332 | 0.272 | 0.427 |  |  |  |  |
| global Platt (`global`) | 0.602 | 0.673 | 0.721 | 0.753 | 0.368 | 0.784 | 0.403 | 0.421 | 0.386 | 0.017 | 0.011 | 0.001 | 0.000 |
| per-class Platt (`per_class`) | 0.602 | 0.673 | 0.722 | 0.759 | 0.377 | 0.782 | 0.398 | 0.400 | 0.397 | 0.017 | 0.011 | 0.001 | 0.000 |
| clip z-score + Platt (`clip_norm`) | 0.590 | 0.656 | 0.721 | 0.753 | 0.329 | 0.756 | 0.355 | 0.362 | 0.349 | 0.018 | 0.011 | 0.001 | 0.001 |

## Tuned decision rule and the uncertain band

Band: the tuned thresholds widened by ±width in log-odds (rank: in log V-rank); clips with any class in the band are skipped. Shown for widths 0.25 / 0.5 / 0.75.

| method | tuned rule (best off-screen F1 on val) | band width: clips kept, precision |
|---|---|---|
| `raw` | off-screen if A ≥ 0.4798 and V < 0.1709 | 0.25: 65% kept, P 0.52, 0.5: 47% kept, P 0.60, 0.75: 30% kept, P 0.66 |
| `rank` | audible = top 2 in A; off-screen if V rank > 1 | 0.25: 100% kept, P 0.27, 0.5: 68% kept, P 0.29, 0.75: 68% kept, P 0.29 |
| `global` | off-screen if A ≥ 0.4061 and V < 0.157 | 0.25: 58% kept, P 0.55, 0.5: 37% kept, P 0.63, 0.75: 22% kept, P 0.73 |
| `per_class` | off-screen if A ≥ 0.4132 and V < 0.2098 | 0.25: 59% kept, P 0.54, 0.5: 39% kept, P 0.63, 0.75: 24% kept, P 0.70 |
| `clip_norm` | off-screen if A ≥ 0.4321 and V < 0.3334 | 0.25: 59% kept, P 0.44, 0.5: 38% kept, P 0.47, 0.75: 23% kept, P 0.59 |

## Fitted parameters

- `global`: A = sigmoid(0.754·z -0.319), V = sigmoid(0.783·z -0.445)
- `clip_norm`: A = sigmoid(2.178·ẑ -8.165), V = sigmoid(2.381·ẑ -9.076)
- `per_class`: shrinkage strength A 300, V 300 (picked by val BCE)

Created 2026-11-30T14:37:47 from commit 02e552d. Per-class AP: `per_class_ap.csv`. Figures: `notebooks/03_v1_av_decoders.ipynb`.
