# v1 calibration: v1 decoder `v1_reg`, epoch 7 (fit 1,258 → val 765 clips)

v1 decoder logits (best epoch 7 by val `offscreen_ap`), turned into scores four ways (`src/v2a_offscreen/calibration.py`). Fitted on 1,258 held-out train clips (10% of the train videos, never trained on); thresholds (and per_class's shrinkage) tuned on val, so the F1 values are optimistic. mAP: per-class AP across clips. LRAP: within-clip ranking of the true classes. NLL / ECE: calibration of the probabilities (lower is better; not defined for rank).

| | map_a | map_v | lrap_a | lrap_v | offscreen_ap | offscreen_ap_given_audible | tuned_f1 | tuned_precision | tuned_recall | nll_a | nll_v | ece_a | ece_v |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v1 σ(z) (`raw`) | 0.605 | 0.664 | 0.727 | 0.747 | 0.387 | 0.780 | 0.418 | 0.428 | 0.409 | 0.018 | 0.011 | 0.002 | 0.001 |
| rank within clip (`rank`) | 0.528 | 0.530 | 0.727 | 0.747 | 0.002 | 0.720 | 0.351 | 0.289 | 0.447 |  |  |  |  |
| global Platt (`global`) | 0.605 | 0.664 | 0.727 | 0.747 | 0.387 | 0.780 | 0.418 | 0.428 | 0.409 | 0.017 | 0.011 | 0.000 | 0.001 |
| per-class Platt (`per_class`) | 0.605 | 0.664 | 0.729 | 0.751 | 0.385 | 0.780 | 0.419 | 0.445 | 0.395 | 0.017 | 0.011 | 0.001 | 0.001 |
| clip z-score + Platt (`clip_norm`) | 0.583 | 0.648 | 0.727 | 0.747 | 0.348 | 0.756 | 0.382 | 0.423 | 0.349 | 0.018 | 0.012 | 0.000 | 0.000 |

## Tuned decision rule and the uncertain band

Band: the tuned thresholds widened by ±width in log-odds (rank: in log V-rank); clips with any class in the band are skipped. Shown for widths 0.25 / 0.5 / 0.75.

| method | tuned rule (best off-screen F1 on val) | band width: clips kept, precision |
|---|---|---|
| `raw` | off-screen if A ≥ 0.5368 and V < 0.2235 | 0.25: 69% kept, P 0.46, 0.5: 45% kept, P 0.55, 0.75: 30% kept, P 0.65 |
| `rank` | audible = top 2 in A; off-screen if V rank > 1 | 0.25: 100% kept, P 0.29, 0.5: 70% kept, P 0.31, 0.75: 70% kept, P 0.31 |
| `global` | off-screen if A ≥ 0.4446 and V < 0.2297 | 0.25: 61% kept, P 0.49, 0.5: 36% kept, P 0.56, 0.75: 23% kept, P 0.69 |
| `per_class` | off-screen if A ≥ 0.4756 and V < 0.2926 | 0.25: 62% kept, P 0.54, 0.5: 40% kept, P 0.65, 0.75: 27% kept, P 0.72 |
| `clip_norm` | off-screen if A ≥ 0.519 and V < 0.4083 | 0.25: 62% kept, P 0.50, 0.5: 41% kept, P 0.57, 0.75: 27% kept, P 0.59 |

## Fitted parameters

- `global`: A = sigmoid(0.789·z -0.339), V = sigmoid(0.812·z -0.199)
- `clip_norm`: A = sigmoid(2.314·ẑ -8.392), V = sigmoid(2.464·ẑ -9.183)
- `per_class`: shrinkage strength A 1, V 100 (picked by val BCE)

Created 2026-11-30T14:45:49 from commit 02e552d. Per-class AP: `per_class_ap.csv`. Figures: `notebooks/03_v1_av_decoders.ipynb`.
