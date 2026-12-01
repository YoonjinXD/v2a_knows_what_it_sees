# v1 calibration: v1 decoder `v1_small`, epoch 3 (fit 1,284 → val 765 clips)

v1 decoder logits (best epoch 3 by val `offscreen_ap`), turned into scores four ways (`src/v2a_offscreen/calibration.py`). Fitted on 1,284 held-out train clips (10% of the train videos, never trained on); thresholds (and per_class's shrinkage) tuned on val, so the F1 values are optimistic. mAP: per-class AP across clips. LRAP: within-clip ranking of the true classes. NLL / ECE: calibration of the probabilities (lower is better; not defined for rank).

| | map_a | map_v | lrap_a | lrap_v | offscreen_ap | offscreen_ap_given_audible | tuned_f1 | tuned_precision | tuned_recall | nll_a | nll_v | ece_a | ece_v |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v1 σ(z) (`raw`) | 0.529 | 0.636 | 0.683 | 0.712 | 0.367 | 0.809 | 0.395 | 0.396 | 0.394 | 0.019 | 0.012 | 0.001 | 0.000 |
| rank within clip (`rank`) | 0.464 | 0.490 | 0.683 | 0.712 | 0.003 | 0.746 | 0.340 | 0.404 | 0.294 |  |  |  |  |
| global Platt (`global`) | 0.529 | 0.636 | 0.683 | 0.712 | 0.365 | 0.809 | 0.395 | 0.396 | 0.394 | 0.019 | 0.012 | 0.000 | 0.000 |
| per-class Platt (`per_class`) | 0.529 | 0.636 | 0.692 | 0.718 | 0.370 | 0.801 | 0.407 | 0.434 | 0.383 | 0.018 | 0.011 | 0.000 | 0.000 |
| clip z-score + Platt (`clip_norm`) | 0.520 | 0.615 | 0.683 | 0.712 | 0.323 | 0.777 | 0.363 | 0.435 | 0.312 | 0.019 | 0.012 | 0.000 | 0.001 |

## Tuned decision rule and the uncertain band

Band: the tuned thresholds widened by ±width in log-odds (rank: in log V-rank); clips with any class in the band are skipped. Shown for widths 0.25 / 0.5 / 0.75.

| method | tuned rule (best off-screen F1 on val) | band width: clips kept, precision |
|---|---|---|
| `raw` | off-screen if A ≥ 0.453 and V < 0.2897 | 0.25: 57% kept, P 0.50, 0.5: 35% kept, P 0.59, 0.75: 22% kept, P 0.68 |
| `rank` | audible = top 1 in A; off-screen if V rank > 1 | 0.25: 100% kept, P 0.40, 0.5: 86% kept, P 0.43, 0.75: 86% kept, P 0.43 |
| `global` | off-screen if A ≥ 0.4158 and V < 0.2653 | 0.25: 57% kept, P 0.51, 0.5: 34% kept, P 0.60, 0.75: 22% kept, P 0.68 |
| `per_class` | off-screen if A ≥ 0.4373 and V < 0.2482 | 0.25: 58% kept, P 0.54, 0.5: 36% kept, P 0.66, 0.75: 23% kept, P 0.73 |
| `clip_norm` | off-screen if A ≥ 0.5107 and V < 0.3155 | 0.25: 68% kept, P 0.51, 0.5: 46% kept, P 0.59, 0.75: 30% kept, P 0.66 |

## Fitted parameters

- `global`: A = sigmoid(0.994·z -0.153), V = sigmoid(0.980·z -0.140)
- `clip_norm`: A = sigmoid(2.289·ẑ -8.334), V = sigmoid(2.503·ẑ -9.343)
- `per_class`: shrinkage strength A 30, V 100 (picked by val BCE)

Created 2026-11-30T14:40:11 from commit 02e552d. Per-class AP: `per_class_ap.csv`. Figures: `notebooks/03_v1_av_decoders.ipynb`.
