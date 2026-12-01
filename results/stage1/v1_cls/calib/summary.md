# v1 calibration: v1 decoder `v1_cls`, epoch 8 (fit 1,273 → val 765 clips)

v1 decoder logits (best epoch 8 by val `offscreen_ap`), turned into scores four ways (`src/v2a_offscreen/calibration.py`). Fitted on 1,273 held-out train clips (10% of the train videos, never trained on); thresholds (and per_class's shrinkage) tuned on val, so the F1 values are optimistic. mAP: per-class AP across clips. LRAP: within-clip ranking of the true classes. NLL / ECE: calibration of the probabilities (lower is better; not defined for rank).

| | map_a | map_v | lrap_a | lrap_v | offscreen_ap | offscreen_ap_given_audible | tuned_f1 | tuned_precision | tuned_recall | nll_a | nll_v | ece_a | ece_v |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v1 σ(z) (`raw`) | 0.546 | 0.605 | 0.683 | 0.719 | 0.378 | 0.777 | 0.403 | 0.476 | 0.349 | 0.019 | 0.012 | 0.001 | 0.000 |
| rank within clip (`rank`) | 0.449 | 0.506 | 0.683 | 0.719 | 0.002 | 0.724 | 0.350 | 0.422 | 0.298 |  |  |  |  |
| global Platt (`global`) | 0.546 | 0.605 | 0.683 | 0.719 | 0.377 | 0.777 | 0.403 | 0.476 | 0.349 | 0.019 | 0.012 | 0.000 | 0.000 |
| per-class Platt (`per_class`) | 0.546 | 0.605 | 0.688 | 0.718 | 0.369 | 0.778 | 0.400 | 0.429 | 0.375 | 0.018 | 0.012 | 0.001 | 0.000 |
| clip z-score + Platt (`clip_norm`) | 0.523 | 0.596 | 0.683 | 0.719 | 0.334 | 0.750 | 0.363 | 0.455 | 0.302 | 0.019 | 0.013 | 0.000 | 0.001 |

## Tuned decision rule and the uncertain band

Band: the tuned thresholds widened by ±width in log-odds (rank: in log V-rank); clips with any class in the band are skipped. Shown for widths 0.25 / 0.5 / 0.75.

| method | tuned rule (best off-screen F1 on val) | band width: clips kept, precision |
|---|---|---|
| `raw` | off-screen if A ≥ 0.5998 and V < 0.3754 | 0.25: 68% kept, P 0.55, 0.5: 49% kept, P 0.65, 0.75: 33% kept, P 0.72 |
| `rank` | audible = top 1 in A; off-screen if V rank > 1 | 0.25: 100% kept, P 0.42, 0.5: 87% kept, P 0.46, 0.75: 87% kept, P 0.46 |
| `global` | off-screen if A ≥ 0.5474 and V < 0.3698 | 0.25: 66% kept, P 0.57, 0.5: 46% kept, P 0.66, 0.75: 29% kept, P 0.73 |
| `per_class` | off-screen if A ≥ 0.4019 and V < 0.1944 | 0.25: 56% kept, P 0.51, 0.5: 34% kept, P 0.66, 0.75: 20% kept, P 0.72 |
| `clip_norm` | off-screen if A ≥ 0.5328 and V < 0.3293 | 0.25: 70% kept, P 0.54, 0.5: 47% kept, P 0.64, 0.75: 31% kept, P 0.67 |

## Fitted parameters

- `global`: A = sigmoid(0.903·z -0.175), V = sigmoid(0.982·z -0.033)
- `clip_norm`: A = sigmoid(2.477·ẑ -8.530), V = sigmoid(2.715·ẑ -9.686)
- `per_class`: shrinkage strength A 0.3, V 300 (picked by val BCE)

Created 2026-11-30T14:42:21 from commit 02e552d. Per-class AP: `per_class_ap.csv`. Figures: `notebooks/03_v1_av_decoders.ipynb`.
