# v1 calibration: v1 decoder `v1_seed1`, epoch 10 (fit 1,255 → val 765 clips)

v1 decoder logits (best epoch 10 by val `offscreen_ap`), turned into scores four ways (`src/v2a_offscreen/calibration.py`). Fitted on 1,255 held-out train clips (10% of the train videos, never trained on); thresholds (and per_class's shrinkage) tuned on val, so the F1 values are optimistic. mAP: per-class AP across clips. LRAP: within-clip ranking of the true classes. NLL / ECE: calibration of the probabilities (lower is better; not defined for rank).

| | map_a | map_v | lrap_a | lrap_v | offscreen_ap | offscreen_ap_given_audible | tuned_f1 | tuned_precision | tuned_recall | nll_a | nll_v | ece_a | ece_v |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v1 σ(z) (`raw`) | 0.594 | 0.667 | 0.715 | 0.738 | 0.373 | 0.780 | 0.416 | 0.450 | 0.386 | 0.020 | 0.012 | 0.002 | 0.001 |
| rank within clip (`rank`) | 0.518 | 0.540 | 0.715 | 0.738 | 0.002 | 0.716 | 0.342 | 0.279 | 0.442 |  |  |  |  |
| global Platt (`global`) | 0.594 | 0.667 | 0.715 | 0.738 | 0.372 | 0.780 | 0.416 | 0.450 | 0.386 | 0.018 | 0.011 | 0.001 | 0.001 |
| per-class Platt (`per_class`) | 0.594 | 0.667 | 0.719 | 0.746 | 0.367 | 0.776 | 0.409 | 0.376 | 0.449 | 0.018 | 0.011 | 0.001 | 0.001 |
| clip z-score + Platt (`clip_norm`) | 0.588 | 0.658 | 0.715 | 0.738 | 0.337 | 0.753 | 0.365 | 0.351 | 0.380 | 0.018 | 0.012 | 0.000 | 0.001 |

## Tuned decision rule and the uncertain band

Band: the tuned thresholds widened by ±width in log-odds (rank: in log V-rank); clips with any class in the band are skipped. Shown for widths 0.25 / 0.5 / 0.75.

| method | tuned rule (best off-screen F1 on val) | band width: clips kept, precision |
|---|---|---|
| `raw` | off-screen if A ≥ 0.6488 and V < 0.2383 | 0.25: 73% kept, P 0.52, 0.5: 53% kept, P 0.59, 0.75: 41% kept, P 0.61 |
| `rank` | audible = top 2 in A; off-screen if V rank > 1 | 0.25: 100% kept, P 0.28, 0.5: 70% kept, P 0.31, 0.75: 70% kept, P 0.31 |
| `global` | off-screen if A ≥ 0.4952 and V < 0.2626 | 0.25: 64% kept, P 0.54, 0.5: 42% kept, P 0.61, 0.75: 30% kept, P 0.63 |
| `per_class` | off-screen if A ≥ 0.3933 and V < 0.4057 | 0.25: 62% kept, P 0.44, 0.5: 36% kept, P 0.54, 0.75: 22% kept, P 0.66 |
| `clip_norm` | off-screen if A ≥ 0.3565 and V < 0.2564 | 0.25: 54% kept, P 0.41, 0.5: 33% kept, P 0.45, 0.75: 19% kept, P 0.46 |

## Fitted parameters

- `global`: A = sigmoid(0.676·z -0.434), V = sigmoid(0.776·z -0.131)
- `clip_norm`: A = sigmoid(2.237·ẑ -8.078), V = sigmoid(2.444·ẑ -9.083)
- `per_class`: shrinkage strength A 1, V 100 (picked by val BCE)

Created 2026-11-30T14:46:26 from commit 02e552d. Per-class AP: `per_class_ap.csv`. Figures: `notebooks/03_v1_av_decoders.ipynb`.
