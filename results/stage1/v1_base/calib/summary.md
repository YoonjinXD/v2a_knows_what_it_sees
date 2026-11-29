# v1 calibration: v1 decoder `v1_base`, epoch 5 (fit 1,270 → val 765 clips)

v1 decoder logits (best epoch 5 by val `offscreen_ap`), turned into scores four ways (`src/v2a_offscreen/calibration.py`). Fitted on 1,270 held-out train clips (10% of the train videos, never trained on); thresholds (and per_class's shrinkage) tuned on val, so the F1 values are optimistic. mAP: per-class AP across clips. LRAP: within-clip ranking of the true classes. NLL / ECE: calibration of the probabilities (lower is better; not defined for rank).

| | map_a | map_v | lrap_a | lrap_v | offscreen_ap | offscreen_ap_given_audible | tuned_f1 | tuned_precision | tuned_recall | nll_a | nll_v | ece_a | ece_v |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v1 σ(z) (`raw`) | 0.594 | 0.661 | 0.710 | 0.744 | 0.369 | 0.782 | 0.401 | 0.387 | 0.416 | 0.018 | 0.012 | 0.001 | 0.001 |
| rank within clip (`rank`) | 0.517 | 0.563 | 0.710 | 0.744 | 0.002 | 0.725 | 0.350 | 0.423 | 0.298 |  |  |  |  |
| global Platt (`global`) | 0.594 | 0.661 | 0.710 | 0.744 | 0.369 | 0.782 | 0.401 | 0.387 | 0.416 | 0.018 | 0.012 | 0.000 | 0.000 |
| per-class Platt (`per_class`) | 0.594 | 0.661 | 0.721 | 0.749 | 0.361 | 0.782 | 0.397 | 0.445 | 0.358 | 0.017 | 0.011 | 0.000 | 0.000 |
| clip z-score + Platt (`clip_norm`) | 0.582 | 0.644 | 0.710 | 0.744 | 0.349 | 0.757 | 0.381 | 0.381 | 0.380 | 0.019 | 0.012 | 0.000 | 0.000 |

## Tuned decision rule and the uncertain band

Band: the tuned thresholds widened by ±width in log-odds (rank: in log V-rank); clips with any class in the band are skipped. Shown for widths 0.25 / 0.5 / 0.75.

| method | tuned rule (best off-screen F1 on val) | band width: clips kept, precision |
|---|---|---|
| `raw` | off-screen if A ≥ 0.528 and V < 0.4768 | 0.25: 62% kept, P 0.48, 0.5: 39% kept, P 0.52, 0.75: 28% kept, P 0.60 |
| `rank` | audible = top 1 in A; off-screen if V rank > 1 | 0.25: 100% kept, P 0.42, 0.5: 85% kept, P 0.45, 0.75: 85% kept, P 0.45 |
| `global` | off-screen if A ≥ 0.4354 and V < 0.3829 | 0.25: 58% kept, P 0.48, 0.5: 36% kept, P 0.53, 0.75: 23% kept, P 0.61 |
| `per_class` | off-screen if A ≥ 0.5476 and V < 0.3596 | 0.25: 67% kept, P 0.56, 0.5: 45% kept, P 0.64, 0.75: 29% kept, P 0.69 |
| `clip_norm` | off-screen if A ≥ 0.3999 and V < 0.308 | 0.25: 58% kept, P 0.45, 0.5: 34% kept, P 0.53, 0.75: 20% kept, P 0.62 |

## Fitted parameters

- `global`: A = sigmoid(0.861·z -0.357), V = sigmoid(0.877·z -0.396)
- `clip_norm`: A = sigmoid(2.295·ẑ -8.271), V = sigmoid(2.557·ẑ -9.294)
- `per_class`: shrinkage strength A 0.3, V 30 (picked by val BCE)

Created 2026-11-28T21:37:05 from commit ad948d0. Per-class AP: `per_class_ap.csv`. Figures: `notebooks/03_v1_av_decoders.ipynb`.
