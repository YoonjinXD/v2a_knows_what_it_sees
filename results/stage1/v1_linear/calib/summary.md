# v1 calibration: v1 linear `v1_linear`, epoch 25 (fit 1,273 → val 765 clips)

v1 decoder logits (best epoch 25 by val `offscreen_ap`), turned into scores four ways (`src/v2a_offscreen/calibration.py`). Fitted on 1,273 held-out train clips (10% of the train videos, never trained on); thresholds (and per_class's shrinkage) tuned on val, so the F1 values are optimistic. mAP: per-class AP across clips. LRAP: within-clip ranking of the true classes. NLL / ECE: calibration of the probabilities (lower is better; not defined for rank).

| | map_a | map_v | lrap_a | lrap_v | offscreen_ap | offscreen_ap_given_audible | tuned_f1 | tuned_precision | tuned_recall | nll_a | nll_v | ece_a | ece_v |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v1 σ(z) (`raw`) | 0.519 | 0.657 | 0.703 | 0.748 | 0.316 | 0.754 | 0.390 | 0.414 | 0.368 | 0.020 | 0.012 | 0.002 | 0.001 |
| rank within clip (`rank`) | 0.511 | 0.569 | 0.703 | 0.749 | 0.002 | 0.721 | 0.346 | 0.283 | 0.446 |  |  |  |  |
| global Platt (`global`) | 0.519 | 0.657 | 0.703 | 0.748 | 0.316 | 0.754 | 0.390 | 0.414 | 0.368 | 0.020 | 0.012 | 0.002 | 0.001 |
| per-class Platt (`per_class`) | 0.519 | 0.657 | 0.703 | 0.747 | 0.312 | 0.753 | 0.388 | 0.415 | 0.365 | 0.020 | 0.012 | 0.002 | 0.001 |
| clip z-score + Platt (`clip_norm`) | 0.571 | 0.669 | 0.703 | 0.748 | 0.362 | 0.751 | 0.387 | 0.387 | 0.387 | 0.019 | 0.011 | 0.001 | 0.000 |

## Tuned decision rule and the uncertain band

Band: the tuned thresholds widened by ±width in log-odds (rank: in log V-rank); clips with any class in the band are skipped. Shown for widths 0.25 / 0.5 / 0.75.

| method | tuned rule (best off-screen F1 on val) | band width: clips kept, precision |
|---|---|---|
| `raw` | off-screen if A ≥ 0.4323 and V < 0.238 | 0.25: 71% kept, P 0.56, 0.5: 51% kept, P 0.64, 0.75: 37% kept, P 0.70 |
| `rank` | audible = top 2 in A; off-screen if V rank > 1 | 0.25: 100% kept, P 0.28, 0.5: 71% kept, P 0.31, 0.75: 71% kept, P 0.31 |
| `global` | off-screen if A ≥ 0.4434 and V < 0.2226 | 0.25: 70% kept, P 0.56, 0.5: 50% kept, P 0.65, 0.75: 37% kept, P 0.70 |
| `per_class` | off-screen if A ≥ 0.4471 and V < 0.2312 | 0.25: 70% kept, P 0.54, 0.5: 51% kept, P 0.64, 0.75: 38% kept, P 0.69 |
| `clip_norm` | off-screen if A ≥ 0.4857 and V < 0.5472 | 0.25: 65% kept, P 0.44, 0.5: 43% kept, P 0.50, 0.75: 29% kept, P 0.57 |

## Fitted parameters

- `global`: A = sigmoid(1.009·z +0.048), V = sigmoid(0.876·z -0.232)
- `clip_norm`: A = sigmoid(1.955·ẑ -7.651), V = sigmoid(2.256·ẑ -8.866)
- `per_class`: shrinkage strength A 3000, V 300 (picked by val BCE)

Created 2026-11-30T14:41:29 from commit 02e552d. Per-class AP: `per_class_ap.csv`. Figures: `notebooks/03_v1_av_decoders.ipynb`.
