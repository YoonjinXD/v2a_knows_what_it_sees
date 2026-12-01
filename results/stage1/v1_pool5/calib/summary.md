# v1 calibration: v1 decoder `v1_pool5`, epoch 7 (fit 1,268 → val 765 clips)

v1 decoder logits (best epoch 7 by val `offscreen_ap`), turned into scores four ways (`src/v2a_offscreen/calibration.py`). Fitted on 1,268 held-out train clips (10% of the train videos, never trained on); thresholds (and per_class's shrinkage) tuned on val, so the F1 values are optimistic. mAP: per-class AP across clips. LRAP: within-clip ranking of the true classes. NLL / ECE: calibration of the probabilities (lower is better; not defined for rank).

| | map_a | map_v | lrap_a | lrap_v | offscreen_ap | offscreen_ap_given_audible | tuned_f1 | tuned_precision | tuned_recall | nll_a | nll_v | ece_a | ece_v |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v1 σ(z) (`raw`) | 0.580 | 0.656 | 0.690 | 0.748 | 0.369 | 0.798 | 0.408 | 0.413 | 0.404 | 0.019 | 0.012 | 0.002 | 0.001 |
| rank within clip (`rank`) | 0.503 | 0.546 | 0.690 | 0.748 | 0.002 | 0.741 | 0.354 | 0.423 | 0.304 |  |  |  |  |
| global Platt (`global`) | 0.580 | 0.656 | 0.690 | 0.748 | 0.370 | 0.798 | 0.408 | 0.413 | 0.404 | 0.018 | 0.011 | 0.000 | 0.001 |
| per-class Platt (`per_class`) | 0.580 | 0.656 | 0.706 | 0.748 | 0.356 | 0.794 | 0.394 | 0.396 | 0.393 | 0.018 | 0.011 | 0.000 | 0.001 |
| clip z-score + Platt (`clip_norm`) | 0.564 | 0.657 | 0.690 | 0.748 | 0.342 | 0.769 | 0.363 | 0.448 | 0.305 | 0.019 | 0.012 | 0.001 | 0.001 |

## Tuned decision rule and the uncertain band

Band: the tuned thresholds widened by ±width in log-odds (rank: in log V-rank); clips with any class in the band are skipped. Shown for widths 0.25 / 0.5 / 0.75.

| method | tuned rule (best off-screen F1 on val) | band width: clips kept, precision |
|---|---|---|
| `raw` | off-screen if A ≥ 0.4859 and V < 0.4128 | 0.25: 68% kept, P 0.47, 0.5: 47% kept, P 0.54, 0.75: 33% kept, P 0.64 |
| `rank` | audible = top 1 in A; off-screen if V rank > 1 | 0.25: 100% kept, P 0.42, 0.5: 86% kept, P 0.47, 0.75: 86% kept, P 0.47 |
| `global` | off-screen if A ≥ 0.4859 and V < 0.4367 | 0.25: 63% kept, P 0.48, 0.5: 41% kept, P 0.57, 0.75: 27% kept, P 0.69 |
| `per_class` | off-screen if A ≥ 0.4674 and V < 0.4249 | 0.25: 62% kept, P 0.47, 0.5: 39% kept, P 0.58, 0.75: 26% kept, P 0.66 |
| `clip_norm` | off-screen if A ≥ 0.5246 and V < 0.2833 | 0.25: 66% kept, P 0.54, 0.5: 45% kept, P 0.59, 0.75: 31% kept, P 0.62 |

## Fitted parameters

- `global`: A = sigmoid(0.830·z -0.010), V = sigmoid(0.829·z +0.038)
- `clip_norm`: A = sigmoid(2.353·ẑ -8.351), V = sigmoid(2.427·ẑ -9.092)
- `per_class`: shrinkage strength A 1, V 100 (picked by val BCE)

Created 2026-11-30T14:39:46 from commit 02e552d. Per-class AP: `per_class_ap.csv`. Figures: `notebooks/03_v1_av_decoders.ipynb`.
