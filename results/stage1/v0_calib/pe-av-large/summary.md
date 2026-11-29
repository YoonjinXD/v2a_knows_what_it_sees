# v0 calibration: v0 zero-shot `pe-av-large` (fit 12,656 → val 765 clips)

Raw v0 logits z = emb · text · scale + bias (template-mean prompts), turned into scores four ways (`src/v2a_offscreen/calibration.py`). Fitted on the 12,656 train clips; thresholds (and per_class's shrinkage) tuned on val, so the F1 values are optimistic. mAP: per-class AP across clips. LRAP: within-clip ranking of the true classes. NLL / ECE: calibration of the probabilities (lower is better; not defined for rank).

| | map_a | map_v | lrap_a | lrap_v | offscreen_ap | offscreen_ap_given_audible | tuned_f1 | tuned_precision | tuned_recall | nll_a | nll_v | ece_a | ece_v |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| raw PE-AV sigmoid(z) (`raw`) | 0.539 | 0.592 | 0.559 | 0.622 | 0.055 | 0.686 | 0.116 | 0.085 | 0.182 | 0.062 | 0.034 | 0.008 | 0.005 |
| rank within clip (`rank`) | 0.494 | 0.489 | 0.559 | 0.622 | 0.003 | 0.701 | 0.144 | 0.119 | 0.182 |  |  |  |  |
| global Platt (`global`) | 0.539 | 0.592 | 0.559 | 0.622 | 0.049 | 0.686 | 0.116 | 0.085 | 0.182 | 0.029 | 0.017 | 0.001 | 0.001 |
| per-class Platt (`per_class`) | 0.539 | 0.592 | 0.691 | 0.709 | 0.189 | 0.686 | 0.282 | 0.266 | 0.300 | 0.021 | 0.013 | 0.001 | 0.000 |
| clip z-score + Platt (`clip_norm`) | 0.589 | 0.626 | 0.559 | 0.622 | 0.079 | 0.715 | 0.145 | 0.099 | 0.272 | 0.027 | 0.016 | 0.000 | 0.001 |

## Tuned decision rule and the uncertain band

Band: the tuned thresholds widened by ±width in log-odds (rank: in log V-rank); clips with any class in the band are skipped. Shown for widths 0.25 / 0.5 / 0.75.

| method | tuned rule (best off-screen F1 on val) | band width: clips kept, precision |
|---|---|---|
| `raw` | off-screen if A ≥ 0.0005338 and V < 0.006639 | 0.25: 32% kept, P 0.13, 0.5: 12% kept, P 0.21, 0.75: 4% kept, P 0.11 |
| `rank` | audible = top 2 in A; off-screen if V rank > 1 | 0.25: 100% kept, P 0.12, 0.5: 65% kept, P 0.13, 0.75: 65% kept, P 0.13 |
| `global` | off-screen if A ≥ 0.194 and V < 0.9054 | 0.25: 52% kept, P 0.12, 0.5: 30% kept, P 0.12, 0.75: 16% kept, P 0.17 |
| `per_class` | off-screen if A ≥ 0.3927 and V < 0.5913 | 0.25: 62% kept, P 0.32, 0.5: 39% kept, P 0.41, 0.75: 24% kept, P 0.49 |
| `clip_norm` | off-screen if A ≥ 0.1509 and V < 0.9265 | 0.25: 38% kept, P 0.12, 0.5: 15% kept, P 0.13, 0.75: 5% kept, P 0.16 |

## Fitted parameters

- `global`: A = sigmoid(1.885·z +12.782), V = sigmoid(2.034·z +12.444)
- `clip_norm`: A = sigmoid(1.534·ẑ -6.533), V = sigmoid(1.760·ẑ -7.511)
- `per_class`: shrinkage strength A 0.1, V 0.1 (picked by val BCE)

Created 2026-11-28T21:27:58 from commit ad948d0. Per-class AP: `per_class_ap.csv`. Figures: `notebooks/02_v0_zero_shot.ipynb`.
