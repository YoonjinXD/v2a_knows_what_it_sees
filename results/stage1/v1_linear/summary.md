# Stage 1 v1: v1_linear

Train 11,383 / val 765 / calibration hold-out 1,273 clips; 1.12M trainable parameters; 13.3 min. Best epoch by val `offscreen_ap`. Thresholds for best F1 are tuned on val, so treat them as optimistic.

## Best epoch (val)

| | map_a | map_v | offscreen_ap | offscreen_ap_given_audible | clip_offscreen_ap | best_f1_f1 | best_f1_precision | best_f1_recall |
|---|---|---|---|---|---|---|---|---|
| v1_linear (epoch 25) | 0.519 | 0.657 | 0.316 | 0.754 | 0.738 | 0.393 | 0.436 | 0.357 |
| v0 zero-shot (template mean) | 0.539 | 0.592 | 0.055 | 0.686 | 0.477 | 0.000 | 0.000 | 0.000 |

| | offscreen_ap[voice_over] | offscreen_ap[background_music] | offscreen_ap[static_image] | offscreen_ap[no_flags] |
|---|---|---|---|---|
| v1_linear (epoch 25) | 0.538 | 0.241 | 0.448 | 0.196 |
| v0 zero-shot (template mean) | 0.050 | 0.067 | 0.262 | 0.034 |

Best-F1 thresholds: A ≥ 0.50, V < 0.30. Per-class AP: `per_class.csv`. Every epoch: `metrics.jsonl`. The four calibrations of these logits (rank, global Platt, per-class Platt, clip z-score + Platt): [calib/summary.md](calib/summary.md). Figures: `notebooks/03_v1_av_decoders.ipynb`.

## Learning curve (epoch 0 = untrained)

| epoch | train loss | val loss | mAP A | mAP V | off-screen AP | given audible |
|---|---|---|---|---|---|---|
| 0 | – | 1.4402 | 0.018 | 0.011 | 0.003 | 0.383 |
| 1 | 0.4120 | 0.0735 | 0.052 | 0.027 | 0.120 | 0.419 |
| 2 | 0.0638 | 0.0543 | 0.160 | 0.161 | 0.206 | 0.579 |
| 3 | 0.0508 | 0.0464 | 0.255 | 0.384 | 0.239 | 0.689 |
| 4 | 0.0437 | 0.0420 | 0.323 | 0.514 | 0.255 | 0.737 |
| 5 | 0.0393 | 0.0392 | 0.365 | 0.579 | 0.268 | 0.750 |
| 6 | 0.0362 | 0.0375 | 0.394 | 0.611 | 0.277 | 0.760 |
| 7 | 0.0340 | 0.0363 | 0.411 | 0.625 | 0.282 | 0.762 |
| 8 | 0.0322 | 0.0354 | 0.433 | 0.635 | 0.295 | 0.767 |
| 9 | 0.0307 | 0.0347 | 0.447 | 0.642 | 0.300 | 0.767 |
| 10 | 0.0296 | 0.0344 | 0.460 | 0.648 | 0.297 | 0.765 |
| 11 | 0.0286 | 0.0340 | 0.467 | 0.651 | 0.303 | 0.766 |
| 12 | 0.0277 | 0.0336 | 0.478 | 0.655 | 0.308 | 0.762 |
| 13 | 0.0269 | 0.0335 | 0.484 | 0.654 | 0.309 | 0.767 |
| 14 | 0.0262 | 0.0333 | 0.489 | 0.658 | 0.311 | 0.756 |
| 15 | 0.0256 | 0.0332 | 0.495 | 0.661 | 0.311 | 0.760 |
| 16 | 0.0251 | 0.0331 | 0.498 | 0.660 | 0.313 | 0.755 |
| 17 | 0.0247 | 0.0330 | 0.502 | 0.663 | 0.313 | 0.758 |
| 18 | 0.0242 | 0.0330 | 0.504 | 0.662 | 0.313 | 0.754 |
| 19 | 0.0239 | 0.0329 | 0.508 | 0.664 | 0.313 | 0.757 |
| 20 | 0.0236 | 0.0329 | 0.511 | 0.660 | 0.308 | 0.756 |
| 21 | 0.0234 | 0.0329 | 0.514 | 0.659 | 0.314 | 0.754 |
| 22 | 0.0232 | 0.0328 | 0.517 | 0.660 | 0.315 | 0.755 |
| 23 | 0.0230 | 0.0328 | 0.519 | 0.659 | 0.315 | 0.754 |
| 24 | 0.0228 | 0.0328 | 0.519 | 0.658 | 0.314 | 0.755 |
| 25 | 0.0227 | 0.0328 | 0.519 | 0.657 | 0.316 | 0.754 |
| 26 | 0.0226 | 0.0328 | 0.520 | 0.658 | 0.315 | 0.753 |
| 27 | 0.0225 | 0.0328 | 0.520 | 0.656 | 0.315 | 0.753 |
| 28 | 0.0224 | 0.0328 | 0.521 | 0.657 | 0.315 | 0.753 |
| 29 | 0.0224 | 0.0328 | 0.521 | 0.657 | 0.315 | 0.753 |
| 30 | 0.0224 | 0.0328 | 0.521 | 0.657 | 0.315 | 0.753 |

## Config

```yaml
version: v1
embeddings: data/embeddings/pe-av-large
queries: head
template: mean
pool:
  audio: 1
  video: 1
model:
  kind: linear
  d_model: 512
  layers: 2
  heads: 8
  dropout: 0.1
train:
  epochs: 30
  batch_size: 64
  lr: 0.0005
  weight_decay: 0.05
  warmup_epochs: 1
  grad_clip: 1.0
  seed: 0
select_metric: offscreen_ap
calibration:
  holdout: 0.1
track:
  clips:
  - oRLzsvwP-0I_000030
  extra: 11
```
