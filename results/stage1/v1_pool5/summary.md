# Stage 1 v1: v1_pool5

Train 11,388 / val 765 / calibration hold-out 1,268 clips; 21.09M trainable parameters; 12.3 min. Best epoch by val `offscreen_ap`. Thresholds for best F1 are tuned on val, so treat them as optimistic.

## Best epoch (val)

| | map_a | map_v | offscreen_ap | offscreen_ap_given_audible | clip_offscreen_ap | best_f1_f1 | best_f1_precision | best_f1_recall |
|---|---|---|---|---|---|---|---|---|
| v1_pool5 (epoch 7) | 0.580 | 0.656 | 0.369 | 0.798 | 0.767 | 0.408 | 0.441 | 0.379 |
| v0 zero-shot (template mean) | 0.539 | 0.592 | 0.055 | 0.686 | 0.477 | 0.000 | 0.000 | 0.000 |

| | offscreen_ap[voice_over] | offscreen_ap[background_music] | offscreen_ap[static_image] | offscreen_ap[no_flags] |
|---|---|---|---|---|
| v1_pool5 (epoch 7) | 0.581 | 0.267 | 0.507 | 0.230 |
| v0 zero-shot (template mean) | 0.050 | 0.067 | 0.262 | 0.034 |

Best-F1 thresholds: A ≥ 0.50, V < 0.30. Per-class AP: `per_class.csv`. Every epoch: `metrics.jsonl`. The four calibrations of these logits (rank, global Platt, per-class Platt, clip z-score + Platt): [calib/summary.md](calib/summary.md). Figures: `notebooks/03_v1_av_decoders.ipynb`.

## Learning curve (epoch 0 = untrained)

| epoch | train loss | val loss | mAP A | mAP V | off-screen AP | given audible |
|---|---|---|---|---|---|---|
| 0 | – | 1.3228 | 0.020 | 0.013 | 0.003 | 0.421 |
| 1 | 0.0915 | 0.0412 | 0.329 | 0.515 | 0.281 | 0.787 |
| 2 | 0.0355 | 0.0326 | 0.504 | 0.611 | 0.316 | 0.783 |
| 3 | 0.0306 | 0.0311 | 0.530 | 0.643 | 0.320 | 0.793 |
| 4 | 0.0284 | 0.0311 | 0.558 | 0.649 | 0.352 | 0.790 |
| 5 | 0.0266 | 0.0316 | 0.579 | 0.659 | 0.363 | 0.779 |
| 6 | 0.0252 | 0.0302 | 0.585 | 0.647 | 0.352 | 0.788 |
| 7 | 0.0240 | 0.0307 | 0.580 | 0.656 | 0.369 | 0.798 |
| 8 | 0.0228 | 0.0298 | 0.576 | 0.667 | 0.366 | 0.784 |
| 9 | 0.0216 | 0.0306 | 0.589 | 0.671 | 0.361 | 0.794 |
| 10 | 0.0203 | 0.0309 | 0.587 | 0.652 | 0.339 | 0.766 |
| 11 | 0.0192 | 0.0315 | 0.590 | 0.666 | 0.332 | 0.772 |
| 12 | 0.0179 | 0.0317 | 0.586 | 0.663 | 0.342 | 0.785 |
| 13 | 0.0168 | 0.0324 | 0.579 | 0.664 | 0.341 | 0.783 |
| 14 | 0.0153 | 0.0334 | 0.573 | 0.651 | 0.327 | 0.785 |
| 15 | 0.0139 | 0.0346 | 0.585 | 0.670 | 0.332 | 0.785 |
| 16 | 0.0124 | 0.0355 | 0.572 | 0.659 | 0.316 | 0.776 |
| 17 | 0.0108 | 0.0374 | 0.577 | 0.658 | 0.324 | 0.769 |
| 18 | 0.0094 | 0.0385 | 0.574 | 0.649 | 0.320 | 0.764 |
| 19 | 0.0081 | 0.0404 | 0.569 | 0.651 | 0.315 | 0.773 |
| 20 | 0.0068 | 0.0422 | 0.562 | 0.644 | 0.311 | 0.773 |
| 21 | 0.0057 | 0.0435 | 0.567 | 0.646 | 0.310 | 0.770 |
| 22 | 0.0048 | 0.0455 | 0.558 | 0.651 | 0.325 | 0.777 |
| 23 | 0.0040 | 0.0472 | 0.553 | 0.653 | 0.314 | 0.773 |
| 24 | 0.0035 | 0.0486 | 0.558 | 0.654 | 0.321 | 0.780 |
| 25 | 0.0030 | 0.0497 | 0.561 | 0.655 | 0.322 | 0.776 |
| 26 | 0.0027 | 0.0506 | 0.561 | 0.653 | 0.314 | 0.775 |
| 27 | 0.0024 | 0.0510 | 0.563 | 0.654 | 0.320 | 0.776 |
| 28 | 0.0023 | 0.0513 | 0.561 | 0.651 | 0.319 | 0.776 |
| 29 | 0.0022 | 0.0514 | 0.561 | 0.655 | 0.319 | 0.777 |
| 30 | 0.0022 | 0.0515 | 0.560 | 0.655 | 0.319 | 0.777 |

## Config

```yaml
version: v1
embeddings: data/embeddings/pe-av-large
queries: head
template: mean
pool:
  audio: 5
  video: 6
model:
  kind: decoder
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
