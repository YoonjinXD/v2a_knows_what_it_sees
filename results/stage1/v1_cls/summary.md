# Stage 1 v1: v1_cls

Train 11,383 / val 765 / calibration hold-out 1,273 clips; 21.09M trainable parameters; 15.0 min. Best epoch by val `offscreen_ap`. Thresholds for best F1 are tuned on val, so treat them as optimistic.

## Best epoch (val)

| | map_a | map_v | offscreen_ap | offscreen_ap_given_audible | clip_offscreen_ap | best_f1_f1 | best_f1_precision | best_f1_recall |
|---|---|---|---|---|---|---|---|---|
| v1_cls (epoch 8) | 0.546 | 0.605 | 0.378 | 0.777 | 0.792 | 0.404 | 0.437 | 0.376 |
| v0 zero-shot (template mean) | 0.539 | 0.592 | 0.055 | 0.686 | 0.477 | 0.000 | 0.000 | 0.000 |

| | offscreen_ap[voice_over] | offscreen_ap[background_music] | offscreen_ap[static_image] | offscreen_ap[no_flags] |
|---|---|---|---|---|
| v1_cls (epoch 8) | 0.610 | 0.293 | 0.483 | 0.247 |
| v0 zero-shot (template mean) | 0.050 | 0.067 | 0.262 | 0.034 |

Best-F1 thresholds: A ≥ 0.50, V < 0.30. Per-class AP: `per_class.csv`. Every epoch: `metrics.jsonl`. The four calibrations of these logits (rank, global Platt, per-class Platt, clip z-score + Platt): [calib/summary.md](calib/summary.md). Figures: `notebooks/03_v1_av_decoders.ipynb`.

## Learning curve (epoch 0 = untrained)

| epoch | train loss | val loss | mAP A | mAP V | off-screen AP | given audible |
|---|---|---|---|---|---|---|
| 0 | – | 1.4594 | 0.016 | 0.015 | 0.003 | 0.409 |
| 1 | 0.1056 | 0.0618 | 0.052 | 0.051 | 0.136 | 0.453 |
| 2 | 0.0524 | 0.0439 | 0.257 | 0.316 | 0.289 | 0.727 |
| 3 | 0.0411 | 0.0375 | 0.363 | 0.459 | 0.318 | 0.763 |
| 4 | 0.0354 | 0.0340 | 0.461 | 0.536 | 0.343 | 0.775 |
| 5 | 0.0321 | 0.0327 | 0.497 | 0.577 | 0.352 | 0.787 |
| 6 | 0.0299 | 0.0317 | 0.525 | 0.608 | 0.355 | 0.787 |
| 7 | 0.0281 | 0.0307 | 0.530 | 0.618 | 0.367 | 0.787 |
| 8 | 0.0266 | 0.0305 | 0.546 | 0.605 | 0.378 | 0.777 |
| 9 | 0.0253 | 0.0301 | 0.550 | 0.625 | 0.361 | 0.788 |
| 10 | 0.0241 | 0.0306 | 0.550 | 0.611 | 0.352 | 0.773 |
| 11 | 0.0228 | 0.0310 | 0.550 | 0.643 | 0.354 | 0.793 |
| 12 | 0.0215 | 0.0311 | 0.548 | 0.638 | 0.357 | 0.781 |
| 13 | 0.0203 | 0.0308 | 0.553 | 0.648 | 0.354 | 0.788 |
| 14 | 0.0190 | 0.0314 | 0.558 | 0.641 | 0.363 | 0.788 |
| 15 | 0.0177 | 0.0319 | 0.550 | 0.648 | 0.335 | 0.783 |
| 16 | 0.0164 | 0.0323 | 0.553 | 0.631 | 0.349 | 0.783 |
| 17 | 0.0149 | 0.0337 | 0.554 | 0.628 | 0.337 | 0.791 |
| 18 | 0.0135 | 0.0349 | 0.532 | 0.637 | 0.341 | 0.783 |
| 19 | 0.0122 | 0.0353 | 0.541 | 0.650 | 0.351 | 0.793 |
| 20 | 0.0109 | 0.0368 | 0.537 | 0.639 | 0.333 | 0.787 |
| 21 | 0.0097 | 0.0385 | 0.528 | 0.635 | 0.321 | 0.785 |
| 22 | 0.0085 | 0.0400 | 0.519 | 0.644 | 0.335 | 0.780 |
| 23 | 0.0077 | 0.0410 | 0.525 | 0.640 | 0.325 | 0.770 |
| 24 | 0.0068 | 0.0425 | 0.516 | 0.632 | 0.323 | 0.780 |
| 25 | 0.0062 | 0.0433 | 0.521 | 0.638 | 0.316 | 0.774 |
| 26 | 0.0058 | 0.0442 | 0.520 | 0.633 | 0.320 | 0.779 |
| 27 | 0.0054 | 0.0447 | 0.520 | 0.634 | 0.320 | 0.778 |
| 28 | 0.0052 | 0.0451 | 0.517 | 0.634 | 0.320 | 0.778 |
| 29 | 0.0051 | 0.0452 | 0.519 | 0.631 | 0.319 | 0.778 |
| 30 | 0.0050 | 0.0452 | 0.517 | 0.630 | 0.319 | 0.778 |

## Config

```yaml
version: v1
embeddings: data/embeddings/pe-av-large
queries: cls
template: mean
pool:
  audio: 1
  video: 1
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
