# Stage 1 v1: v1_base

Train 11,386 / val 765 / calibration hold-out 1,270 clips; 21.09M trainable parameters; 11.2 min. Best epoch by val `offscreen_ap`. Thresholds for best F1 are tuned on val, so treat them as optimistic.

## Best epoch (val)

| | map_a | map_v | offscreen_ap | offscreen_ap_given_audible | clip_offscreen_ap | best_f1_f1 | best_f1_precision | best_f1_recall |
|---|---|---|---|---|---|---|---|---|
| v1_base (epoch 5) | 0.594 | 0.661 | 0.369 | 0.782 | 0.783 | 0.404 | 0.405 | 0.404 |
| v0 zero-shot (template mean) | 0.539 | 0.592 | 0.055 | 0.686 | 0.477 | 0.000 | 0.000 | 0.000 |

| | offscreen_ap[voice_over] | offscreen_ap[background_music] | offscreen_ap[static_image] | offscreen_ap[no_flags] |
|---|---|---|---|---|
| v1_base (epoch 5) | 0.577 | 0.297 | 0.508 | 0.232 |
| v0 zero-shot (template mean) | 0.050 | 0.067 | 0.262 | 0.034 |

Best-F1 thresholds: A ≥ 0.55, V < 0.45. Per-class AP: `per_class.csv`. Every epoch: `metrics.jsonl`. The four calibrations of these logits (rank, global Platt, per-class Platt, clip z-score + Platt): [calib/summary.md](calib/summary.md). Figures: `notebooks/03_v1_av_decoders.ipynb`.

## Learning curve (epoch 0 = untrained)

| epoch | train loss | val loss | mAP A | mAP V | off-screen AP | given audible |
|---|---|---|---|---|---|---|
| 0 | – | 1.3082 | 0.022 | 0.013 | 0.003 | 0.419 |
| 1 | 0.0901 | 0.0386 | 0.391 | 0.499 | 0.305 | 0.775 |
| 2 | 0.0342 | 0.0312 | 0.532 | 0.618 | 0.367 | 0.778 |
| 3 | 0.0294 | 0.0299 | 0.566 | 0.640 | 0.365 | 0.793 |
| 4 | 0.0269 | 0.0298 | 0.585 | 0.646 | 0.359 | 0.776 |
| 5 | 0.0253 | 0.0301 | 0.594 | 0.661 | 0.369 | 0.782 |
| 6 | 0.0238 | 0.0291 | 0.593 | 0.667 | 0.364 | 0.785 |
| 7 | 0.0223 | 0.0302 | 0.582 | 0.675 | 0.341 | 0.787 |
| 8 | 0.0208 | 0.0305 | 0.585 | 0.665 | 0.339 | 0.776 |
| 9 | 0.0195 | 0.0313 | 0.583 | 0.674 | 0.354 | 0.787 |
| 10 | 0.0182 | 0.0318 | 0.579 | 0.667 | 0.335 | 0.775 |
| 11 | 0.0166 | 0.0323 | 0.589 | 0.664 | 0.352 | 0.775 |
| 12 | 0.0151 | 0.0337 | 0.585 | 0.662 | 0.312 | 0.760 |
| 13 | 0.0135 | 0.0345 | 0.573 | 0.663 | 0.333 | 0.765 |
| 14 | 0.0119 | 0.0362 | 0.573 | 0.654 | 0.354 | 0.768 |
| 15 | 0.0102 | 0.0379 | 0.569 | 0.662 | 0.326 | 0.767 |
| 16 | 0.0086 | 0.0404 | 0.562 | 0.662 | 0.304 | 0.762 |
| 17 | 0.0072 | 0.0427 | 0.556 | 0.656 | 0.328 | 0.764 |
| 18 | 0.0060 | 0.0445 | 0.550 | 0.642 | 0.318 | 0.754 |
| 19 | 0.0048 | 0.0459 | 0.570 | 0.655 | 0.335 | 0.766 |
| 20 | 0.0039 | 0.0483 | 0.568 | 0.652 | 0.325 | 0.764 |
| 21 | 0.0031 | 0.0504 | 0.567 | 0.649 | 0.328 | 0.756 |
| 22 | 0.0025 | 0.0518 | 0.573 | 0.647 | 0.326 | 0.762 |
| 23 | 0.0020 | 0.0538 | 0.570 | 0.648 | 0.327 | 0.762 |
| 24 | 0.0017 | 0.0551 | 0.571 | 0.646 | 0.329 | 0.761 |
| 25 | 0.0015 | 0.0562 | 0.572 | 0.650 | 0.327 | 0.764 |
| 26 | 0.0013 | 0.0574 | 0.565 | 0.647 | 0.328 | 0.762 |
| 27 | 0.0012 | 0.0577 | 0.570 | 0.643 | 0.328 | 0.763 |
| 28 | 0.0011 | 0.0579 | 0.573 | 0.647 | 0.331 | 0.765 |
| 29 | 0.0010 | 0.0581 | 0.572 | 0.648 | 0.333 | 0.764 |
| 30 | 0.0010 | 0.0582 | 0.573 | 0.648 | 0.333 | 0.764 |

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
