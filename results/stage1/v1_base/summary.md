# Stage 1 v1: v1_base

Train 11,386 / val 765 clips (1,270 more train clips were held out for the old calibrations and not trained on); 21.09M trainable parameters; 11.2 min. Best epoch by val `offscreen_ap`.

## Best epoch (val)

| | mAP A | mAP V | mAP off | F1 A | F1 V | F1 off | P off | R off | clip acc off |
|---|---|---|---|---|---|---|---|---|---|
| v1_base (epoch 5) | 0.594 | 0.661 | 0.379 | 0.579 | 0.552 | 0.419 | 0.461 | 0.384 | 0.396 |
| v0 zero-shot | 0.539 | 0.592 | 0.290 | 0.362 | 0.415 | 0.121 | 0.098 | 0.159 | 0.111 |

| | acc A | acc V | acc off | clip acc off |
|---|---|---|---|---|
| v1_base (epoch 5) | 0.994 | 0.996 | 0.997 | 0.396 |
| v0 zero-shot | 0.991 | 0.994 | 0.993 | 0.111 |

Off-screen threshold (all classes; best off-screen F1 on val): O = σ(z_A)·(1−σ(z_V)) ≥ 0.55. Diagnostic head thresholds (best A / V F1): A ≥ -0.60 (p ≥ 0.354), V ≥ -0.66 (p ≥ 0.341). Tuned on val, so the thresholded numbers are a little optimistic.

Off-screen F1 and clip accuracy by clip slice:

| | F1 off: voice-over | F1 off: background music | F1 off: static image | F1 off: none of these | clip acc: voice-over | clip acc: background music | clip acc: static image | clip acc: none of these |
|---|---|---|---|---|---|---|---|---|
| v1_base (epoch 5) | 0.614 | 0.369 | 0.523 | 0.287 | 0.379 | 0.270 | 0.346 | 0.443 |
| v0 zero-shot | 0.064 | 0.136 | 0.303 | 0.102 | 0.098 | 0.178 | 0.185 | 0.090 |

Per class: `per_class.csv`. Every epoch: `metrics.jsonl`. Val logits: `val_logits.npz`. Figures: `notebooks/03_v1_av_decoders.ipynb`.

## Learning curve (epoch 0 = untrained)

| epoch | train loss | val loss | mAP A | mAP V | off-screen AP (old) |
|---|---|---|---|---|---|
| 0 | – | 1.3082 | 0.022 | 0.013 | 0.003 |
| 1 | 0.0901 | 0.0386 | 0.391 | 0.499 | 0.305 |
| 2 | 0.0342 | 0.0312 | 0.532 | 0.618 | 0.367 |
| 3 | 0.0294 | 0.0299 | 0.566 | 0.640 | 0.365 |
| 4 | 0.0269 | 0.0298 | 0.585 | 0.646 | 0.359 |
| 5 | 0.0253 | 0.0301 | 0.594 | 0.661 | 0.369 |
| 6 | 0.0238 | 0.0291 | 0.593 | 0.667 | 0.364 |
| 7 | 0.0223 | 0.0302 | 0.582 | 0.675 | 0.341 |
| 8 | 0.0208 | 0.0305 | 0.585 | 0.665 | 0.339 |
| 9 | 0.0195 | 0.0313 | 0.583 | 0.674 | 0.354 |
| 10 | 0.0182 | 0.0318 | 0.579 | 0.667 | 0.335 |
| 11 | 0.0166 | 0.0323 | 0.589 | 0.664 | 0.352 |
| 12 | 0.0151 | 0.0337 | 0.585 | 0.662 | 0.312 |
| 13 | 0.0135 | 0.0345 | 0.573 | 0.663 | 0.333 |
| 14 | 0.0119 | 0.0362 | 0.573 | 0.654 | 0.354 |
| 15 | 0.0102 | 0.0379 | 0.569 | 0.662 | 0.326 |
| 16 | 0.0086 | 0.0404 | 0.562 | 0.662 | 0.304 |
| 17 | 0.0072 | 0.0427 | 0.556 | 0.656 | 0.328 |
| 18 | 0.0060 | 0.0445 | 0.550 | 0.642 | 0.318 |
| 19 | 0.0048 | 0.0459 | 0.570 | 0.655 | 0.335 |
| 20 | 0.0039 | 0.0483 | 0.568 | 0.652 | 0.325 |
| 21 | 0.0031 | 0.0504 | 0.567 | 0.649 | 0.328 |
| 22 | 0.0025 | 0.0518 | 0.573 | 0.647 | 0.326 |
| 23 | 0.0020 | 0.0538 | 0.570 | 0.648 | 0.327 |
| 24 | 0.0017 | 0.0551 | 0.571 | 0.646 | 0.329 |
| 25 | 0.0015 | 0.0562 | 0.572 | 0.650 | 0.327 |
| 26 | 0.0013 | 0.0574 | 0.565 | 0.647 | 0.328 |
| 27 | 0.0012 | 0.0577 | 0.570 | 0.643 | 0.328 |
| 28 | 0.0011 | 0.0579 | 0.573 | 0.647 | 0.331 |
| 29 | 0.0010 | 0.0581 | 0.572 | 0.648 | 0.333 |
| 30 | 0.0010 | 0.0582 | 0.573 | 0.648 | 0.333 |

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
