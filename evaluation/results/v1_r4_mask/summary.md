# Stage 1 v1: v1_r4_mask

Train 12,656 / val 765 clips; 21.09M trainable parameters; 12.3 min. Best epoch by val `map_off`.

## Best epoch (val)

| | mAP A | mAP V | mAP off | F1 A | F1 V | F1 off | P off | R off |
|---|---|---|---|---|---|---|---|---|
| v1_r4_mask (epoch 11) | 0.603 | 0.660 | 0.404 | 0.597 | 0.563 | 0.420 | 0.426 | 0.415 |
| v0 zero-shot | 0.539 | 0.592 | 0.290 | 0.362 | 0.415 | 0.121 | 0.098 | 0.159 |

| | acc A | acc V | acc off |
|---|---|---|---|
| v1_r4_mask (epoch 11) | 0.994 | 0.996 | 0.996 |
| v0 zero-shot | 0.991 | 0.994 | 0.993 |

Off-screen threshold (all classes; best off-screen F1 on val): O = σ(z_A)·(1−σ(z_V)) ≥ 0.59. Diagnostic head thresholds (best A / V F1): A ≥ -0.54 (p ≥ 0.369), V ≥ -0.83 (p ≥ 0.304). Tuned on val, so the thresholded numbers are a little optimistic.

Off-screen F1 by clip slice:

| | F1 off: voice-over | F1 off: background music | F1 off: static image | F1 off: none of these |
|---|---|---|---|---|
| v1_r4_mask (epoch 11) | 0.618 | 0.352 | 0.574 | 0.295 |
| v0 zero-shot | 0.064 | 0.136 | 0.303 | 0.102 |

Per class: `per_class.csv`. Every epoch: `metrics.jsonl`. Val logits: `val_logits.npz`. Figures: `method_b/notebooks/pe-av/02_v1_av_decoders.ipynb`.

## Learning curve (epoch 0 = untrained)

| epoch | train loss | val loss | mAP A | mAP V | mAP off |
|---|---|---|---|---|---|
| 0 | – | 1.3082 | 0.022 | 0.013 | 0.012 |
| 1 | 0.0869 | 0.0368 | 0.425 | 0.543 | 0.295 |
| 2 | 0.0334 | 0.0307 | 0.540 | 0.621 | 0.339 |
| 3 | 0.0292 | 0.0300 | 0.579 | 0.643 | 0.363 |
| 4 | 0.0272 | 0.0293 | 0.597 | 0.657 | 0.370 |
| 5 | 0.0256 | 0.0294 | 0.615 | 0.659 | 0.381 |
| 6 | 0.0243 | 0.0289 | 0.614 | 0.665 | 0.387 |
| 7 | 0.0232 | 0.0296 | 0.590 | 0.674 | 0.380 |
| 8 | 0.0221 | 0.0298 | 0.597 | 0.661 | 0.373 |
| 9 | 0.0210 | 0.0298 | 0.606 | 0.676 | 0.391 |
| 10 | 0.0199 | 0.0302 | 0.603 | 0.677 | 0.382 |
| 11 | 0.0187 | 0.0310 | 0.603 | 0.660 | 0.404 |
| 12 | 0.0174 | 0.0315 | 0.593 | 0.672 | 0.373 |
| 13 | 0.0161 | 0.0324 | 0.593 | 0.658 | 0.369 |
| 14 | 0.0149 | 0.0326 | 0.612 | 0.672 | 0.394 |
| 15 | 0.0133 | 0.0344 | 0.594 | 0.645 | 0.374 |
| 16 | 0.0120 | 0.0348 | 0.582 | 0.664 | 0.376 |
| 17 | 0.0104 | 0.0366 | 0.589 | 0.671 | 0.360 |
| 18 | 0.0092 | 0.0383 | 0.582 | 0.656 | 0.354 |
| 19 | 0.0078 | 0.0401 | 0.587 | 0.663 | 0.361 |
| 20 | 0.0067 | 0.0415 | 0.586 | 0.666 | 0.363 |
| 21 | 0.0057 | 0.0436 | 0.583 | 0.660 | 0.364 |
| 22 | 0.0048 | 0.0442 | 0.590 | 0.659 | 0.364 |
| 23 | 0.0042 | 0.0461 | 0.585 | 0.653 | 0.357 |
| 24 | 0.0036 | 0.0471 | 0.578 | 0.661 | 0.361 |
| 25 | 0.0032 | 0.0479 | 0.581 | 0.664 | 0.366 |
| 26 | 0.0029 | 0.0489 | 0.586 | 0.658 | 0.366 |
| 27 | 0.0027 | 0.0495 | 0.584 | 0.659 | 0.365 |
| 28 | 0.0025 | 0.0496 | 0.584 | 0.661 | 0.369 |
| 29 | 0.0025 | 0.0497 | 0.584 | 0.661 | 0.367 |
| 30 | 0.0024 | 0.0497 | 0.584 | 0.660 | 0.367 |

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
audio_extra: null
ast_embeddings: data/embeddings/ast-audioset
offscreen_head: false
loss:
  kind: bce
  gamma_pos: 0.0
  gamma_neg: 4.0
  clip: 0.05
augment:
  time_mask: 2
  max_mask_frac: 0.1
  token_drop: 0.1
  mixup: 0.0
select_metric: map_off
track:
  clips:
  - oRLzsvwP-0I_000030
  extra: 11
```
