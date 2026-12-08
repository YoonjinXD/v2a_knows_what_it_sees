# Stage 1 v1: v1_r4_mask_s1

Train 12,656 / val 765 clips; 21.09M trainable parameters; 11.3 min. Best epoch by val `map_off`.

## Best epoch (val)

| | mAP A | mAP V | mAP off | F1 A | F1 V | F1 off | P off | R off |
|---|---|---|---|---|---|---|---|---|
| v1_r4_mask_s1 (epoch 18) | 0.607 | 0.657 | 0.405 | 0.587 | 0.558 | 0.391 | 0.380 | 0.402 |
| v0 zero-shot | 0.539 | 0.592 | 0.290 | 0.362 | 0.415 | 0.121 | 0.098 | 0.159 |

| | acc A | acc V | acc off |
|---|---|---|---|
| v1_r4_mask_s1 (epoch 18) | 0.994 | 0.996 | 0.996 |
| v0 zero-shot | 0.991 | 0.994 | 0.993 |

Off-screen threshold (all classes; best off-screen F1 on val): O = σ(z_A)·(1−σ(z_V)) ≥ 0.613. Diagnostic head thresholds (best A / V F1): A ≥ -0.85 (p ≥ 0.3), V ≥ -0.35 (p ≥ 0.413). Tuned on val, so the thresholded numbers are a little optimistic.

Off-screen F1 by clip slice:

| | F1 off: voice-over | F1 off: background music | F1 off: static image | F1 off: none of these |
|---|---|---|---|---|
| v1_r4_mask_s1 (epoch 18) | 0.561 | 0.317 | 0.540 | 0.290 |
| v0 zero-shot | 0.064 | 0.136 | 0.303 | 0.102 |

Per class: `per_class.csv`. Every epoch: `metrics.jsonl`. Val logits: `val_logits.npz`. Figures: `method_b/notebooks/pe-av/02_v1_av_decoders.ipynb`.

## Learning curve (epoch 0 = untrained)

| epoch | train loss | val loss | mAP A | mAP V | mAP off |
|---|---|---|---|---|---|
| 0 | – | 1.2334 | 0.014 | 0.012 | 0.009 |
| 1 | 0.0849 | 0.0382 | 0.419 | 0.519 | 0.299 |
| 2 | 0.0335 | 0.0304 | 0.555 | 0.620 | 0.359 |
| 3 | 0.0293 | 0.0299 | 0.583 | 0.642 | 0.371 |
| 4 | 0.0272 | 0.0293 | 0.582 | 0.658 | 0.370 |
| 5 | 0.0257 | 0.0294 | 0.587 | 0.659 | 0.393 |
| 6 | 0.0245 | 0.0293 | 0.601 | 0.662 | 0.393 |
| 7 | 0.0233 | 0.0298 | 0.605 | 0.679 | 0.377 |
| 8 | 0.0222 | 0.0297 | 0.612 | 0.662 | 0.380 |
| 9 | 0.0210 | 0.0306 | 0.589 | 0.669 | 0.366 |
| 10 | 0.0200 | 0.0301 | 0.613 | 0.663 | 0.396 |
| 11 | 0.0188 | 0.0313 | 0.604 | 0.671 | 0.395 |
| 12 | 0.0176 | 0.0314 | 0.605 | 0.680 | 0.372 |
| 13 | 0.0163 | 0.0321 | 0.598 | 0.661 | 0.388 |
| 14 | 0.0149 | 0.0328 | 0.601 | 0.662 | 0.375 |
| 15 | 0.0134 | 0.0335 | 0.609 | 0.651 | 0.388 |
| 16 | 0.0120 | 0.0347 | 0.607 | 0.668 | 0.384 |
| 17 | 0.0105 | 0.0366 | 0.605 | 0.650 | 0.391 |
| 18 | 0.0094 | 0.0374 | 0.607 | 0.657 | 0.405 |
| 19 | 0.0080 | 0.0394 | 0.600 | 0.652 | 0.392 |
| 20 | 0.0068 | 0.0411 | 0.601 | 0.648 | 0.383 |
| 21 | 0.0059 | 0.0424 | 0.602 | 0.656 | 0.383 |
| 22 | 0.0049 | 0.0438 | 0.600 | 0.657 | 0.374 |
| 23 | 0.0043 | 0.0449 | 0.597 | 0.649 | 0.378 |
| 24 | 0.0037 | 0.0463 | 0.598 | 0.645 | 0.387 |
| 25 | 0.0033 | 0.0476 | 0.598 | 0.647 | 0.384 |
| 26 | 0.0029 | 0.0481 | 0.600 | 0.644 | 0.382 |
| 27 | 0.0028 | 0.0488 | 0.599 | 0.642 | 0.381 |
| 28 | 0.0027 | 0.0489 | 0.598 | 0.641 | 0.379 |
| 29 | 0.0025 | 0.0491 | 0.599 | 0.642 | 0.381 |
| 30 | 0.0025 | 0.0491 | 0.599 | 0.642 | 0.380 |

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
  seed: 1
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
