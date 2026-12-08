# Stage 1 v1: v1_r5_fold0

Train 9,472 / val 765 clips (cross-fit for v3: 3,184 more train clips, fold 0 of 4, were held out and answered at the end); 32.55M trainable parameters; 17.8 min. Best epoch by val `map_off`.

## Best epoch (val)

| | mAP A | mAP V | mAP off | F1 A | F1 V | F1 off | P off | R off |
|---|---|---|---|---|---|---|---|---|
| v1_r5_fold0 (epoch 11) | 0.607 | 0.678 | 0.451 | 0.595 | 0.572 | 0.458 | 0.486 | 0.434 |
| v0 zero-shot | 0.539 | 0.592 | 0.290 | 0.362 | 0.415 | 0.121 | 0.098 | 0.159 |

| | acc A | acc V | acc off |
|---|---|---|---|
| v1_r5_fold0 (epoch 11) | 0.994 | 0.996 | 0.997 |
| v0 zero-shot | 0.991 | 0.994 | 0.993 |

Off-screen threshold (all classes; best off-screen F1 on val): O = σ(z_off) (the learned off-screen head) ≥ 0.298. Diagnostic head thresholds (best A / V F1): A ≥ -0.77 (p ≥ 0.316), V ≥ -0.87 (p ≥ 0.296). The product rule σ(z_A)·(1−σ(z_V)) on this run's own A and V would get mAP off 0.391, F1 off 0.407. Tuned on val, so the thresholded numbers are a little optimistic.

Off-screen F1 by clip slice:

| | F1 off: voice-over | F1 off: background music | F1 off: static image | F1 off: none of these |
|---|---|---|---|---|
| v1_r5_fold0 (epoch 11) | 0.647 | 0.391 | 0.566 | 0.344 |
| v0 zero-shot | 0.064 | 0.136 | 0.303 | 0.102 |

Per class: `per_class.csv`. Every epoch: `metrics.jsonl`. Val logits: `val_logits.npz`. Figures: `method_b/notebooks/pe-av/02_v1_av_decoders.ipynb`.

## Learning curve (epoch 0 = untrained)

| epoch | train loss | val loss | mAP A | mAP V | mAP off |
|---|---|---|---|---|---|
| 0 | – | 1.6879 | 0.022 | 0.013 | 0.012 |
| 1 | 0.1259 | 0.0535 | 0.333 | 0.462 | 0.279 |
| 2 | 0.0517 | 0.0433 | 0.512 | 0.606 | 0.372 |
| 3 | 0.0455 | 0.0417 | 0.551 | 0.629 | 0.395 |
| 4 | 0.0428 | 0.0398 | 0.576 | 0.650 | 0.421 |
| 5 | 0.0405 | 0.0390 | 0.600 | 0.652 | 0.434 |
| 6 | 0.0389 | 0.0389 | 0.596 | 0.667 | 0.433 |
| 7 | 0.0370 | 0.0392 | 0.606 | 0.660 | 0.435 |
| 8 | 0.0358 | 0.0394 | 0.602 | 0.670 | 0.426 |
| 9 | 0.0344 | 0.0398 | 0.612 | 0.659 | 0.428 |
| 10 | 0.0329 | 0.0401 | 0.607 | 0.665 | 0.418 |
| 11 | 0.0315 | 0.0397 | 0.607 | 0.678 | 0.451 |
| 12 | 0.0303 | 0.0411 | 0.591 | 0.665 | 0.424 |
| 13 | 0.0283 | 0.0414 | 0.598 | 0.668 | 0.407 |
| 14 | 0.0269 | 0.0415 | 0.609 | 0.682 | 0.420 |
| 15 | 0.0255 | 0.0421 | 0.609 | 0.668 | 0.420 |
| 16 | 0.0239 | 0.0428 | 0.593 | 0.672 | 0.422 |
| 17 | 0.0224 | 0.0431 | 0.607 | 0.669 | 0.408 |
| 18 | 0.0212 | 0.0441 | 0.605 | 0.671 | 0.415 |
| 19 | 0.0195 | 0.0448 | 0.604 | 0.681 | 0.429 |
| 20 | 0.0183 | 0.0455 | 0.610 | 0.670 | 0.420 |
| 21 | 0.0175 | 0.0463 | 0.608 | 0.666 | 0.418 |
| 22 | 0.0170 | 0.0473 | 0.602 | 0.668 | 0.424 |
| 23 | 0.0160 | 0.0480 | 0.605 | 0.664 | 0.423 |
| 24 | 0.0152 | 0.0485 | 0.607 | 0.670 | 0.429 |
| 25 | 0.0150 | 0.0485 | 0.607 | 0.667 | 0.417 |
| 26 | 0.0148 | 0.0490 | 0.608 | 0.664 | 0.426 |
| 27 | 0.0146 | 0.0491 | 0.608 | 0.668 | 0.425 |
| 28 | 0.0141 | 0.0491 | 0.604 | 0.669 | 0.420 |
| 29 | 0.0141 | 0.0493 | 0.605 | 0.670 | 0.419 |
| 30 | 0.0137 | 0.0494 | 0.604 | 0.670 | 0.420 |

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
offscreen_head: true
loss:
  kind: bce
  gamma_pos: 0.0
  gamma_neg: 4.0
  clip: 0.05
augment:
  time_mask: 0
  max_mask_frac: 0.1
  token_drop: 0.0
  mixup: 0.4
crossfit:
  folds: 4
  index: 0
  seed: 0
select_metric: map_off
track:
  clips:
  - oRLzsvwP-0I_000030
  extra: 11
```
