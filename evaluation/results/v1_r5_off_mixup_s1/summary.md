# Stage 1 v1: v1_r5_off_mixup_s1

Train 12,656 / val 765 clips; 32.55M trainable parameters; 14.4 min. Best epoch by val `map_off`.

## Best epoch (val)

| | mAP A | mAP V | mAP off | F1 A | F1 V | F1 off | P off | R off |
|---|---|---|---|---|---|---|---|---|
| v1_r5_off_mixup_s1 (epoch 11) | 0.618 | 0.683 | 0.438 | 0.608 | 0.577 | 0.464 | 0.504 | 0.430 |
| v0 zero-shot | 0.539 | 0.592 | 0.290 | 0.362 | 0.415 | 0.121 | 0.098 | 0.159 |

| | acc A | acc V | acc off |
|---|---|---|---|
| v1_r5_off_mixup_s1 (epoch 11) | 0.994 | 0.996 | 0.997 |
| v0 zero-shot | 0.991 | 0.994 | 0.993 |

Off-screen threshold (all classes; best off-screen F1 on val): O = σ(z_off) (the learned off-screen head) ≥ 0.276. Diagnostic head thresholds (best A / V F1): A ≥ -0.71 (p ≥ 0.33), V ≥ -0.58 (p ≥ 0.359). The product rule σ(z_A)·(1−σ(z_V)) on this run's own A and V would get mAP off 0.390, F1 off 0.418. Tuned on val, so the thresholded numbers are a little optimistic.

Off-screen F1 by clip slice:

| | F1 off: voice-over | F1 off: background music | F1 off: static image | F1 off: none of these |
|---|---|---|---|---|
| v1_r5_off_mixup_s1 (epoch 11) | 0.631 | 0.398 | 0.566 | 0.367 |
| v0 zero-shot | 0.064 | 0.136 | 0.303 | 0.102 |

Per class: `per_class.csv`. Every epoch: `metrics.jsonl`. Val logits: `val_logits.npz`. Figures: `method_b/notebooks/pe-av/02_v1_av_decoders.ipynb`.

## Learning curve (epoch 0 = untrained)

| epoch | train loss | val loss | mAP A | mAP V | mAP off |
|---|---|---|---|---|---|
| 0 | – | 1.4845 | 0.014 | 0.012 | 0.009 |
| 1 | 0.1087 | 0.0497 | 0.420 | 0.516 | 0.321 |
| 2 | 0.0487 | 0.0406 | 0.550 | 0.628 | 0.409 |
| 3 | 0.0440 | 0.0403 | 0.579 | 0.648 | 0.424 |
| 4 | 0.0418 | 0.0389 | 0.594 | 0.665 | 0.430 |
| 5 | 0.0400 | 0.0394 | 0.608 | 0.666 | 0.422 |
| 6 | 0.0391 | 0.0393 | 0.610 | 0.673 | 0.418 |
| 7 | 0.0377 | 0.0392 | 0.613 | 0.682 | 0.412 |
| 8 | 0.0365 | 0.0391 | 0.613 | 0.669 | 0.417 |
| 9 | 0.0352 | 0.0388 | 0.609 | 0.679 | 0.430 |
| 10 | 0.0341 | 0.0386 | 0.618 | 0.682 | 0.427 |
| 11 | 0.0328 | 0.0391 | 0.618 | 0.683 | 0.438 |
| 12 | 0.0315 | 0.0393 | 0.612 | 0.693 | 0.406 |
| 13 | 0.0303 | 0.0396 | 0.621 | 0.684 | 0.413 |
| 14 | 0.0292 | 0.0398 | 0.615 | 0.691 | 0.418 |
| 15 | 0.0274 | 0.0410 | 0.614 | 0.693 | 0.416 |
| 16 | 0.0262 | 0.0412 | 0.623 | 0.685 | 0.417 |
| 17 | 0.0240 | 0.0426 | 0.619 | 0.687 | 0.412 |
| 18 | 0.0227 | 0.0428 | 0.614 | 0.688 | 0.417 |
| 19 | 0.0214 | 0.0439 | 0.607 | 0.687 | 0.410 |
| 20 | 0.0201 | 0.0445 | 0.612 | 0.674 | 0.428 |
| 21 | 0.0189 | 0.0460 | 0.612 | 0.683 | 0.426 |
| 22 | 0.0180 | 0.0469 | 0.611 | 0.684 | 0.415 |
| 23 | 0.0169 | 0.0474 | 0.604 | 0.688 | 0.407 |
| 24 | 0.0166 | 0.0482 | 0.601 | 0.678 | 0.411 |
| 25 | 0.0155 | 0.0490 | 0.607 | 0.686 | 0.404 |
| 26 | 0.0156 | 0.0493 | 0.602 | 0.684 | 0.410 |
| 27 | 0.0155 | 0.0497 | 0.603 | 0.684 | 0.413 |
| 28 | 0.0149 | 0.0497 | 0.602 | 0.682 | 0.410 |
| 29 | 0.0150 | 0.0496 | 0.603 | 0.683 | 0.411 |
| 30 | 0.0145 | 0.0497 | 0.603 | 0.683 | 0.408 |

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
select_metric: map_off
track:
  clips:
  - oRLzsvwP-0I_000030
  extra: 11
```
