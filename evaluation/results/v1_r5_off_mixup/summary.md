# Stage 1 v1: v1_r5_off_mixup

Train 12,656 / val 765 clips; 32.55M trainable parameters; 24.8 min. Best epoch by val `map_off`.

## Best epoch (val)

| | mAP A | mAP V | mAP off | F1 A | F1 V | F1 off | P off | R off |
|---|---|---|---|---|---|---|---|---|
| v1_r5_off_mixup (epoch 8) | 0.610 | 0.680 | 0.446 | 0.595 | 0.580 | 0.457 | 0.440 | 0.475 |
| v0 zero-shot | 0.539 | 0.592 | 0.290 | 0.362 | 0.415 | 0.121 | 0.098 | 0.159 |

| | acc A | acc V | acc off |
|---|---|---|---|
| v1_r5_off_mixup (epoch 8) | 0.994 | 0.996 | 0.997 |
| v0 zero-shot | 0.991 | 0.994 | 0.993 |

Off-screen threshold (all classes; best off-screen F1 on val): O = σ(z_off) (the learned off-screen head) ≥ 0.241. Diagnostic head thresholds (best A / V F1): A ≥ -0.65 (p ≥ 0.342), V ≥ -1.04 (p ≥ 0.261). The product rule σ(z_A)·(1−σ(z_V)) on this run's own A and V would get mAP off 0.410, F1 off 0.406. Tuned on val, so the thresholded numbers are a little optimistic.

Off-screen F1 by clip slice:

| | F1 off: voice-over | F1 off: background music | F1 off: static image | F1 off: none of these |
|---|---|---|---|---|
| v1_r5_off_mixup (epoch 8) | 0.657 | 0.403 | 0.572 | 0.351 |
| v0 zero-shot | 0.064 | 0.136 | 0.303 | 0.102 |

Per class: `per_class.csv`. Every epoch: `metrics.jsonl`. Val logits: `val_logits.npz`. Figures: `method_b/notebooks/pe-av/02_v1_av_decoders.ipynb`.

## Learning curve (epoch 0 = untrained)

| epoch | train loss | val loss | mAP A | mAP V | mAP off |
|---|---|---|---|---|---|
| 0 | – | 1.6879 | 0.022 | 0.013 | 0.012 |
| 1 | 0.1145 | 0.0486 | 0.403 | 0.544 | 0.303 |
| 2 | 0.0487 | 0.0412 | 0.544 | 0.627 | 0.398 |
| 3 | 0.0441 | 0.0401 | 0.581 | 0.650 | 0.428 |
| 4 | 0.0419 | 0.0395 | 0.601 | 0.660 | 0.422 |
| 5 | 0.0400 | 0.0384 | 0.609 | 0.670 | 0.441 |
| 6 | 0.0387 | 0.0383 | 0.608 | 0.667 | 0.436 |
| 7 | 0.0377 | 0.0387 | 0.608 | 0.679 | 0.423 |
| 8 | 0.0366 | 0.0389 | 0.610 | 0.680 | 0.446 |
| 9 | 0.0352 | 0.0385 | 0.620 | 0.693 | 0.438 |
| 10 | 0.0338 | 0.0387 | 0.605 | 0.693 | 0.435 |
| 11 | 0.0328 | 0.0395 | 0.601 | 0.682 | 0.429 |
| 12 | 0.0314 | 0.0391 | 0.615 | 0.692 | 0.438 |
| 13 | 0.0298 | 0.0394 | 0.606 | 0.684 | 0.432 |
| 14 | 0.0287 | 0.0404 | 0.612 | 0.695 | 0.426 |
| 15 | 0.0272 | 0.0419 | 0.602 | 0.682 | 0.408 |
| 16 | 0.0255 | 0.0428 | 0.604 | 0.677 | 0.417 |
| 17 | 0.0241 | 0.0443 | 0.608 | 0.682 | 0.408 |
| 18 | 0.0227 | 0.0440 | 0.591 | 0.680 | 0.404 |
| 19 | 0.0211 | 0.0454 | 0.603 | 0.682 | 0.420 |
| 20 | 0.0200 | 0.0457 | 0.599 | 0.680 | 0.405 |
| 21 | 0.0187 | 0.0465 | 0.601 | 0.680 | 0.417 |
| 22 | 0.0177 | 0.0473 | 0.597 | 0.681 | 0.417 |
| 23 | 0.0170 | 0.0486 | 0.594 | 0.680 | 0.414 |
| 24 | 0.0162 | 0.0492 | 0.597 | 0.680 | 0.406 |
| 25 | 0.0158 | 0.0496 | 0.600 | 0.685 | 0.414 |
| 26 | 0.0155 | 0.0501 | 0.599 | 0.682 | 0.414 |
| 27 | 0.0151 | 0.0498 | 0.598 | 0.682 | 0.408 |
| 28 | 0.0151 | 0.0499 | 0.598 | 0.682 | 0.407 |
| 29 | 0.0146 | 0.0502 | 0.596 | 0.682 | 0.407 |
| 30 | 0.0146 | 0.0504 | 0.596 | 0.683 | 0.407 |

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
select_metric: map_off
track:
  clips:
  - oRLzsvwP-0I_000030
  extra: 11
```
