# Stage 1 v1: v1_r5_fold0

Train 9,486 / val 765 clips (cross-fit for v3: 3,170 more train clips, fold 0 of 4, were held out and answered at the end); 32.55M trainable parameters; 12.3 min. Best epoch by val `map_off`.

## Best epoch (val)

| | mAP A | mAP V | mAP off | F1 A | F1 V | F1 off | P off | R off |
|---|---|---|---|---|---|---|---|---|
| v1_r5_fold0 (epoch 11) | 0.598 | 0.670 | 0.448 | 0.594 | 0.580 | 0.454 | 0.466 | 0.443 |
| v0 zero-shot | 0.539 | 0.592 | 0.290 | 0.362 | 0.415 | 0.121 | 0.098 | 0.159 |

| | acc A | acc V | acc off |
|---|---|---|---|
| v1_r5_fold0 (epoch 11) | 0.994 | 0.996 | 0.997 |
| v0 zero-shot | 0.991 | 0.994 | 0.993 |

Off-screen threshold (all classes; best off-screen F1 on val): O = σ(z_off) (the learned off-screen head) ≥ 0.339. Diagnostic head thresholds (best A / V F1): A ≥ -0.37 (p ≥ 0.409), V ≥ -0.51 (p ≥ 0.376). The product rule σ(z_A)·(1−σ(z_V)) on this run's own A and V would get mAP off 0.390, F1 off 0.426. Tuned on val, so the thresholded numbers are a little optimistic.

Off-screen F1 by clip slice:

| | F1 off: voice-over | F1 off: background music | F1 off: static image | F1 off: none of these |
|---|---|---|---|---|
| v1_r5_fold0 (epoch 11) | 0.634 | 0.393 | 0.583 | 0.346 |
| v0 zero-shot | 0.064 | 0.136 | 0.303 | 0.102 |

Per class: `per_class.csv`. Every epoch: `metrics.jsonl`. Val logits: `val_logits.npz`. Figures: `notebooks/03_v1_av_decoders.ipynb`.

## Learning curve (epoch 0 = untrained)

| epoch | train loss | val loss | mAP A | mAP V | mAP off |
|---|---|---|---|---|---|
| 0 | – | 1.6879 | 0.022 | 0.013 | 0.012 |
| 1 | 0.1252 | 0.0542 | 0.349 | 0.451 | 0.296 |
| 2 | 0.0514 | 0.0424 | 0.520 | 0.603 | 0.390 |
| 3 | 0.0452 | 0.0409 | 0.560 | 0.630 | 0.422 |
| 4 | 0.0426 | 0.0407 | 0.587 | 0.663 | 0.427 |
| 5 | 0.0403 | 0.0391 | 0.590 | 0.658 | 0.419 |
| 6 | 0.0390 | 0.0391 | 0.592 | 0.666 | 0.426 |
| 7 | 0.0373 | 0.0396 | 0.589 | 0.665 | 0.426 |
| 8 | 0.0359 | 0.0395 | 0.597 | 0.659 | 0.411 |
| 9 | 0.0342 | 0.0401 | 0.603 | 0.673 | 0.429 |
| 10 | 0.0332 | 0.0412 | 0.596 | 0.668 | 0.415 |
| 11 | 0.0317 | 0.0403 | 0.598 | 0.670 | 0.448 |
| 12 | 0.0304 | 0.0405 | 0.586 | 0.669 | 0.414 |
| 13 | 0.0286 | 0.0410 | 0.597 | 0.665 | 0.428 |
| 14 | 0.0271 | 0.0420 | 0.604 | 0.667 | 0.431 |
| 15 | 0.0255 | 0.0423 | 0.595 | 0.672 | 0.437 |
| 16 | 0.0240 | 0.0438 | 0.589 | 0.666 | 0.435 |
| 17 | 0.0222 | 0.0442 | 0.601 | 0.657 | 0.425 |
| 18 | 0.0214 | 0.0449 | 0.595 | 0.668 | 0.446 |
| 19 | 0.0198 | 0.0461 | 0.590 | 0.668 | 0.407 |
| 20 | 0.0188 | 0.0473 | 0.589 | 0.657 | 0.423 |
| 21 | 0.0176 | 0.0473 | 0.598 | 0.665 | 0.424 |
| 22 | 0.0169 | 0.0486 | 0.592 | 0.666 | 0.411 |
| 23 | 0.0160 | 0.0489 | 0.602 | 0.667 | 0.423 |
| 24 | 0.0155 | 0.0499 | 0.592 | 0.664 | 0.422 |
| 25 | 0.0153 | 0.0496 | 0.593 | 0.666 | 0.426 |
| 26 | 0.0150 | 0.0498 | 0.589 | 0.664 | 0.422 |
| 27 | 0.0144 | 0.0506 | 0.585 | 0.664 | 0.422 |
| 28 | 0.0145 | 0.0506 | 0.587 | 0.666 | 0.420 |
| 29 | 0.0142 | 0.0505 | 0.585 | 0.663 | 0.418 |
| 30 | 0.0140 | 0.0506 | 0.586 | 0.663 | 0.418 |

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
