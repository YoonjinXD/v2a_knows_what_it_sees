# Stage 1 v1: v1_r5_fold1

Train 9,494 / val 765 clips (cross-fit for v3: 3,162 more train clips, fold 1 of 4, were held out and answered at the end); 32.55M trainable parameters; 12.9 min. Best epoch by val `map_off`.

## Best epoch (val)

| | mAP A | mAP V | mAP off | F1 A | F1 V | F1 off | P off | R off |
|---|---|---|---|---|---|---|---|---|
| v1_r5_fold1 (epoch 8) | 0.603 | 0.667 | 0.431 | 0.582 | 0.581 | 0.464 | 0.462 | 0.466 |
| v0 zero-shot | 0.539 | 0.592 | 0.290 | 0.362 | 0.415 | 0.121 | 0.098 | 0.159 |

| | acc A | acc V | acc off |
|---|---|---|---|
| v1_r5_fold1 (epoch 8) | 0.994 | 0.996 | 0.997 |
| v0 zero-shot | 0.991 | 0.994 | 0.993 |

Off-screen threshold (all classes; best off-screen F1 on val): O = σ(z_off) (the learned off-screen head) ≥ 0.211. Diagnostic head thresholds (best A / V F1): A ≥ -0.93 (p ≥ 0.283), V ≥ -0.78 (p ≥ 0.315). The product rule σ(z_A)·(1−σ(z_V)) on this run's own A and V would get mAP off 0.384, F1 off 0.397. Tuned on val, so the thresholded numbers are a little optimistic.

Off-screen F1 by clip slice:

| | F1 off: voice-over | F1 off: background music | F1 off: static image | F1 off: none of these |
|---|---|---|---|---|
| v1_r5_fold1 (epoch 8) | 0.643 | 0.400 | 0.543 | 0.369 |
| v0 zero-shot | 0.064 | 0.136 | 0.303 | 0.102 |

Per class: `per_class.csv`. Every epoch: `metrics.jsonl`. Val logits: `val_logits.npz`. Figures: `method_b/notebooks/pe-av/02_v1_av_decoders.ipynb`.

## Learning curve (epoch 0 = untrained)

| epoch | train loss | val loss | mAP A | mAP V | mAP off |
|---|---|---|---|---|---|
| 0 | – | 1.6879 | 0.022 | 0.013 | 0.012 |
| 1 | 0.1255 | 0.0548 | 0.313 | 0.443 | 0.279 |
| 2 | 0.0519 | 0.0425 | 0.507 | 0.626 | 0.386 |
| 3 | 0.0454 | 0.0415 | 0.566 | 0.627 | 0.403 |
| 4 | 0.0426 | 0.0405 | 0.584 | 0.639 | 0.416 |
| 5 | 0.0406 | 0.0401 | 0.606 | 0.656 | 0.430 |
| 6 | 0.0391 | 0.0395 | 0.595 | 0.662 | 0.416 |
| 7 | 0.0375 | 0.0391 | 0.606 | 0.657 | 0.428 |
| 8 | 0.0361 | 0.0397 | 0.603 | 0.667 | 0.431 |
| 9 | 0.0344 | 0.0409 | 0.593 | 0.665 | 0.413 |
| 10 | 0.0329 | 0.0405 | 0.610 | 0.656 | 0.416 |
| 11 | 0.0316 | 0.0406 | 0.593 | 0.657 | 0.424 |
| 12 | 0.0301 | 0.0409 | 0.607 | 0.658 | 0.400 |
| 13 | 0.0288 | 0.0411 | 0.600 | 0.664 | 0.421 |
| 14 | 0.0274 | 0.0427 | 0.589 | 0.658 | 0.417 |
| 15 | 0.0256 | 0.0427 | 0.599 | 0.658 | 0.413 |
| 16 | 0.0242 | 0.0437 | 0.598 | 0.660 | 0.409 |
| 17 | 0.0226 | 0.0442 | 0.593 | 0.661 | 0.410 |
| 18 | 0.0209 | 0.0453 | 0.594 | 0.663 | 0.401 |
| 19 | 0.0196 | 0.0459 | 0.589 | 0.664 | 0.424 |
| 20 | 0.0188 | 0.0475 | 0.598 | 0.656 | 0.413 |
| 21 | 0.0179 | 0.0483 | 0.595 | 0.665 | 0.407 |
| 22 | 0.0169 | 0.0491 | 0.590 | 0.647 | 0.402 |
| 23 | 0.0163 | 0.0500 | 0.588 | 0.650 | 0.402 |
| 24 | 0.0158 | 0.0499 | 0.584 | 0.652 | 0.406 |
| 25 | 0.0148 | 0.0503 | 0.591 | 0.650 | 0.395 |
| 26 | 0.0150 | 0.0509 | 0.588 | 0.653 | 0.394 |
| 27 | 0.0149 | 0.0513 | 0.585 | 0.648 | 0.394 |
| 28 | 0.0141 | 0.0510 | 0.587 | 0.646 | 0.394 |
| 29 | 0.0142 | 0.0513 | 0.587 | 0.649 | 0.394 |
| 30 | 0.0142 | 0.0512 | 0.587 | 0.648 | 0.394 |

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
  index: 1
  seed: 0
select_metric: map_off
track:
  clips:
  - oRLzsvwP-0I_000030
  extra: 11
```
