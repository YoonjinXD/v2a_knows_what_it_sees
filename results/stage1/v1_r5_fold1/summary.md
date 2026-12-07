# Stage 1 v1: v1_r5_fold1

Train 9,504 / val 765 clips (cross-fit for v3: 3,152 more train clips, fold 1 of 4, were held out and answered at the end); 32.55M trainable parameters; 14.0 min. Best epoch by val `map_off`.

## Best epoch (val)

| | mAP A | mAP V | mAP off | F1 A | F1 V | F1 off | P off | R off |
|---|---|---|---|---|---|---|---|---|
| v1_r5_fold1 (epoch 11) | 0.606 | 0.664 | 0.431 | 0.596 | 0.572 | 0.453 | 0.452 | 0.454 |
| v0 zero-shot | 0.539 | 0.592 | 0.290 | 0.362 | 0.415 | 0.121 | 0.098 | 0.159 |

| | acc A | acc V | acc off |
|---|---|---|---|
| v1_r5_fold1 (epoch 11) | 0.994 | 0.996 | 0.997 |
| v0 zero-shot | 0.991 | 0.994 | 0.993 |

Off-screen threshold (all classes; best off-screen F1 on val): O = σ(z_off) (the learned off-screen head) ≥ 0.323. Diagnostic head thresholds (best A / V F1): A ≥ -0.67 (p ≥ 0.339), V ≥ -0.45 (p ≥ 0.389). The product rule σ(z_A)·(1−σ(z_V)) on this run's own A and V would get mAP off 0.373, F1 off 0.397. Tuned on val, so the thresholded numbers are a little optimistic.

Off-screen F1 by clip slice:

| | F1 off: voice-over | F1 off: background music | F1 off: static image | F1 off: none of these |
|---|---|---|---|---|
| v1_r5_fold1 (epoch 11) | 0.651 | 0.392 | 0.529 | 0.349 |
| v0 zero-shot | 0.064 | 0.136 | 0.303 | 0.102 |

Per class: `per_class.csv`. Every epoch: `metrics.jsonl`. Val logits: `val_logits.npz`. Figures: `notebooks/03_v1_av_decoders.ipynb`.

## Learning curve (epoch 0 = untrained)

| epoch | train loss | val loss | mAP A | mAP V | mAP off |
|---|---|---|---|---|---|
| 0 | – | 1.6879 | 0.022 | 0.013 | 0.012 |
| 1 | 0.1251 | 0.0536 | 0.322 | 0.446 | 0.282 |
| 2 | 0.0514 | 0.0425 | 0.516 | 0.613 | 0.370 |
| 3 | 0.0455 | 0.0408 | 0.534 | 0.630 | 0.399 |
| 4 | 0.0424 | 0.0408 | 0.569 | 0.636 | 0.420 |
| 5 | 0.0405 | 0.0400 | 0.586 | 0.651 | 0.425 |
| 6 | 0.0387 | 0.0396 | 0.572 | 0.663 | 0.413 |
| 7 | 0.0374 | 0.0399 | 0.593 | 0.658 | 0.430 |
| 8 | 0.0361 | 0.0399 | 0.602 | 0.663 | 0.405 |
| 9 | 0.0344 | 0.0394 | 0.609 | 0.662 | 0.430 |
| 10 | 0.0329 | 0.0401 | 0.587 | 0.671 | 0.417 |
| 11 | 0.0317 | 0.0402 | 0.606 | 0.664 | 0.431 |
| 12 | 0.0301 | 0.0408 | 0.603 | 0.684 | 0.421 |
| 13 | 0.0285 | 0.0410 | 0.600 | 0.663 | 0.425 |
| 14 | 0.0272 | 0.0420 | 0.584 | 0.684 | 0.414 |
| 15 | 0.0255 | 0.0428 | 0.589 | 0.667 | 0.402 |
| 16 | 0.0240 | 0.0434 | 0.593 | 0.681 | 0.421 |
| 17 | 0.0226 | 0.0442 | 0.587 | 0.671 | 0.416 |
| 18 | 0.0209 | 0.0447 | 0.593 | 0.677 | 0.404 |
| 19 | 0.0192 | 0.0459 | 0.592 | 0.672 | 0.403 |
| 20 | 0.0185 | 0.0467 | 0.595 | 0.671 | 0.415 |
| 21 | 0.0177 | 0.0478 | 0.585 | 0.659 | 0.397 |
| 22 | 0.0167 | 0.0492 | 0.588 | 0.665 | 0.399 |
| 23 | 0.0159 | 0.0487 | 0.577 | 0.667 | 0.408 |
| 24 | 0.0153 | 0.0490 | 0.580 | 0.665 | 0.403 |
| 25 | 0.0153 | 0.0502 | 0.582 | 0.663 | 0.398 |
| 26 | 0.0148 | 0.0501 | 0.581 | 0.665 | 0.403 |
| 27 | 0.0147 | 0.0501 | 0.582 | 0.661 | 0.408 |
| 28 | 0.0146 | 0.0503 | 0.583 | 0.660 | 0.402 |
| 29 | 0.0140 | 0.0503 | 0.583 | 0.658 | 0.401 |
| 30 | 0.0138 | 0.0503 | 0.584 | 0.660 | 0.399 |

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
