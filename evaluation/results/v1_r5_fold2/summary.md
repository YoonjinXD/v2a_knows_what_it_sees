# Stage 1 v1: v1_r5_fold2

Train 9,513 / val 765 clips (cross-fit for v3: 3,143 more train clips, fold 2 of 4, were held out and answered at the end); 32.55M trainable parameters; 12.9 min. Best epoch by val `map_off`.

## Best epoch (val)

| | mAP A | mAP V | mAP off | F1 A | F1 V | F1 off | P off | R off |
|---|---|---|---|---|---|---|---|---|
| v1_r5_fold2 (epoch 16) | 0.595 | 0.659 | 0.454 | 0.590 | 0.569 | 0.436 | 0.406 | 0.469 |
| v0 zero-shot | 0.539 | 0.592 | 0.290 | 0.362 | 0.415 | 0.121 | 0.098 | 0.159 |

| | acc A | acc V | acc off |
|---|---|---|---|
| v1_r5_fold2 (epoch 16) | 0.994 | 0.995 | 0.996 |
| v0 zero-shot | 0.991 | 0.994 | 0.993 |

Off-screen threshold (all classes; best off-screen F1 on val): O = σ(z_off) (the learned off-screen head) ≥ 0.231. Diagnostic head thresholds (best A / V F1): A ≥ -0.35 (p ≥ 0.414), V ≥ -1.12 (p ≥ 0.247). The product rule σ(z_A)·(1−σ(z_V)) on this run's own A and V would get mAP off 0.400, F1 off 0.399. Tuned on val, so the thresholded numbers are a little optimistic.

Off-screen F1 by clip slice:

| | F1 off: voice-over | F1 off: background music | F1 off: static image | F1 off: none of these |
|---|---|---|---|---|
| v1_r5_fold2 (epoch 16) | 0.616 | 0.367 | 0.562 | 0.349 |
| v0 zero-shot | 0.064 | 0.136 | 0.303 | 0.102 |

Per class: `per_class.csv`. Every epoch: `metrics.jsonl`. Val logits: `val_logits.npz`. Figures: `method_b/notebooks/pe-av/02_v1_av_decoders.ipynb`.

## Learning curve (epoch 0 = untrained)

| epoch | train loss | val loss | mAP A | mAP V | mAP off |
|---|---|---|---|---|---|
| 0 | – | 1.6879 | 0.022 | 0.013 | 0.012 |
| 1 | 0.1250 | 0.0532 | 0.325 | 0.441 | 0.269 |
| 2 | 0.0512 | 0.0427 | 0.525 | 0.593 | 0.390 |
| 3 | 0.0453 | 0.0413 | 0.541 | 0.619 | 0.399 |
| 4 | 0.0423 | 0.0401 | 0.581 | 0.651 | 0.404 |
| 5 | 0.0404 | 0.0394 | 0.590 | 0.655 | 0.441 |
| 6 | 0.0387 | 0.0396 | 0.587 | 0.647 | 0.419 |
| 7 | 0.0372 | 0.0400 | 0.596 | 0.662 | 0.432 |
| 8 | 0.0357 | 0.0396 | 0.591 | 0.667 | 0.439 |
| 9 | 0.0342 | 0.0397 | 0.603 | 0.659 | 0.448 |
| 10 | 0.0328 | 0.0407 | 0.587 | 0.659 | 0.440 |
| 11 | 0.0312 | 0.0405 | 0.595 | 0.658 | 0.426 |
| 12 | 0.0298 | 0.0408 | 0.598 | 0.662 | 0.442 |
| 13 | 0.0282 | 0.0416 | 0.589 | 0.665 | 0.440 |
| 14 | 0.0268 | 0.0424 | 0.580 | 0.654 | 0.451 |
| 15 | 0.0251 | 0.0431 | 0.587 | 0.661 | 0.432 |
| 16 | 0.0234 | 0.0436 | 0.595 | 0.659 | 0.454 |
| 17 | 0.0222 | 0.0446 | 0.584 | 0.676 | 0.439 |
| 18 | 0.0208 | 0.0447 | 0.602 | 0.662 | 0.439 |
| 19 | 0.0195 | 0.0465 | 0.582 | 0.661 | 0.439 |
| 20 | 0.0186 | 0.0470 | 0.593 | 0.662 | 0.439 |
| 21 | 0.0176 | 0.0479 | 0.589 | 0.668 | 0.439 |
| 22 | 0.0164 | 0.0482 | 0.592 | 0.662 | 0.445 |
| 23 | 0.0157 | 0.0493 | 0.587 | 0.665 | 0.429 |
| 24 | 0.0153 | 0.0497 | 0.586 | 0.666 | 0.431 |
| 25 | 0.0148 | 0.0501 | 0.586 | 0.666 | 0.431 |
| 26 | 0.0148 | 0.0498 | 0.583 | 0.664 | 0.425 |
| 27 | 0.0144 | 0.0501 | 0.585 | 0.666 | 0.431 |
| 28 | 0.0141 | 0.0504 | 0.585 | 0.662 | 0.423 |
| 29 | 0.0140 | 0.0503 | 0.587 | 0.663 | 0.430 |
| 30 | 0.0140 | 0.0504 | 0.587 | 0.664 | 0.430 |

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
  index: 2
  seed: 0
select_metric: map_off
track:
  clips:
  - oRLzsvwP-0I_000030
  extra: 11
```
