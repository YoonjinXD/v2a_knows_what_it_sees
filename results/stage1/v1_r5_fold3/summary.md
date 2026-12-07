# Stage 1 v1: v1_r5_fold3

Train 9,493 / val 765 clips (cross-fit for v3: 3,163 more train clips, fold 3 of 4, were held out and answered at the end); 32.55M trainable parameters; 15.5 min. Best epoch by val `map_off`.

## Best epoch (val)

| | mAP A | mAP V | mAP off | F1 A | F1 V | F1 off | P off | R off |
|---|---|---|---|---|---|---|---|---|
| v1_r5_fold3 (epoch 19) | 0.596 | 0.664 | 0.443 | 0.597 | 0.568 | 0.448 | 0.455 | 0.442 |
| v0 zero-shot | 0.539 | 0.592 | 0.290 | 0.362 | 0.415 | 0.121 | 0.098 | 0.159 |

| | acc A | acc V | acc off |
|---|---|---|---|
| v1_r5_fold3 (epoch 19) | 0.994 | 0.996 | 0.997 |
| v0 zero-shot | 0.991 | 0.994 | 0.993 |

Off-screen threshold (all classes; best off-screen F1 on val): O = σ(z_off) (the learned off-screen head) ≥ 0.33. Diagnostic head thresholds (best A / V F1): A ≥ -1.03 (p ≥ 0.263), V ≥ -1.06 (p ≥ 0.257). The product rule σ(z_A)·(1−σ(z_V)) on this run's own A and V would get mAP off 0.396, F1 off 0.400. Tuned on val, so the thresholded numbers are a little optimistic.

Off-screen F1 by clip slice:

| | F1 off: voice-over | F1 off: background music | F1 off: static image | F1 off: none of these |
|---|---|---|---|---|
| v1_r5_fold3 (epoch 19) | 0.611 | 0.352 | 0.553 | 0.358 |
| v0 zero-shot | 0.064 | 0.136 | 0.303 | 0.102 |

Per class: `per_class.csv`. Every epoch: `metrics.jsonl`. Val logits: `val_logits.npz`. Figures: `notebooks/03_v1_av_decoders.ipynb`.

## Learning curve (epoch 0 = untrained)

| epoch | train loss | val loss | mAP A | mAP V | mAP off |
|---|---|---|---|---|---|
| 0 | – | 1.6879 | 0.022 | 0.013 | 0.012 |
| 1 | 0.1249 | 0.0536 | 0.341 | 0.463 | 0.268 |
| 2 | 0.0515 | 0.0445 | 0.523 | 0.599 | 0.379 |
| 3 | 0.0454 | 0.0414 | 0.562 | 0.639 | 0.426 |
| 4 | 0.0423 | 0.0402 | 0.580 | 0.642 | 0.428 |
| 5 | 0.0408 | 0.0394 | 0.599 | 0.656 | 0.426 |
| 6 | 0.0387 | 0.0393 | 0.592 | 0.665 | 0.442 |
| 7 | 0.0375 | 0.0403 | 0.601 | 0.661 | 0.442 |
| 8 | 0.0360 | 0.0412 | 0.602 | 0.672 | 0.424 |
| 9 | 0.0349 | 0.0398 | 0.592 | 0.679 | 0.425 |
| 10 | 0.0334 | 0.0403 | 0.590 | 0.667 | 0.440 |
| 11 | 0.0321 | 0.0403 | 0.607 | 0.665 | 0.427 |
| 12 | 0.0302 | 0.0409 | 0.603 | 0.673 | 0.411 |
| 13 | 0.0289 | 0.0413 | 0.606 | 0.668 | 0.426 |
| 14 | 0.0274 | 0.0417 | 0.601 | 0.669 | 0.420 |
| 15 | 0.0258 | 0.0424 | 0.606 | 0.663 | 0.432 |
| 16 | 0.0240 | 0.0435 | 0.608 | 0.664 | 0.426 |
| 17 | 0.0226 | 0.0441 | 0.597 | 0.670 | 0.423 |
| 18 | 0.0213 | 0.0443 | 0.601 | 0.669 | 0.425 |
| 19 | 0.0200 | 0.0455 | 0.596 | 0.664 | 0.443 |
| 20 | 0.0194 | 0.0453 | 0.607 | 0.680 | 0.430 |
| 21 | 0.0179 | 0.0468 | 0.597 | 0.664 | 0.438 |
| 22 | 0.0173 | 0.0477 | 0.604 | 0.668 | 0.417 |
| 23 | 0.0162 | 0.0485 | 0.604 | 0.665 | 0.424 |
| 24 | 0.0156 | 0.0491 | 0.599 | 0.658 | 0.422 |
| 25 | 0.0151 | 0.0497 | 0.601 | 0.660 | 0.422 |
| 26 | 0.0147 | 0.0501 | 0.598 | 0.662 | 0.424 |
| 27 | 0.0148 | 0.0499 | 0.602 | 0.653 | 0.415 |
| 28 | 0.0144 | 0.0501 | 0.600 | 0.652 | 0.423 |
| 29 | 0.0143 | 0.0500 | 0.601 | 0.652 | 0.423 |
| 30 | 0.0144 | 0.0500 | 0.601 | 0.652 | 0.423 |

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
  index: 3
  seed: 0
select_metric: map_off
track:
  clips:
  - oRLzsvwP-0I_000030
  extra: 11
```
