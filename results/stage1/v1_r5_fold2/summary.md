# Stage 1 v1: v1_r5_fold2

Train 9,529 / val 765 clips (cross-fit for v3: 3,127 more train clips, fold 2 of 4, were held out and answered at the end); 32.55M trainable parameters; 15.0 min. Best epoch by val `map_off`.

## Best epoch (val)

| | mAP A | mAP V | mAP off | F1 A | F1 V | F1 off | P off | R off |
|---|---|---|---|---|---|---|---|---|
| v1_r5_fold2 (epoch 11) | 0.598 | 0.671 | 0.430 | 0.589 | 0.573 | 0.446 | 0.412 | 0.486 |
| v0 zero-shot | 0.539 | 0.592 | 0.290 | 0.362 | 0.415 | 0.121 | 0.098 | 0.159 |

| | acc A | acc V | acc off |
|---|---|---|---|
| v1_r5_fold2 (epoch 11) | 0.994 | 0.996 | 0.996 |
| v0 zero-shot | 0.991 | 0.994 | 0.993 |

Off-screen threshold (all classes; best off-screen F1 on val): O = σ(z_off) (the learned off-screen head) ≥ 0.172. Diagnostic head thresholds (best A / V F1): A ≥ -1.27 (p ≥ 0.22), V ≥ -0.77 (p ≥ 0.316). The product rule σ(z_A)·(1−σ(z_V)) on this run's own A and V would get mAP off 0.380, F1 off 0.406. Tuned on val, so the thresholded numbers are a little optimistic.

Off-screen F1 by clip slice:

| | F1 off: voice-over | F1 off: background music | F1 off: static image | F1 off: none of these |
|---|---|---|---|---|
| v1_r5_fold2 (epoch 11) | 0.623 | 0.362 | 0.536 | 0.362 |
| v0 zero-shot | 0.064 | 0.136 | 0.303 | 0.102 |

Per class: `per_class.csv`. Every epoch: `metrics.jsonl`. Val logits: `val_logits.npz`. Figures: `notebooks/03_v1_av_decoders.ipynb`.

## Learning curve (epoch 0 = untrained)

| epoch | train loss | val loss | mAP A | mAP V | mAP off |
|---|---|---|---|---|---|
| 0 | – | 1.6879 | 0.022 | 0.013 | 0.012 |
| 1 | 0.1245 | 0.0534 | 0.329 | 0.443 | 0.278 |
| 2 | 0.0512 | 0.0431 | 0.521 | 0.614 | 0.392 |
| 3 | 0.0453 | 0.0408 | 0.567 | 0.643 | 0.409 |
| 4 | 0.0423 | 0.0405 | 0.571 | 0.647 | 0.401 |
| 5 | 0.0401 | 0.0402 | 0.585 | 0.660 | 0.423 |
| 6 | 0.0382 | 0.0391 | 0.594 | 0.668 | 0.428 |
| 7 | 0.0371 | 0.0401 | 0.595 | 0.658 | 0.416 |
| 8 | 0.0357 | 0.0394 | 0.599 | 0.672 | 0.425 |
| 9 | 0.0343 | 0.0403 | 0.594 | 0.668 | 0.418 |
| 10 | 0.0327 | 0.0399 | 0.603 | 0.672 | 0.421 |
| 11 | 0.0315 | 0.0407 | 0.598 | 0.671 | 0.430 |
| 12 | 0.0300 | 0.0406 | 0.596 | 0.675 | 0.409 |
| 13 | 0.0284 | 0.0415 | 0.597 | 0.660 | 0.416 |
| 14 | 0.0271 | 0.0416 | 0.602 | 0.678 | 0.426 |
| 15 | 0.0253 | 0.0423 | 0.584 | 0.670 | 0.414 |
| 16 | 0.0239 | 0.0429 | 0.583 | 0.663 | 0.390 |
| 17 | 0.0222 | 0.0442 | 0.589 | 0.672 | 0.408 |
| 18 | 0.0211 | 0.0453 | 0.589 | 0.668 | 0.422 |
| 19 | 0.0196 | 0.0463 | 0.590 | 0.678 | 0.411 |
| 20 | 0.0186 | 0.0476 | 0.588 | 0.678 | 0.418 |
| 21 | 0.0179 | 0.0476 | 0.590 | 0.665 | 0.417 |
| 22 | 0.0166 | 0.0482 | 0.585 | 0.670 | 0.408 |
| 23 | 0.0159 | 0.0479 | 0.586 | 0.676 | 0.403 |
| 24 | 0.0152 | 0.0494 | 0.588 | 0.669 | 0.406 |
| 25 | 0.0150 | 0.0499 | 0.587 | 0.672 | 0.405 |
| 26 | 0.0146 | 0.0507 | 0.586 | 0.672 | 0.409 |
| 27 | 0.0149 | 0.0508 | 0.586 | 0.670 | 0.402 |
| 28 | 0.0140 | 0.0506 | 0.585 | 0.670 | 0.410 |
| 29 | 0.0140 | 0.0508 | 0.586 | 0.669 | 0.407 |
| 30 | 0.0141 | 0.0507 | 0.585 | 0.670 | 0.405 |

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
