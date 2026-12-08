# Stage 1 v1: v1_r4_off

Train 12,656 / val 765 clips; 32.55M trainable parameters; 15.2 min. Best epoch by val `map_off`.

## Best epoch (val)

| | mAP A | mAP V | mAP off | F1 A | F1 V | F1 off | P off | R off |
|---|---|---|---|---|---|---|---|---|
| v1_r4_off (epoch 7) | 0.604 | 0.663 | 0.430 | 0.589 | 0.576 | 0.460 | 0.439 | 0.483 |
| v0 zero-shot | 0.539 | 0.592 | 0.290 | 0.362 | 0.415 | 0.121 | 0.098 | 0.159 |

| | acc A | acc V | acc off |
|---|---|---|---|
| v1_r4_off (epoch 7) | 0.994 | 0.996 | 0.996 |
| v0 zero-shot | 0.991 | 0.994 | 0.993 |

Off-screen threshold (all classes; best off-screen F1 on val): O = σ(z_off) (the learned off-screen head) ≥ 0.328. Diagnostic head thresholds (best A / V F1): A ≥ -0.82 (p ≥ 0.305), V ≥ -1.00 (p ≥ 0.269). The product rule σ(z_A)·(1−σ(z_V)) on this run's own A and V would get mAP off 0.375, F1 off 0.413. Tuned on val, so the thresholded numbers are a little optimistic.

Off-screen F1 by clip slice:

| | F1 off: voice-over | F1 off: background music | F1 off: static image | F1 off: none of these |
|---|---|---|---|---|
| v1_r4_off (epoch 7) | 0.640 | 0.386 | 0.563 | 0.360 |
| v0 zero-shot | 0.064 | 0.136 | 0.303 | 0.102 |

Per class: `per_class.csv`. Every epoch: `metrics.jsonl`. Val logits: `val_logits.npz`. Figures: `method_b/notebooks/pe-av/02_v1_av_decoders.ipynb`.

## Learning curve (epoch 0 = untrained)

| epoch | train loss | val loss | mAP A | mAP V | mAP off |
|---|---|---|---|---|---|
| 0 | – | 1.6879 | 0.022 | 0.013 | 0.012 |
| 1 | 0.1119 | 0.0483 | 0.422 | 0.554 | 0.315 |
| 2 | 0.0436 | 0.0408 | 0.541 | 0.622 | 0.403 |
| 3 | 0.0384 | 0.0404 | 0.582 | 0.642 | 0.413 |
| 4 | 0.0359 | 0.0402 | 0.586 | 0.660 | 0.417 |
| 5 | 0.0338 | 0.0402 | 0.586 | 0.664 | 0.409 |
| 6 | 0.0321 | 0.0398 | 0.589 | 0.668 | 0.413 |
| 7 | 0.0304 | 0.0401 | 0.604 | 0.663 | 0.430 |
| 8 | 0.0288 | 0.0411 | 0.589 | 0.680 | 0.424 |
| 9 | 0.0271 | 0.0417 | 0.603 | 0.679 | 0.429 |
| 10 | 0.0253 | 0.0430 | 0.589 | 0.676 | 0.421 |
| 11 | 0.0235 | 0.0433 | 0.595 | 0.667 | 0.414 |
| 12 | 0.0214 | 0.0454 | 0.583 | 0.668 | 0.395 |
| 13 | 0.0192 | 0.0474 | 0.579 | 0.659 | 0.396 |
| 14 | 0.0172 | 0.0496 | 0.578 | 0.661 | 0.401 |
| 15 | 0.0150 | 0.0513 | 0.574 | 0.660 | 0.391 |
| 16 | 0.0129 | 0.0541 | 0.566 | 0.667 | 0.391 |
| 17 | 0.0106 | 0.0573 | 0.571 | 0.658 | 0.388 |
| 18 | 0.0088 | 0.0605 | 0.564 | 0.656 | 0.390 |
| 19 | 0.0072 | 0.0642 | 0.562 | 0.657 | 0.399 |
| 20 | 0.0058 | 0.0646 | 0.570 | 0.654 | 0.394 |
| 21 | 0.0047 | 0.0698 | 0.563 | 0.654 | 0.385 |
| 22 | 0.0037 | 0.0711 | 0.569 | 0.653 | 0.397 |
| 23 | 0.0030 | 0.0752 | 0.566 | 0.648 | 0.381 |
| 24 | 0.0026 | 0.0770 | 0.565 | 0.653 | 0.379 |
| 25 | 0.0021 | 0.0782 | 0.567 | 0.655 | 0.397 |
| 26 | 0.0019 | 0.0794 | 0.564 | 0.662 | 0.394 |
| 27 | 0.0017 | 0.0796 | 0.564 | 0.658 | 0.382 |
| 28 | 0.0016 | 0.0806 | 0.565 | 0.656 | 0.389 |
| 29 | 0.0015 | 0.0806 | 0.561 | 0.656 | 0.386 |
| 30 | 0.0015 | 0.0807 | 0.562 | 0.656 | 0.386 |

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
  mixup: 0.0
select_metric: map_off
track:
  clips:
  - oRLzsvwP-0I_000030
  extra: 11
```
