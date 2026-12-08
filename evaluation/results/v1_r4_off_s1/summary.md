# Stage 1 v1: v1_r4_off_s1

Train 12,656 / val 765 clips; 32.55M trainable parameters; 15.1 min. Best epoch by val `map_off`.

## Best epoch (val)

| | mAP A | mAP V | mAP off | F1 A | F1 V | F1 off | P off | R off |
|---|---|---|---|---|---|---|---|---|
| v1_r4_off_s1 (epoch 9) | 0.589 | 0.666 | 0.429 | 0.573 | 0.586 | 0.444 | 0.546 | 0.373 |
| v0 zero-shot | 0.539 | 0.592 | 0.290 | 0.362 | 0.415 | 0.121 | 0.098 | 0.159 |

| | acc A | acc V | acc off |
|---|---|---|---|
| v1_r4_off_s1 (epoch 9) | 0.994 | 0.996 | 0.997 |
| v0 zero-shot | 0.991 | 0.994 | 0.993 |

Off-screen threshold (all classes; best off-screen F1 on val): O = σ(z_off) (the learned off-screen head) ≥ 0.456. Diagnostic head thresholds (best A / V F1): A ≥ -0.36 (p ≥ 0.41), V ≥ -0.20 (p ≥ 0.451). The product rule σ(z_A)·(1−σ(z_V)) on this run's own A and V would get mAP off 0.378, F1 off 0.402. Tuned on val, so the thresholded numbers are a little optimistic.

Off-screen F1 by clip slice:

| | F1 off: voice-over | F1 off: background music | F1 off: static image | F1 off: none of these |
|---|---|---|---|---|
| v1_r4_off_s1 (epoch 9) | 0.635 | 0.394 | 0.482 | 0.345 |
| v0 zero-shot | 0.064 | 0.136 | 0.303 | 0.102 |

Per class: `per_class.csv`. Every epoch: `metrics.jsonl`. Val logits: `val_logits.npz`. Figures: `method_b/notebooks/pe-av/02_v1_av_decoders.ipynb`.

## Learning curve (epoch 0 = untrained)

| epoch | train loss | val loss | mAP A | mAP V | mAP off |
|---|---|---|---|---|---|
| 0 | – | 1.4845 | 0.014 | 0.012 | 0.009 |
| 1 | 0.1061 | 0.0496 | 0.428 | 0.522 | 0.326 |
| 2 | 0.0437 | 0.0406 | 0.553 | 0.619 | 0.402 |
| 3 | 0.0385 | 0.0403 | 0.585 | 0.650 | 0.422 |
| 4 | 0.0359 | 0.0393 | 0.593 | 0.650 | 0.418 |
| 5 | 0.0337 | 0.0396 | 0.605 | 0.660 | 0.411 |
| 6 | 0.0322 | 0.0402 | 0.605 | 0.670 | 0.413 |
| 7 | 0.0304 | 0.0409 | 0.588 | 0.674 | 0.392 |
| 8 | 0.0287 | 0.0410 | 0.602 | 0.663 | 0.418 |
| 9 | 0.0272 | 0.0425 | 0.589 | 0.666 | 0.429 |
| 10 | 0.0255 | 0.0427 | 0.594 | 0.667 | 0.417 |
| 11 | 0.0236 | 0.0446 | 0.572 | 0.662 | 0.406 |
| 12 | 0.0217 | 0.0450 | 0.576 | 0.666 | 0.402 |
| 13 | 0.0196 | 0.0470 | 0.590 | 0.670 | 0.396 |
| 14 | 0.0176 | 0.0487 | 0.584 | 0.651 | 0.388 |
| 15 | 0.0152 | 0.0505 | 0.572 | 0.660 | 0.401 |
| 16 | 0.0132 | 0.0535 | 0.574 | 0.661 | 0.398 |
| 17 | 0.0111 | 0.0566 | 0.569 | 0.660 | 0.399 |
| 18 | 0.0092 | 0.0593 | 0.560 | 0.660 | 0.397 |
| 19 | 0.0075 | 0.0622 | 0.566 | 0.658 | 0.385 |
| 20 | 0.0059 | 0.0652 | 0.566 | 0.657 | 0.397 |
| 21 | 0.0048 | 0.0681 | 0.568 | 0.655 | 0.397 |
| 22 | 0.0039 | 0.0713 | 0.566 | 0.654 | 0.392 |
| 23 | 0.0032 | 0.0737 | 0.565 | 0.656 | 0.389 |
| 24 | 0.0026 | 0.0753 | 0.567 | 0.654 | 0.388 |
| 25 | 0.0022 | 0.0779 | 0.570 | 0.649 | 0.379 |
| 26 | 0.0019 | 0.0789 | 0.569 | 0.651 | 0.382 |
| 27 | 0.0018 | 0.0797 | 0.569 | 0.648 | 0.382 |
| 28 | 0.0016 | 0.0802 | 0.569 | 0.647 | 0.383 |
| 29 | 0.0016 | 0.0807 | 0.568 | 0.647 | 0.381 |
| 30 | 0.0016 | 0.0807 | 0.568 | 0.647 | 0.380 |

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
  mixup: 0.0
select_metric: map_off
track:
  clips:
  - oRLzsvwP-0I_000030
  extra: 11
```
