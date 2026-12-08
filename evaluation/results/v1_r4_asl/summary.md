# Stage 1 v1: v1_r4_asl

Train 12,656 / val 765 clips; 21.09M trainable parameters; 13.1 min. Best epoch by val `map_off`.

## Best epoch (val)

| | mAP A | mAP V | mAP off | F1 A | F1 V | F1 off | P off | R off |
|---|---|---|---|---|---|---|---|---|
| v1_r4_asl (epoch 27) | 0.577 | 0.662 | 0.340 | 0.596 | 0.587 | 0.374 | 0.361 | 0.387 |
| v0 zero-shot | 0.539 | 0.592 | 0.290 | 0.362 | 0.415 | 0.121 | 0.098 | 0.159 |

| | acc A | acc V | acc off |
|---|---|---|---|
| v1_r4_asl (epoch 27) | 0.994 | 0.996 | 0.996 |
| v0 zero-shot | 0.991 | 0.994 | 0.993 |

Off-screen threshold (all classes; best off-screen F1 on val): O = σ(z_A)·(1−σ(z_V)) ≥ 0.718. Diagnostic head thresholds (best A / V F1): A ≥ 0.98 (p ≥ 0.727), V ≥ 1.13 (p ≥ 0.755). Tuned on val, so the thresholded numbers are a little optimistic.

Off-screen F1 by clip slice:

| | F1 off: voice-over | F1 off: background music | F1 off: static image | F1 off: none of these |
|---|---|---|---|---|
| v1_r4_asl (epoch 27) | 0.562 | 0.356 | 0.508 | 0.240 |
| v0 zero-shot | 0.064 | 0.136 | 0.303 | 0.102 |

Per class: `per_class.csv`. Every epoch: `metrics.jsonl`. Val logits: `val_logits.npz`. Figures: `method_b/notebooks/pe-av/02_v1_av_decoders.ipynb`.

## Learning curve (epoch 0 = untrained)

| epoch | train loss | val loss | mAP A | mAP V | mAP off |
|---|---|---|---|---|---|
| 0 | – | 1.3082 | 0.022 | 0.013 | 0.012 |
| 1 | 0.0154 | 0.3181 | 0.440 | 0.581 | 0.242 |
| 2 | 0.0098 | 0.2779 | 0.548 | 0.630 | 0.263 |
| 3 | 0.0088 | 0.2814 | 0.591 | 0.652 | 0.280 |
| 4 | 0.0083 | 0.2305 | 0.594 | 0.656 | 0.309 |
| 5 | 0.0078 | 0.1983 | 0.590 | 0.659 | 0.317 |
| 6 | 0.0074 | 0.2136 | 0.590 | 0.662 | 0.277 |
| 7 | 0.0070 | 0.1854 | 0.592 | 0.655 | 0.295 |
| 8 | 0.0066 | 0.1649 | 0.592 | 0.667 | 0.323 |
| 9 | 0.0062 | 0.1524 | 0.585 | 0.669 | 0.291 |
| 10 | 0.0058 | 0.1455 | 0.582 | 0.677 | 0.295 |
| 11 | 0.0054 | 0.1319 | 0.589 | 0.673 | 0.275 |
| 12 | 0.0049 | 0.1180 | 0.579 | 0.661 | 0.270 |
| 13 | 0.0044 | 0.0982 | 0.566 | 0.663 | 0.306 |
| 14 | 0.0040 | 0.0854 | 0.577 | 0.668 | 0.308 |
| 15 | 0.0036 | 0.0784 | 0.577 | 0.653 | 0.308 |
| 16 | 0.0030 | 0.0711 | 0.571 | 0.666 | 0.314 |
| 17 | 0.0026 | 0.0652 | 0.577 | 0.657 | 0.305 |
| 18 | 0.0021 | 0.0613 | 0.578 | 0.661 | 0.297 |
| 19 | 0.0018 | 0.0564 | 0.570 | 0.663 | 0.290 |
| 20 | 0.0014 | 0.0493 | 0.572 | 0.662 | 0.332 |
| 21 | 0.0011 | 0.0472 | 0.579 | 0.662 | 0.331 |
| 22 | 0.0009 | 0.0463 | 0.574 | 0.662 | 0.318 |
| 23 | 0.0008 | 0.0451 | 0.575 | 0.657 | 0.334 |
| 24 | 0.0006 | 0.0447 | 0.580 | 0.663 | 0.338 |
| 25 | 0.0006 | 0.0447 | 0.581 | 0.665 | 0.331 |
| 26 | 0.0005 | 0.0442 | 0.580 | 0.663 | 0.335 |
| 27 | 0.0004 | 0.0444 | 0.577 | 0.662 | 0.340 |
| 28 | 0.0004 | 0.0446 | 0.577 | 0.662 | 0.328 |
| 29 | 0.0004 | 0.0444 | 0.577 | 0.660 | 0.331 |
| 30 | 0.0004 | 0.0444 | 0.577 | 0.659 | 0.331 |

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
offscreen_head: false
loss:
  kind: asl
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
