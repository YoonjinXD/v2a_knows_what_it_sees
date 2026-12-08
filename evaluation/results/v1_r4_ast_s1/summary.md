# Stage 1 v1: v1_r4_ast_s1

Train 12,656 / val 765 clips; 21.48M trainable parameters; 11.2 min. Best epoch by val `map_off`.

## Best epoch (val)

| | mAP A | mAP V | mAP off | F1 A | F1 V | F1 off | P off | R off |
|---|---|---|---|---|---|---|---|---|
| v1_r4_ast_s1 (epoch 19) | 0.594 | 0.664 | 0.390 | 0.593 | 0.565 | 0.392 | 0.408 | 0.378 |
| v0 zero-shot | 0.539 | 0.592 | 0.290 | 0.362 | 0.415 | 0.121 | 0.098 | 0.159 |

| | acc A | acc V | acc off |
|---|---|---|---|
| v1_r4_ast_s1 (epoch 19) | 0.994 | 0.996 | 0.996 |
| v0 zero-shot | 0.991 | 0.994 | 0.993 |

Off-screen threshold (all classes; best off-screen F1 on val): O = σ(z_A)·(1−σ(z_V)) ≥ 0.744. Diagnostic head thresholds (best A / V F1): A ≥ -0.33 (p ≥ 0.418), V ≥ -0.99 (p ≥ 0.27). Tuned on val, so the thresholded numbers are a little optimistic.

Off-screen F1 by clip slice:

| | F1 off: voice-over | F1 off: background music | F1 off: static image | F1 off: none of these |
|---|---|---|---|---|
| v1_r4_ast_s1 (epoch 19) | 0.619 | 0.301 | 0.511 | 0.252 |
| v0 zero-shot | 0.064 | 0.136 | 0.303 | 0.102 |

Per class: `per_class.csv`. Every epoch: `metrics.jsonl`. Val logits: `val_logits.npz`. Figures: `method_b/notebooks/pe-av/02_v1_av_decoders.ipynb`.

## Learning curve (epoch 0 = untrained)

| epoch | train loss | val loss | mAP A | mAP V | mAP off |
|---|---|---|---|---|---|
| 0 | – | 1.3001 | 0.019 | 0.012 | 0.019 |
| 1 | 0.0871 | 0.0371 | 0.446 | 0.489 | 0.296 |
| 2 | 0.0331 | 0.0302 | 0.549 | 0.617 | 0.363 |
| 3 | 0.0286 | 0.0295 | 0.571 | 0.655 | 0.363 |
| 4 | 0.0265 | 0.0288 | 0.583 | 0.660 | 0.362 |
| 5 | 0.0246 | 0.0294 | 0.590 | 0.662 | 0.360 |
| 6 | 0.0234 | 0.0293 | 0.604 | 0.675 | 0.365 |
| 7 | 0.0218 | 0.0298 | 0.602 | 0.684 | 0.364 |
| 8 | 0.0205 | 0.0297 | 0.593 | 0.676 | 0.361 |
| 9 | 0.0190 | 0.0309 | 0.589 | 0.674 | 0.365 |
| 10 | 0.0177 | 0.0308 | 0.600 | 0.669 | 0.374 |
| 11 | 0.0161 | 0.0328 | 0.581 | 0.671 | 0.373 |
| 12 | 0.0146 | 0.0337 | 0.580 | 0.674 | 0.374 |
| 13 | 0.0130 | 0.0341 | 0.586 | 0.669 | 0.370 |
| 14 | 0.0114 | 0.0360 | 0.591 | 0.659 | 0.363 |
| 15 | 0.0097 | 0.0385 | 0.578 | 0.663 | 0.368 |
| 16 | 0.0082 | 0.0402 | 0.582 | 0.680 | 0.375 |
| 17 | 0.0069 | 0.0425 | 0.586 | 0.665 | 0.377 |
| 18 | 0.0056 | 0.0452 | 0.590 | 0.657 | 0.374 |
| 19 | 0.0045 | 0.0473 | 0.594 | 0.664 | 0.390 |
| 20 | 0.0036 | 0.0497 | 0.583 | 0.653 | 0.379 |
| 21 | 0.0029 | 0.0516 | 0.589 | 0.659 | 0.372 |
| 22 | 0.0023 | 0.0537 | 0.598 | 0.654 | 0.388 |
| 23 | 0.0019 | 0.0560 | 0.595 | 0.659 | 0.380 |
| 24 | 0.0016 | 0.0570 | 0.590 | 0.660 | 0.375 |
| 25 | 0.0013 | 0.0588 | 0.592 | 0.662 | 0.374 |
| 26 | 0.0011 | 0.0593 | 0.592 | 0.660 | 0.371 |
| 27 | 0.0010 | 0.0602 | 0.594 | 0.665 | 0.373 |
| 28 | 0.0010 | 0.0602 | 0.593 | 0.661 | 0.377 |
| 29 | 0.0009 | 0.0604 | 0.594 | 0.663 | 0.373 |
| 30 | 0.0009 | 0.0604 | 0.593 | 0.662 | 0.373 |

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
audio_extra: ast
ast_embeddings: data/embeddings/ast-audioset
offscreen_head: false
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
