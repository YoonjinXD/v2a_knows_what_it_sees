# Stage 1 v1: v1_r4_mixup

Train 12,656 / val 765 clips; 21.09M trainable parameters; 14.6 min. Best epoch by val `map_off`.

## Best epoch (val)

| | mAP A | mAP V | mAP off | F1 A | F1 V | F1 off | P off | R off |
|---|---|---|---|---|---|---|---|---|
| v1_r4_mixup (epoch 10) | 0.619 | 0.693 | 0.407 | 0.601 | 0.593 | 0.397 | 0.395 | 0.399 |
| v0 zero-shot | 0.539 | 0.592 | 0.290 | 0.362 | 0.415 | 0.121 | 0.098 | 0.159 |

| | acc A | acc V | acc off |
|---|---|---|---|
| v1_r4_mixup (epoch 10) | 0.994 | 0.996 | 0.996 |
| v0 zero-shot | 0.991 | 0.994 | 0.993 |

Off-screen threshold (all classes; best off-screen F1 on val): O = σ(z_A)·(1−σ(z_V)) ≥ 0.519. Diagnostic head thresholds (best A / V F1): A ≥ -0.63 (p ≥ 0.348), V ≥ -0.85 (p ≥ 0.3). Tuned on val, so the thresholded numbers are a little optimistic.

Off-screen F1 by clip slice:

| | F1 off: voice-over | F1 off: background music | F1 off: static image | F1 off: none of these |
|---|---|---|---|---|
| v1_r4_mixup (epoch 10) | 0.583 | 0.295 | 0.513 | 0.299 |
| v0 zero-shot | 0.064 | 0.136 | 0.303 | 0.102 |

Per class: `per_class.csv`. Every epoch: `metrics.jsonl`. Val logits: `val_logits.npz`. Figures: `method_b/notebooks/pe-av/02_v1_av_decoders.ipynb`.

## Learning curve (epoch 0 = untrained)

| epoch | train loss | val loss | mAP A | mAP V | mAP off |
|---|---|---|---|---|---|
| 0 | – | 1.3082 | 0.022 | 0.013 | 0.012 |
| 1 | 0.0890 | 0.0374 | 0.416 | 0.534 | 0.292 |
| 2 | 0.0375 | 0.0309 | 0.531 | 0.622 | 0.334 |
| 3 | 0.0337 | 0.0297 | 0.572 | 0.654 | 0.373 |
| 4 | 0.0318 | 0.0290 | 0.599 | 0.672 | 0.372 |
| 5 | 0.0305 | 0.0288 | 0.617 | 0.671 | 0.394 |
| 6 | 0.0296 | 0.0285 | 0.613 | 0.669 | 0.382 |
| 7 | 0.0284 | 0.0283 | 0.611 | 0.669 | 0.401 |
| 8 | 0.0275 | 0.0286 | 0.614 | 0.679 | 0.397 |
| 9 | 0.0264 | 0.0287 | 0.611 | 0.686 | 0.374 |
| 10 | 0.0258 | 0.0284 | 0.619 | 0.693 | 0.407 |
| 11 | 0.0246 | 0.0293 | 0.608 | 0.670 | 0.380 |
| 12 | 0.0240 | 0.0291 | 0.612 | 0.678 | 0.378 |
| 13 | 0.0230 | 0.0296 | 0.599 | 0.669 | 0.389 |
| 14 | 0.0217 | 0.0296 | 0.612 | 0.690 | 0.378 |
| 15 | 0.0206 | 0.0306 | 0.599 | 0.674 | 0.372 |
| 16 | 0.0194 | 0.0307 | 0.604 | 0.682 | 0.372 |
| 17 | 0.0183 | 0.0313 | 0.597 | 0.689 | 0.370 |
| 18 | 0.0172 | 0.0318 | 0.600 | 0.686 | 0.383 |
| 19 | 0.0164 | 0.0334 | 0.600 | 0.697 | 0.375 |
| 20 | 0.0155 | 0.0335 | 0.597 | 0.683 | 0.379 |
| 21 | 0.0146 | 0.0341 | 0.595 | 0.690 | 0.389 |
| 22 | 0.0139 | 0.0347 | 0.596 | 0.687 | 0.384 |
| 23 | 0.0130 | 0.0354 | 0.594 | 0.681 | 0.368 |
| 24 | 0.0127 | 0.0355 | 0.600 | 0.685 | 0.366 |
| 25 | 0.0124 | 0.0359 | 0.600 | 0.688 | 0.370 |
| 26 | 0.0119 | 0.0364 | 0.599 | 0.683 | 0.376 |
| 27 | 0.0117 | 0.0363 | 0.597 | 0.682 | 0.366 |
| 28 | 0.0117 | 0.0365 | 0.599 | 0.684 | 0.367 |
| 29 | 0.0115 | 0.0366 | 0.598 | 0.681 | 0.366 |
| 30 | 0.0114 | 0.0367 | 0.598 | 0.681 | 0.367 |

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
  kind: bce
  gamma_pos: 0.0
  gamma_neg: 4.0
  clip: 0.05
augment:
  time_mask: 0
  max_mask_frac: 0.1
  token_drop: 0.0
  mixup: 0.4
select_metric: map_off
track:
  clips:
  - oRLzsvwP-0I_000030
  extra: 11
```
