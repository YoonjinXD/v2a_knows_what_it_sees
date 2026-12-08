# Stage 1 v1: v1_r4_mixup_s1

Train 12,656 / val 765 clips; 21.09M trainable parameters; 11.4 min. Best epoch by val `map_off`.

## Best epoch (val)

| | mAP A | mAP V | mAP off | F1 A | F1 V | F1 off | P off | R off |
|---|---|---|---|---|---|---|---|---|
| v1_r4_mixup_s1 (epoch 6) | 0.613 | 0.687 | 0.395 | 0.590 | 0.575 | 0.413 | 0.458 | 0.376 |
| v0 zero-shot | 0.539 | 0.592 | 0.290 | 0.362 | 0.415 | 0.121 | 0.098 | 0.159 |

| | acc A | acc V | acc off |
|---|---|---|---|
| v1_r4_mixup_s1 (epoch 6) | 0.994 | 0.996 | 0.997 |
| v0 zero-shot | 0.991 | 0.994 | 0.993 |

Off-screen threshold (all classes; best off-screen F1 on val): O = σ(z_A)·(1−σ(z_V)) ≥ 0.497. Diagnostic head thresholds (best A / V F1): A ≥ -0.86 (p ≥ 0.297), V ≥ -0.57 (p ≥ 0.36). Tuned on val, so the thresholded numbers are a little optimistic.

Off-screen F1 by clip slice:

| | F1 off: voice-over | F1 off: background music | F1 off: static image | F1 off: none of these |
|---|---|---|---|---|
| v1_r4_mixup_s1 (epoch 6) | 0.604 | 0.372 | 0.541 | 0.279 |
| v0 zero-shot | 0.064 | 0.136 | 0.303 | 0.102 |

Per class: `per_class.csv`. Every epoch: `metrics.jsonl`. Val logits: `val_logits.npz`. Figures: `method_b/notebooks/pe-av/02_v1_av_decoders.ipynb`.

## Learning curve (epoch 0 = untrained)

| epoch | train loss | val loss | mAP A | mAP V | mAP off |
|---|---|---|---|---|---|
| 0 | – | 1.2334 | 0.014 | 0.012 | 0.009 |
| 1 | 0.0870 | 0.0377 | 0.420 | 0.528 | 0.309 |
| 2 | 0.0376 | 0.0308 | 0.570 | 0.632 | 0.380 |
| 3 | 0.0338 | 0.0299 | 0.582 | 0.644 | 0.384 |
| 4 | 0.0319 | 0.0287 | 0.596 | 0.661 | 0.383 |
| 5 | 0.0304 | 0.0289 | 0.605 | 0.660 | 0.393 |
| 6 | 0.0296 | 0.0287 | 0.613 | 0.687 | 0.395 |
| 7 | 0.0283 | 0.0291 | 0.613 | 0.676 | 0.391 |
| 8 | 0.0278 | 0.0282 | 0.616 | 0.673 | 0.381 |
| 9 | 0.0266 | 0.0286 | 0.606 | 0.683 | 0.380 |
| 10 | 0.0258 | 0.0285 | 0.613 | 0.681 | 0.391 |
| 11 | 0.0248 | 0.0286 | 0.614 | 0.687 | 0.393 |
| 12 | 0.0239 | 0.0291 | 0.602 | 0.681 | 0.375 |
| 13 | 0.0230 | 0.0292 | 0.615 | 0.685 | 0.377 |
| 14 | 0.0220 | 0.0291 | 0.615 | 0.692 | 0.371 |
| 15 | 0.0207 | 0.0295 | 0.602 | 0.693 | 0.375 |
| 16 | 0.0196 | 0.0302 | 0.613 | 0.691 | 0.376 |
| 17 | 0.0185 | 0.0311 | 0.607 | 0.680 | 0.360 |
| 18 | 0.0173 | 0.0318 | 0.593 | 0.693 | 0.362 |
| 19 | 0.0166 | 0.0322 | 0.605 | 0.679 | 0.361 |
| 20 | 0.0155 | 0.0333 | 0.600 | 0.676 | 0.362 |
| 21 | 0.0146 | 0.0335 | 0.600 | 0.680 | 0.368 |
| 22 | 0.0139 | 0.0342 | 0.605 | 0.674 | 0.367 |
| 23 | 0.0133 | 0.0349 | 0.597 | 0.676 | 0.371 |
| 24 | 0.0129 | 0.0353 | 0.601 | 0.677 | 0.368 |
| 25 | 0.0122 | 0.0358 | 0.602 | 0.673 | 0.366 |
| 26 | 0.0120 | 0.0360 | 0.602 | 0.674 | 0.363 |
| 27 | 0.0118 | 0.0364 | 0.605 | 0.679 | 0.372 |
| 28 | 0.0116 | 0.0363 | 0.603 | 0.674 | 0.366 |
| 29 | 0.0116 | 0.0363 | 0.601 | 0.678 | 0.364 |
| 30 | 0.0117 | 0.0363 | 0.602 | 0.678 | 0.367 |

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
