# Stage 1 v1: v1_base_r2

Train 12,656 / val 765 clips; 21.09M trainable parameters; 12.3 min. Best epoch by val `map_off`.

## Best epoch (val)

| | mAP A | mAP V | mAP off | F1 A | F1 V | F1 off | P off | R off | clip acc off |
|---|---|---|---|---|---|---|---|---|---|
| v1_base_r2 (epoch 11) | 0.605 | 0.668 | 0.394 | 0.591 | 0.565 | 0.426 | 0.442 | 0.410 | 0.393 |
| v0 zero-shot | 0.539 | 0.592 | 0.290 | 0.362 | 0.415 | 0.121 | 0.098 | 0.159 | 0.111 |

| | acc A | acc V | acc off | clip acc off |
|---|---|---|---|---|
| v1_base_r2 (epoch 11) | 0.994 | 0.996 | 0.997 | 0.393 |
| v0 zero-shot | 0.991 | 0.994 | 0.993 | 0.111 |

Off-screen threshold (all classes; best off-screen F1 on val): O = σ(z_A)·(1−σ(z_V)) ≥ 0.601. Diagnostic head thresholds (best A / V F1): A ≥ -0.59 (p ≥ 0.356), V ≥ -0.96 (p ≥ 0.277). Tuned on val, so the thresholded numbers are a little optimistic.

Off-screen F1 and clip accuracy by clip slice:

| | F1 off: voice-over | F1 off: background music | F1 off: static image | F1 off: none of these | clip acc: voice-over | clip acc: background music | clip acc: static image | clip acc: none of these |
|---|---|---|---|---|---|---|---|---|
| v1_base_r2 (epoch 11) | 0.605 | 0.354 | 0.558 | 0.319 | 0.327 | 0.196 | 0.321 | 0.480 |
| v0 zero-shot | 0.064 | 0.136 | 0.303 | 0.102 | 0.098 | 0.178 | 0.185 | 0.090 |

Per class: `per_class.csv`. Every epoch: `metrics.jsonl`. Val logits: `val_logits.npz`. Figures: `notebooks/03_v1_av_decoders.ipynb`.

## Learning curve (epoch 0 = untrained)

| epoch | train loss | val loss | mAP A | mAP V | mAP off |
|---|---|---|---|---|---|
| 0 | – | 1.3082 | 0.022 | 0.013 | 0.012 |
| 1 | 0.0868 | 0.0369 | 0.418 | 0.548 | 0.294 |
| 2 | 0.0332 | 0.0309 | 0.533 | 0.618 | 0.348 |
| 3 | 0.0290 | 0.0302 | 0.575 | 0.650 | 0.373 |
| 4 | 0.0269 | 0.0293 | 0.593 | 0.665 | 0.375 |
| 5 | 0.0251 | 0.0294 | 0.599 | 0.664 | 0.378 |
| 6 | 0.0237 | 0.0293 | 0.596 | 0.662 | 0.377 |
| 7 | 0.0226 | 0.0296 | 0.590 | 0.664 | 0.374 |
| 8 | 0.0211 | 0.0303 | 0.586 | 0.670 | 0.378 |
| 9 | 0.0200 | 0.0307 | 0.590 | 0.666 | 0.377 |
| 10 | 0.0187 | 0.0308 | 0.603 | 0.678 | 0.378 |
| 11 | 0.0171 | 0.0319 | 0.605 | 0.668 | 0.394 |
| 12 | 0.0157 | 0.0328 | 0.584 | 0.672 | 0.374 |
| 13 | 0.0141 | 0.0337 | 0.589 | 0.670 | 0.378 |
| 14 | 0.0125 | 0.0353 | 0.598 | 0.668 | 0.363 |
| 15 | 0.0109 | 0.0372 | 0.578 | 0.658 | 0.373 |
| 16 | 0.0094 | 0.0387 | 0.585 | 0.663 | 0.370 |
| 17 | 0.0077 | 0.0407 | 0.582 | 0.660 | 0.363 |
| 18 | 0.0064 | 0.0428 | 0.578 | 0.665 | 0.354 |
| 19 | 0.0052 | 0.0449 | 0.579 | 0.666 | 0.364 |
| 20 | 0.0042 | 0.0466 | 0.577 | 0.669 | 0.369 |
| 21 | 0.0034 | 0.0496 | 0.577 | 0.660 | 0.372 |
| 22 | 0.0027 | 0.0516 | 0.576 | 0.660 | 0.369 |
| 23 | 0.0022 | 0.0529 | 0.576 | 0.653 | 0.364 |
| 24 | 0.0018 | 0.0544 | 0.577 | 0.653 | 0.365 |
| 25 | 0.0016 | 0.0555 | 0.572 | 0.660 | 0.361 |
| 26 | 0.0014 | 0.0562 | 0.575 | 0.656 | 0.360 |
| 27 | 0.0012 | 0.0571 | 0.576 | 0.654 | 0.354 |
| 28 | 0.0011 | 0.0574 | 0.572 | 0.655 | 0.359 |
| 29 | 0.0011 | 0.0573 | 0.574 | 0.656 | 0.356 |
| 30 | 0.0011 | 0.0574 | 0.574 | 0.656 | 0.356 |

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
select_metric: map_off
track:
  clips:
  - oRLzsvwP-0I_000030
  extra: 11
```
