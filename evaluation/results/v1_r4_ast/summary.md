# Stage 1 v1: v1_r4_ast

Train 12,656 / val 765 clips; 21.48M trainable parameters; 11.9 min. Best epoch by val `map_off`.

## Best epoch (val)

| | mAP A | mAP V | mAP off | F1 A | F1 V | F1 off | P off | R off |
|---|---|---|---|---|---|---|---|---|
| v1_r4_ast (epoch 8) | 0.588 | 0.671 | 0.403 | 0.594 | 0.569 | 0.411 | 0.418 | 0.405 |
| v0 zero-shot | 0.539 | 0.592 | 0.290 | 0.362 | 0.415 | 0.121 | 0.098 | 0.159 |

| | acc A | acc V | acc off |
|---|---|---|---|
| v1_r4_ast (epoch 8) | 0.994 | 0.996 | 0.996 |
| v0 zero-shot | 0.991 | 0.994 | 0.993 |

Off-screen threshold (all classes; best off-screen F1 on val): O = σ(z_A)·(1−σ(z_V)) ≥ 0.546. Diagnostic head thresholds (best A / V F1): A ≥ -0.67 (p ≥ 0.337), V ≥ -1.10 (p ≥ 0.25). Tuned on val, so the thresholded numbers are a little optimistic.

Off-screen F1 by clip slice:

| | F1 off: voice-over | F1 off: background music | F1 off: static image | F1 off: none of these |
|---|---|---|---|---|
| v1_r4_ast (epoch 8) | 0.614 | 0.361 | 0.585 | 0.273 |
| v0 zero-shot | 0.064 | 0.136 | 0.303 | 0.102 |

Per class: `per_class.csv`. Every epoch: `metrics.jsonl`. Val logits: `val_logits.npz`. Figures: `method_b/notebooks/pe-av/02_v1_av_decoders.ipynb`.

## Learning curve (epoch 0 = untrained)

| epoch | train loss | val loss | mAP A | mAP V | mAP off |
|---|---|---|---|---|---|
| 0 | – | 1.3200 | 0.018 | 0.011 | 0.012 |
| 1 | 0.0869 | 0.0362 | 0.436 | 0.535 | 0.301 |
| 2 | 0.0328 | 0.0303 | 0.558 | 0.618 | 0.346 |
| 3 | 0.0284 | 0.0296 | 0.597 | 0.634 | 0.387 |
| 4 | 0.0263 | 0.0294 | 0.594 | 0.660 | 0.377 |
| 5 | 0.0246 | 0.0288 | 0.605 | 0.667 | 0.393 |
| 6 | 0.0231 | 0.0291 | 0.610 | 0.663 | 0.369 |
| 7 | 0.0218 | 0.0293 | 0.596 | 0.664 | 0.382 |
| 8 | 0.0205 | 0.0300 | 0.588 | 0.671 | 0.403 |
| 9 | 0.0192 | 0.0302 | 0.603 | 0.675 | 0.382 |
| 10 | 0.0178 | 0.0312 | 0.596 | 0.680 | 0.382 |
| 11 | 0.0163 | 0.0325 | 0.603 | 0.673 | 0.388 |
| 12 | 0.0148 | 0.0330 | 0.592 | 0.670 | 0.375 |
| 13 | 0.0131 | 0.0341 | 0.588 | 0.675 | 0.389 |
| 14 | 0.0115 | 0.0354 | 0.598 | 0.671 | 0.384 |
| 15 | 0.0100 | 0.0383 | 0.584 | 0.661 | 0.366 |
| 16 | 0.0084 | 0.0397 | 0.574 | 0.664 | 0.376 |
| 17 | 0.0070 | 0.0421 | 0.576 | 0.667 | 0.370 |
| 18 | 0.0058 | 0.0443 | 0.571 | 0.665 | 0.360 |
| 19 | 0.0047 | 0.0462 | 0.570 | 0.668 | 0.354 |
| 20 | 0.0038 | 0.0493 | 0.578 | 0.662 | 0.373 |
| 21 | 0.0030 | 0.0514 | 0.577 | 0.660 | 0.373 |
| 22 | 0.0024 | 0.0531 | 0.565 | 0.661 | 0.356 |
| 23 | 0.0020 | 0.0545 | 0.574 | 0.656 | 0.361 |
| 24 | 0.0016 | 0.0564 | 0.574 | 0.659 | 0.360 |
| 25 | 0.0014 | 0.0569 | 0.575 | 0.660 | 0.363 |
| 26 | 0.0012 | 0.0581 | 0.576 | 0.662 | 0.373 |
| 27 | 0.0011 | 0.0587 | 0.574 | 0.664 | 0.361 |
| 28 | 0.0010 | 0.0590 | 0.572 | 0.664 | 0.361 |
| 29 | 0.0009 | 0.0592 | 0.573 | 0.662 | 0.361 |
| 30 | 0.0010 | 0.0592 | 0.573 | 0.661 | 0.363 |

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
