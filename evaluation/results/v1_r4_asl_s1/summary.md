# Stage 1 v1: v1_r4_asl_s1

Train 12,656 / val 765 clips; 21.09M trainable parameters; 11.2 min. Best epoch by val `map_off`.

## Best epoch (val)

| | mAP A | mAP V | mAP off | F1 A | F1 V | F1 off | P off | R off |
|---|---|---|---|---|---|---|---|---|
| v1_r4_asl_s1 (epoch 28) | 0.569 | 0.648 | 0.334 | 0.582 | 0.570 | 0.366 | 0.344 | 0.391 |
| v0 zero-shot | 0.539 | 0.592 | 0.290 | 0.362 | 0.415 | 0.121 | 0.098 | 0.159 |

| | acc A | acc V | acc off |
|---|---|---|---|
| v1_r4_asl_s1 (epoch 28) | 0.994 | 0.996 | 0.996 |
| v0 zero-shot | 0.991 | 0.994 | 0.993 |

Off-screen threshold (all classes; best off-screen F1 on val): O = σ(z_A)·(1−σ(z_V)) ≥ 0.688. Diagnostic head thresholds (best A / V F1): A ≥ 1.29 (p ≥ 0.784), V ≥ 0.77 (p ≥ 0.683). Tuned on val, so the thresholded numbers are a little optimistic.

Off-screen F1 by clip slice:

| | F1 off: voice-over | F1 off: background music | F1 off: static image | F1 off: none of these |
|---|---|---|---|---|
| v1_r4_asl_s1 (epoch 28) | 0.563 | 0.316 | 0.502 | 0.237 |
| v0 zero-shot | 0.064 | 0.136 | 0.303 | 0.102 |

Per class: `per_class.csv`. Every epoch: `metrics.jsonl`. Val logits: `val_logits.npz`. Figures: `method_b/notebooks/pe-av/02_v1_av_decoders.ipynb`.

## Learning curve (epoch 0 = untrained)

| epoch | train loss | val loss | mAP A | mAP V | mAP off |
|---|---|---|---|---|---|
| 0 | – | 1.2334 | 0.014 | 0.012 | 0.009 |
| 1 | 0.0155 | 0.3685 | 0.448 | 0.561 | 0.237 |
| 2 | 0.0098 | 0.2919 | 0.552 | 0.651 | 0.259 |
| 3 | 0.0087 | 0.2833 | 0.593 | 0.651 | 0.281 |
| 4 | 0.0082 | 0.2375 | 0.587 | 0.667 | 0.294 |
| 5 | 0.0078 | 0.2217 | 0.607 | 0.666 | 0.284 |
| 6 | 0.0074 | 0.2145 | 0.599 | 0.674 | 0.273 |
| 7 | 0.0071 | 0.2191 | 0.599 | 0.681 | 0.290 |
| 8 | 0.0066 | 0.1783 | 0.606 | 0.661 | 0.271 |
| 9 | 0.0063 | 0.1772 | 0.594 | 0.658 | 0.272 |
| 10 | 0.0059 | 0.1319 | 0.596 | 0.665 | 0.293 |
| 11 | 0.0055 | 0.1322 | 0.581 | 0.660 | 0.289 |
| 12 | 0.0050 | 0.1089 | 0.569 | 0.673 | 0.282 |
| 13 | 0.0046 | 0.1142 | 0.589 | 0.656 | 0.271 |
| 14 | 0.0040 | 0.0943 | 0.578 | 0.666 | 0.284 |
| 15 | 0.0035 | 0.0825 | 0.580 | 0.655 | 0.282 |
| 16 | 0.0030 | 0.0712 | 0.578 | 0.645 | 0.298 |
| 17 | 0.0025 | 0.0639 | 0.571 | 0.652 | 0.314 |
| 18 | 0.0021 | 0.0556 | 0.568 | 0.660 | 0.332 |
| 19 | 0.0017 | 0.0557 | 0.573 | 0.653 | 0.319 |
| 20 | 0.0014 | 0.0510 | 0.571 | 0.658 | 0.310 |
| 21 | 0.0011 | 0.0487 | 0.572 | 0.652 | 0.330 |
| 22 | 0.0009 | 0.0485 | 0.573 | 0.648 | 0.328 |
| 23 | 0.0008 | 0.0464 | 0.566 | 0.649 | 0.324 |
| 24 | 0.0006 | 0.0458 | 0.570 | 0.645 | 0.322 |
| 25 | 0.0006 | 0.0442 | 0.567 | 0.648 | 0.327 |
| 26 | 0.0005 | 0.0455 | 0.567 | 0.646 | 0.326 |
| 27 | 0.0005 | 0.0449 | 0.568 | 0.646 | 0.332 |
| 28 | 0.0004 | 0.0451 | 0.569 | 0.648 | 0.334 |
| 29 | 0.0004 | 0.0451 | 0.568 | 0.647 | 0.329 |
| 30 | 0.0004 | 0.0450 | 0.568 | 0.647 | 0.331 |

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
