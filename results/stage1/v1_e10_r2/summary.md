# Stage 1 v1: v1_e10_r2

Train 12,656 / val 765 clips; 21.09M trainable parameters; 5.0 min. Best epoch by val `map_off`.

## Best epoch (val)

| | mAP A | mAP V | mAP off | F1 A | F1 V | F1 off | P off | R off | clip acc off |
|---|---|---|---|---|---|---|---|---|---|
| v1_e10_r2 (epoch 6) | 0.597 | 0.668 | 0.392 | 0.603 | 0.593 | 0.415 | 0.423 | 0.408 | 0.376 |
| v0 zero-shot | 0.539 | 0.592 | 0.290 | 0.362 | 0.415 | 0.121 | 0.098 | 0.159 | 0.111 |

| | acc A | acc V | acc off | clip acc off |
|---|---|---|---|---|
| v1_e10_r2 (epoch 6) | 0.994 | 0.996 | 0.996 | 0.376 |
| v0 zero-shot | 0.991 | 0.994 | 0.993 | 0.111 |

Off-screen threshold (all classes; best off-screen F1 on val): O = σ(z_A)·(1−σ(z_V)) ≥ 0.547. Diagnostic head thresholds (best A / V F1): A ≥ -0.58 (p ≥ 0.359), V ≥ -0.59 (p ≥ 0.357). Tuned on val, so the thresholded numbers are a little optimistic.

Off-screen F1 and clip accuracy by clip slice:

| | F1 off: voice-over | F1 off: background music | F1 off: static image | F1 off: none of these | clip acc: voice-over | clip acc: background music | clip acc: static image | clip acc: none of these |
|---|---|---|---|---|---|---|---|---|
| v1_e10_r2 (epoch 6) | 0.610 | 0.370 | 0.520 | 0.296 | 0.327 | 0.258 | 0.333 | 0.432 |
| v0 zero-shot | 0.064 | 0.136 | 0.303 | 0.102 | 0.098 | 0.178 | 0.185 | 0.090 |

Per class: `per_class.csv`. Every epoch: `metrics.jsonl`. Val logits: `val_logits.npz`. Figures: `notebooks/03_v1_av_decoders.ipynb`.

## Learning curve (epoch 0 = untrained)

| epoch | train loss | val loss | mAP A | mAP V | mAP off |
|---|---|---|---|---|---|
| 0 | – | 1.3082 | 0.022 | 0.013 | 0.012 |
| 1 | 0.0868 | 0.0370 | 0.420 | 0.551 | 0.290 |
| 2 | 0.0332 | 0.0308 | 0.527 | 0.622 | 0.336 |
| 3 | 0.0288 | 0.0297 | 0.579 | 0.649 | 0.375 |
| 4 | 0.0262 | 0.0292 | 0.584 | 0.667 | 0.380 |
| 5 | 0.0238 | 0.0283 | 0.603 | 0.665 | 0.383 |
| 6 | 0.0214 | 0.0286 | 0.597 | 0.668 | 0.392 |
| 7 | 0.0188 | 0.0291 | 0.596 | 0.679 | 0.377 |
| 8 | 0.0163 | 0.0299 | 0.597 | 0.676 | 0.376 |
| 9 | 0.0143 | 0.0306 | 0.592 | 0.680 | 0.379 |
| 10 | 0.0132 | 0.0308 | 0.591 | 0.679 | 0.381 |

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
  epochs: 10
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
