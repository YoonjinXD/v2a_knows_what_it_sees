# Stage 1 v1: v1_e10_r2_s1

Train 12,656 / val 765 clips; 21.09M trainable parameters; 5.6 min. Best epoch by val `map_off`.

## Best epoch (val)

| | mAP A | mAP V | mAP off | F1 A | F1 V | F1 off | P off | R off | clip acc off |
|---|---|---|---|---|---|---|---|---|---|
| v1_e10_r2_s1 (epoch 5) | 0.611 | 0.674 | 0.395 | 0.606 | 0.587 | 0.416 | 0.549 | 0.335 | 0.431 |
| v0 zero-shot | 0.539 | 0.592 | 0.290 | 0.362 | 0.415 | 0.121 | 0.098 | 0.159 | 0.111 |

| | acc A | acc V | acc off | clip acc off |
|---|---|---|---|---|
| v1_e10_r2_s1 (epoch 5) | 0.994 | 0.996 | 0.997 | 0.431 |
| v0 zero-shot | 0.991 | 0.994 | 0.993 | 0.111 |

Off-screen threshold (all classes; best off-screen F1 on val): O = σ(z_A)·(1−σ(z_V)) ≥ 0.607. Diagnostic head thresholds (best A / V F1): A ≥ -0.77 (p ≥ 0.316), V ≥ -0.53 (p ≥ 0.37). Tuned on val, so the thresholded numbers are a little optimistic.

Off-screen F1 and clip accuracy by clip slice:

| | F1 off: voice-over | F1 off: background music | F1 off: static image | F1 off: none of these | clip acc: voice-over | clip acc: background music | clip acc: static image | clip acc: none of these |
|---|---|---|---|---|---|---|---|---|
| v1_e10_r2_s1 (epoch 5) | 0.626 | 0.368 | 0.540 | 0.260 | 0.373 | 0.258 | 0.321 | 0.510 |
| v0 zero-shot | 0.064 | 0.136 | 0.303 | 0.102 | 0.098 | 0.178 | 0.185 | 0.090 |

Per class: `per_class.csv`. Every epoch: `metrics.jsonl`. Val logits: `val_logits.npz`. Figures: `notebooks/03_v1_av_decoders.ipynb`.

## Learning curve (epoch 0 = untrained)

| epoch | train loss | val loss | mAP A | mAP V | mAP off |
|---|---|---|---|---|---|
| 0 | – | 1.2334 | 0.014 | 0.012 | 0.009 |
| 1 | 0.0849 | 0.0381 | 0.416 | 0.521 | 0.300 |
| 2 | 0.0333 | 0.0304 | 0.555 | 0.615 | 0.364 |
| 3 | 0.0289 | 0.0298 | 0.575 | 0.649 | 0.365 |
| 4 | 0.0263 | 0.0284 | 0.597 | 0.670 | 0.382 |
| 5 | 0.0238 | 0.0283 | 0.611 | 0.674 | 0.395 |
| 6 | 0.0215 | 0.0282 | 0.621 | 0.688 | 0.384 |
| 7 | 0.0189 | 0.0288 | 0.615 | 0.685 | 0.392 |
| 8 | 0.0164 | 0.0293 | 0.619 | 0.685 | 0.393 |
| 9 | 0.0144 | 0.0299 | 0.616 | 0.686 | 0.385 |
| 10 | 0.0134 | 0.0302 | 0.610 | 0.684 | 0.376 |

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
  seed: 1
select_metric: map_off
track:
  clips:
  - oRLzsvwP-0I_000030
  extra: 11
```
