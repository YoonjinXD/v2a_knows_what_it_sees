# Stage 1 v3: v3_s1

Train 12,656 / val 765 clips; 11.47M trainable parameters; 3.2 min. Best epoch by val `map_off`.

## Best epoch (val)

| | mAP A | mAP V | mAP off | F1 A | F1 V | F1 off | P off | R off |
|---|---|---|---|---|---|---|---|---|
| v3_s1 (epoch 6) | 0.650 | 0.704 | 0.505 | 0.628 | 0.616 | 0.472 | 0.455 | 0.490 |
| v0 zero-shot | 0.539 | 0.592 | 0.290 | 0.362 | 0.415 | 0.121 | 0.098 | 0.159 |

| | acc A | acc V | acc off |
|---|---|---|---|
| v3_s1 (epoch 6) | 0.995 | 0.997 | 0.997 |
| v0 zero-shot | 0.991 | 0.994 | 0.993 |

Off-screen threshold (all classes; best off-screen F1 on val): O = σ(z_off) (the learned off-screen head) ≥ 0.225. Diagnostic head thresholds (best A / V F1): A ≥ -0.96 (p ≥ 0.276), V ≥ -0.62 (p ≥ 0.349). The product rule σ(z_A)·(1−σ(z_V)) on this run's own A and V would get mAP off 0.432, F1 off 0.430. Tuned on val, so the thresholded numbers are a little optimistic.

Off-screen F1 by clip slice:

| | F1 off: voice-over | F1 off: background music | F1 off: static image | F1 off: none of these |
|---|---|---|---|---|
| v3_s1 (epoch 6) | 0.628 | 0.424 | 0.580 | 0.376 |
| v0 zero-shot | 0.064 | 0.136 | 0.303 | 0.102 |

Per class: `per_class.csv`. Every epoch: `metrics.jsonl`. Val logits: `val_logits.npz`. Figures: `method_b/notebooks/pe-av/02_v1_av_decoders.ipynb`.

## Learning curve (epoch 0 = untrained)

| epoch | train loss | val loss | mAP A | mAP V | mAP off |
|---|---|---|---|---|---|
| 0 | – | 0.0217 | 0.650 | 0.704 | 0.092 |
| 1 | 0.0115 | 0.0096 | 0.650 | 0.704 | 0.476 |
| 2 | 0.0100 | 0.0094 | 0.650 | 0.704 | 0.473 |
| 3 | 0.0097 | 0.0096 | 0.650 | 0.704 | 0.482 |
| 4 | 0.0096 | 0.0093 | 0.650 | 0.704 | 0.495 |
| 5 | 0.0094 | 0.0093 | 0.650 | 0.704 | 0.491 |
| 6 | 0.0093 | 0.0092 | 0.650 | 0.704 | 0.505 |
| 7 | 0.0093 | 0.0094 | 0.650 | 0.704 | 0.496 |
| 8 | 0.0092 | 0.0093 | 0.650 | 0.704 | 0.500 |
| 9 | 0.0092 | 0.0093 | 0.650 | 0.704 | 0.497 |
| 10 | 0.0091 | 0.0093 | 0.650 | 0.704 | 0.479 |
| 11 | 0.0090 | 0.0091 | 0.650 | 0.704 | 0.488 |
| 12 | 0.0089 | 0.0093 | 0.650 | 0.704 | 0.472 |
| 13 | 0.0088 | 0.0093 | 0.650 | 0.704 | 0.493 |
| 14 | 0.0087 | 0.0093 | 0.650 | 0.704 | 0.488 |
| 15 | 0.0086 | 0.0095 | 0.650 | 0.704 | 0.468 |
| 16 | 0.0084 | 0.0096 | 0.650 | 0.704 | 0.480 |
| 17 | 0.0083 | 0.0097 | 0.650 | 0.704 | 0.456 |
| 18 | 0.0081 | 0.0096 | 0.650 | 0.704 | 0.461 |
| 19 | 0.0079 | 0.0100 | 0.650 | 0.704 | 0.431 |
| 20 | 0.0076 | 0.0101 | 0.650 | 0.704 | 0.443 |
| 21 | 0.0073 | 0.0102 | 0.650 | 0.704 | 0.448 |
| 22 | 0.0070 | 0.0108 | 0.650 | 0.704 | 0.445 |
| 23 | 0.0067 | 0.0109 | 0.650 | 0.704 | 0.421 |
| 24 | 0.0064 | 0.0113 | 0.650 | 0.704 | 0.403 |
| 25 | 0.0061 | 0.0116 | 0.650 | 0.704 | 0.421 |
| 26 | 0.0058 | 0.0118 | 0.650 | 0.704 | 0.408 |
| 27 | 0.0056 | 0.0120 | 0.650 | 0.704 | 0.405 |
| 28 | 0.0055 | 0.0121 | 0.650 | 0.704 | 0.405 |
| 29 | 0.0054 | 0.0122 | 0.650 | 0.704 | 0.406 |
| 30 | 0.0054 | 0.0122 | 0.650 | 0.704 | 0.405 |

## Config

```yaml
version: v3
embeddings: data/embeddings/pe-av-large
template: mean
answers:
  source: crossfit
  crossfit_runs:
  - v1_r5_fold0
  - v1_r5_fold1
  - v1_r5_fold2
  - v1_r5_fold3
  insample_run: v1_r5_off_mixup
model:
  own_answers: true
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
loss:
  kind: bce
select_metric: map_off
```
