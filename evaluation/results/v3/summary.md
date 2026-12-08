# Stage 1 v3: v3

Train 12,656 / val 765 clips; 11.47M trainable parameters; 3.2 min. Best epoch by val `map_off`.

## Best epoch (val)

| | mAP A | mAP V | mAP off | F1 A | F1 V | F1 off | P off | R off |
|---|---|---|---|---|---|---|---|---|
| v3 (epoch 14) | 0.650 | 0.704 | 0.515 | 0.628 | 0.616 | 0.485 | 0.597 | 0.408 |
| v0 zero-shot | 0.539 | 0.592 | 0.290 | 0.362 | 0.415 | 0.121 | 0.098 | 0.159 |

| | acc A | acc V | acc off |
|---|---|---|---|
| v3 (epoch 14) | 0.995 | 0.997 | 0.997 |
| v0 zero-shot | 0.991 | 0.994 | 0.993 |

Off-screen threshold (all classes; best off-screen F1 on val): O = σ(z_off) (the learned off-screen head) ≥ 0.347. Diagnostic head thresholds (best A / V F1): A ≥ -0.96 (p ≥ 0.276), V ≥ -0.62 (p ≥ 0.349). The product rule σ(z_A)·(1−σ(z_V)) on this run's own A and V would get mAP off 0.432, F1 off 0.430. Tuned on val, so the thresholded numbers are a little optimistic.

Off-screen F1 by clip slice:

| | F1 off: voice-over | F1 off: background music | F1 off: static image | F1 off: none of these |
|---|---|---|---|---|
| v3 (epoch 14) | 0.634 | 0.384 | 0.580 | 0.394 |
| v0 zero-shot | 0.064 | 0.136 | 0.303 | 0.102 |

Per class: `per_class.csv`. Every epoch: `metrics.jsonl`. Val logits: `val_logits.npz`. Figures: `method_b/notebooks/pe-av/02_v1_av_decoders.ipynb`.

## Learning curve (epoch 0 = untrained)

| epoch | train loss | val loss | mAP A | mAP V | mAP off |
|---|---|---|---|---|---|
| 0 | – | 0.0212 | 0.650 | 0.704 | 0.175 |
| 1 | 0.0115 | 0.0106 | 0.650 | 0.704 | 0.442 |
| 2 | 0.0100 | 0.0098 | 0.650 | 0.704 | 0.474 |
| 3 | 0.0097 | 0.0093 | 0.650 | 0.704 | 0.502 |
| 4 | 0.0096 | 0.0094 | 0.650 | 0.704 | 0.502 |
| 5 | 0.0095 | 0.0094 | 0.650 | 0.704 | 0.494 |
| 6 | 0.0094 | 0.0094 | 0.650 | 0.704 | 0.502 |
| 7 | 0.0093 | 0.0100 | 0.650 | 0.704 | 0.488 |
| 8 | 0.0093 | 0.0097 | 0.650 | 0.704 | 0.498 |
| 9 | 0.0092 | 0.0092 | 0.650 | 0.704 | 0.484 |
| 10 | 0.0091 | 0.0094 | 0.650 | 0.704 | 0.493 |
| 11 | 0.0090 | 0.0093 | 0.650 | 0.704 | 0.500 |
| 12 | 0.0089 | 0.0094 | 0.650 | 0.704 | 0.500 |
| 13 | 0.0089 | 0.0094 | 0.650 | 0.704 | 0.483 |
| 14 | 0.0087 | 0.0093 | 0.650 | 0.704 | 0.515 |
| 15 | 0.0087 | 0.0096 | 0.650 | 0.704 | 0.489 |
| 16 | 0.0085 | 0.0097 | 0.650 | 0.704 | 0.475 |
| 17 | 0.0084 | 0.0096 | 0.650 | 0.704 | 0.486 |
| 18 | 0.0082 | 0.0098 | 0.650 | 0.704 | 0.486 |
| 19 | 0.0080 | 0.0099 | 0.650 | 0.704 | 0.467 |
| 20 | 0.0077 | 0.0100 | 0.650 | 0.704 | 0.452 |
| 21 | 0.0075 | 0.0102 | 0.650 | 0.704 | 0.465 |
| 22 | 0.0072 | 0.0107 | 0.650 | 0.704 | 0.439 |
| 23 | 0.0069 | 0.0109 | 0.650 | 0.704 | 0.434 |
| 24 | 0.0065 | 0.0112 | 0.650 | 0.704 | 0.412 |
| 25 | 0.0062 | 0.0116 | 0.650 | 0.704 | 0.404 |
| 26 | 0.0060 | 0.0118 | 0.650 | 0.704 | 0.409 |
| 27 | 0.0058 | 0.0120 | 0.650 | 0.704 | 0.410 |
| 28 | 0.0057 | 0.0121 | 0.650 | 0.704 | 0.401 |
| 29 | 0.0056 | 0.0121 | 0.650 | 0.704 | 0.400 |
| 30 | 0.0055 | 0.0121 | 0.650 | 0.704 | 0.400 |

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
  seed: 0
loss:
  kind: bce
select_metric: map_off
```
