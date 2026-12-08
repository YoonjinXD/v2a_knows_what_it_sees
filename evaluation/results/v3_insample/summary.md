# Stage 1 v3: v3_insample

Train 12,656 / val 765 clips; 11.47M trainable parameters; 3.1 min. Best epoch by val `map_off`.

## Best epoch (val)

| | mAP A | mAP V | mAP off | F1 A | F1 V | F1 off | P off | R off |
|---|---|---|---|---|---|---|---|---|
| v3_insample (epoch 18) | 0.610 | 0.680 | 0.485 | 0.595 | 0.580 | 0.476 | 0.442 | 0.514 |
| v0 zero-shot | 0.539 | 0.592 | 0.290 | 0.362 | 0.415 | 0.121 | 0.098 | 0.159 |

| | acc A | acc V | acc off |
|---|---|---|---|
| v3_insample (epoch 18) | 0.994 | 0.996 | 0.996 |
| v0 zero-shot | 0.991 | 0.994 | 0.993 |

Off-screen threshold (all classes; best off-screen F1 on val): O = σ(z_off) (the learned off-screen head) ≥ 0.262. Diagnostic head thresholds (best A / V F1): A ≥ -0.65 (p ≥ 0.342), V ≥ -1.04 (p ≥ 0.261). The product rule σ(z_A)·(1−σ(z_V)) on this run's own A and V would get mAP off 0.410, F1 off 0.406. Tuned on val, so the thresholded numbers are a little optimistic.

Off-screen F1 by clip slice:

| | F1 off: voice-over | F1 off: background music | F1 off: static image | F1 off: none of these |
|---|---|---|---|---|
| v3_insample (epoch 18) | 0.640 | 0.412 | 0.571 | 0.394 |
| v0 zero-shot | 0.064 | 0.136 | 0.303 | 0.102 |

Per class: `per_class.csv`. Every epoch: `metrics.jsonl`. Val logits: `val_logits.npz`. Figures: `method_b/notebooks/pe-av/02_v1_av_decoders.ipynb`.

## Learning curve (epoch 0 = untrained)

| epoch | train loss | val loss | mAP A | mAP V | mAP off |
|---|---|---|---|---|---|
| 0 | – | 0.0212 | 0.610 | 0.680 | 0.161 |
| 1 | 0.0095 | 0.0109 | 0.610 | 0.680 | 0.426 |
| 2 | 0.0074 | 0.0107 | 0.610 | 0.680 | 0.445 |
| 3 | 0.0071 | 0.0105 | 0.610 | 0.680 | 0.457 |
| 4 | 0.0070 | 0.0102 | 0.610 | 0.680 | 0.437 |
| 5 | 0.0069 | 0.0101 | 0.610 | 0.680 | 0.452 |
| 6 | 0.0069 | 0.0103 | 0.610 | 0.680 | 0.468 |
| 7 | 0.0067 | 0.0103 | 0.610 | 0.680 | 0.451 |
| 8 | 0.0067 | 0.0104 | 0.610 | 0.680 | 0.446 |
| 9 | 0.0067 | 0.0099 | 0.610 | 0.680 | 0.464 |
| 10 | 0.0066 | 0.0105 | 0.610 | 0.680 | 0.460 |
| 11 | 0.0065 | 0.0106 | 0.610 | 0.680 | 0.457 |
| 12 | 0.0065 | 0.0101 | 0.610 | 0.680 | 0.467 |
| 13 | 0.0064 | 0.0102 | 0.610 | 0.680 | 0.464 |
| 14 | 0.0064 | 0.0103 | 0.610 | 0.680 | 0.480 |
| 15 | 0.0063 | 0.0099 | 0.610 | 0.680 | 0.462 |
| 16 | 0.0062 | 0.0102 | 0.610 | 0.680 | 0.467 |
| 17 | 0.0061 | 0.0108 | 0.610 | 0.680 | 0.477 |
| 18 | 0.0060 | 0.0103 | 0.610 | 0.680 | 0.485 |
| 19 | 0.0058 | 0.0113 | 0.610 | 0.680 | 0.456 |
| 20 | 0.0057 | 0.0110 | 0.610 | 0.680 | 0.458 |
| 21 | 0.0055 | 0.0118 | 0.610 | 0.680 | 0.469 |
| 22 | 0.0052 | 0.0116 | 0.610 | 0.680 | 0.451 |
| 23 | 0.0050 | 0.0122 | 0.610 | 0.680 | 0.451 |
| 24 | 0.0048 | 0.0123 | 0.610 | 0.680 | 0.449 |
| 25 | 0.0045 | 0.0128 | 0.610 | 0.680 | 0.434 |
| 26 | 0.0043 | 0.0129 | 0.610 | 0.680 | 0.428 |
| 27 | 0.0042 | 0.0134 | 0.610 | 0.680 | 0.433 |
| 28 | 0.0040 | 0.0136 | 0.610 | 0.680 | 0.429 |
| 29 | 0.0040 | 0.0136 | 0.610 | 0.680 | 0.429 |
| 30 | 0.0039 | 0.0136 | 0.610 | 0.680 | 0.428 |

## Config

```yaml
version: v3
embeddings: data/embeddings/pe-av-large
template: mean
answers:
  source: insample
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
