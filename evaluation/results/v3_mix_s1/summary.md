# Stage 1 v3: v3_mix_s1

Train 12,656 / val 765 clips; 11.47M trainable parameters; 3.6 min. Best epoch by val `map_off`.

## Best epoch (val)

| | mAP A | mAP V | mAP off | F1 A | F1 V | F1 off | P off | R off |
|---|---|---|---|---|---|---|---|---|
| v3_mix_s1 (epoch 12) | 0.650 | 0.704 | 0.522 | 0.628 | 0.616 | 0.471 | 0.472 | 0.471 |
| v0 zero-shot | 0.539 | 0.592 | 0.290 | 0.362 | 0.415 | 0.121 | 0.098 | 0.159 |

| | acc A | acc V | acc off |
|---|---|---|---|
| v3_mix_s1 (epoch 12) | 0.995 | 0.997 | 0.997 |
| v0 zero-shot | 0.991 | 0.994 | 0.993 |

Off-screen threshold (all classes; best off-screen F1 on val): O = σ(z_off) (the learned off-screen head) ≥ 0.253. Diagnostic head thresholds (best A / V F1): A ≥ -0.96 (p ≥ 0.276), V ≥ -0.62 (p ≥ 0.349). The product rule σ(z_A)·(1−σ(z_V)) on this run's own A and V would get mAP off 0.432, F1 off 0.430. Tuned on val, so the thresholded numbers are a little optimistic.

Off-screen F1 by clip slice:

| | F1 off: voice-over | F1 off: background music | F1 off: static image | F1 off: none of these |
|---|---|---|---|---|
| v3_mix_s1 (epoch 12) | 0.639 | 0.414 | 0.586 | 0.373 |
| v0 zero-shot | 0.064 | 0.136 | 0.303 | 0.102 |

Per class: `per_class.csv`. Every epoch: `metrics.jsonl`. Val logits: `val_logits.npz`. Figures: `method_b/notebooks/pe-av/02_v1_av_decoders.ipynb`.

## Learning curve (epoch 0 = untrained)

| epoch | train loss | val loss | mAP A | mAP V | mAP off |
|---|---|---|---|---|---|
| 0 | – | 0.0217 | 0.650 | 0.704 | 0.094 |
| 1 | 0.0122 | 0.0098 | 0.650 | 0.704 | 0.465 |
| 2 | 0.0108 | 0.0094 | 0.650 | 0.704 | 0.478 |
| 3 | 0.0105 | 0.0095 | 0.650 | 0.704 | 0.497 |
| 4 | 0.0104 | 0.0092 | 0.650 | 0.704 | 0.486 |
| 5 | 0.0101 | 0.0093 | 0.650 | 0.704 | 0.494 |
| 6 | 0.0101 | 0.0092 | 0.650 | 0.704 | 0.494 |
| 7 | 0.0101 | 0.0093 | 0.650 | 0.704 | 0.505 |
| 8 | 0.0101 | 0.0092 | 0.650 | 0.704 | 0.499 |
| 9 | 0.0101 | 0.0094 | 0.650 | 0.704 | 0.501 |
| 10 | 0.0100 | 0.0092 | 0.650 | 0.704 | 0.493 |
| 11 | 0.0099 | 0.0091 | 0.650 | 0.704 | 0.498 |
| 12 | 0.0098 | 0.0092 | 0.650 | 0.704 | 0.522 |
| 13 | 0.0098 | 0.0091 | 0.650 | 0.704 | 0.514 |
| 14 | 0.0097 | 0.0093 | 0.650 | 0.704 | 0.512 |
| 15 | 0.0096 | 0.0093 | 0.650 | 0.704 | 0.502 |
| 16 | 0.0095 | 0.0094 | 0.650 | 0.704 | 0.495 |
| 17 | 0.0095 | 0.0094 | 0.650 | 0.704 | 0.490 |
| 18 | 0.0093 | 0.0092 | 0.650 | 0.704 | 0.493 |
| 19 | 0.0092 | 0.0094 | 0.650 | 0.704 | 0.483 |
| 20 | 0.0091 | 0.0093 | 0.650 | 0.704 | 0.479 |
| 21 | 0.0089 | 0.0096 | 0.650 | 0.704 | 0.466 |
| 22 | 0.0088 | 0.0097 | 0.650 | 0.704 | 0.470 |
| 23 | 0.0086 | 0.0097 | 0.650 | 0.704 | 0.466 |
| 24 | 0.0083 | 0.0098 | 0.650 | 0.704 | 0.454 |
| 25 | 0.0083 | 0.0100 | 0.650 | 0.704 | 0.451 |
| 26 | 0.0081 | 0.0102 | 0.650 | 0.704 | 0.445 |
| 27 | 0.0079 | 0.0103 | 0.650 | 0.704 | 0.446 |
| 28 | 0.0079 | 0.0103 | 0.650 | 0.704 | 0.448 |
| 29 | 0.0078 | 0.0103 | 0.650 | 0.704 | 0.453 |
| 30 | 0.0078 | 0.0103 | 0.650 | 0.704 | 0.452 |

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
augment:
  mixup: 0.4
select_metric: map_off
```
