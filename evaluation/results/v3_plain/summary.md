# Stage 1 v3: v3_plain

Train 12,656 / val 765 clips; 11.47M trainable parameters; 3.2 min. Best epoch by val `map_off`.

## Best epoch (val)

| | mAP A | mAP V | mAP off | F1 A | F1 V | F1 off | P off | R off |
|---|---|---|---|---|---|---|---|---|
| v3_plain (epoch 6) | 0.605 | 0.668 | 0.433 | 0.591 | 0.565 | 0.442 | 0.492 | 0.401 |
| v0 zero-shot | 0.539 | 0.592 | 0.290 | 0.362 | 0.415 | 0.121 | 0.098 | 0.159 |

| | acc A | acc V | acc off |
|---|---|---|---|
| v3_plain (epoch 6) | 0.994 | 0.996 | 0.997 |
| v0 zero-shot | 0.991 | 0.994 | 0.993 |

Off-screen threshold (all classes; best off-screen F1 on val): O = σ(z_off) (the learned off-screen head) ≥ 0.364. Diagnostic head thresholds (best A / V F1): A ≥ -0.59 (p ≥ 0.356), V ≥ -0.96 (p ≥ 0.277). The product rule σ(z_A)·(1−σ(z_V)) on this run's own A and V would get mAP off 0.394, F1 off 0.426. Tuned on val, so the thresholded numbers are a little optimistic.

Off-screen F1 by clip slice:

| | F1 off: voice-over | F1 off: background music | F1 off: static image | F1 off: none of these |
|---|---|---|---|---|
| v3_plain (epoch 6) | 0.623 | 0.371 | 0.549 | 0.338 |
| v0 zero-shot | 0.064 | 0.136 | 0.303 | 0.102 |

Per class: `per_class.csv`. Every epoch: `metrics.jsonl`. Val logits: `val_logits.npz`. Figures: `method_b/notebooks/pe-av/02_v1_av_decoders.ipynb`.

## Learning curve (epoch 0 = untrained)

| epoch | train loss | val loss | mAP A | mAP V | mAP off |
|---|---|---|---|---|---|
| 0 | – | 0.0212 | 0.605 | 0.668 | 0.185 |
| 1 | 0.0074 | 0.0122 | 0.605 | 0.668 | 0.417 |
| 2 | 0.0054 | 0.0118 | 0.605 | 0.668 | 0.424 |
| 3 | 0.0053 | 0.0125 | 0.605 | 0.668 | 0.419 |
| 4 | 0.0051 | 0.0117 | 0.605 | 0.668 | 0.417 |
| 5 | 0.0050 | 0.0125 | 0.605 | 0.668 | 0.425 |
| 6 | 0.0050 | 0.0125 | 0.605 | 0.668 | 0.433 |
| 7 | 0.0049 | 0.0128 | 0.605 | 0.668 | 0.425 |
| 8 | 0.0049 | 0.0131 | 0.605 | 0.668 | 0.416 |
| 9 | 0.0048 | 0.0124 | 0.605 | 0.668 | 0.430 |
| 10 | 0.0047 | 0.0125 | 0.605 | 0.668 | 0.423 |
| 11 | 0.0047 | 0.0135 | 0.605 | 0.668 | 0.413 |
| 12 | 0.0046 | 0.0138 | 0.605 | 0.668 | 0.428 |
| 13 | 0.0046 | 0.0128 | 0.605 | 0.668 | 0.415 |
| 14 | 0.0045 | 0.0136 | 0.605 | 0.668 | 0.428 |
| 15 | 0.0045 | 0.0128 | 0.605 | 0.668 | 0.428 |
| 16 | 0.0044 | 0.0129 | 0.605 | 0.668 | 0.426 |
| 17 | 0.0043 | 0.0138 | 0.605 | 0.668 | 0.431 |
| 18 | 0.0042 | 0.0125 | 0.605 | 0.668 | 0.422 |
| 19 | 0.0041 | 0.0138 | 0.605 | 0.668 | 0.422 |
| 20 | 0.0039 | 0.0140 | 0.605 | 0.668 | 0.416 |
| 21 | 0.0038 | 0.0148 | 0.605 | 0.668 | 0.415 |
| 22 | 0.0036 | 0.0147 | 0.605 | 0.668 | 0.417 |
| 23 | 0.0035 | 0.0152 | 0.605 | 0.668 | 0.414 |
| 24 | 0.0033 | 0.0153 | 0.605 | 0.668 | 0.414 |
| 25 | 0.0031 | 0.0159 | 0.605 | 0.668 | 0.409 |
| 26 | 0.0030 | 0.0163 | 0.605 | 0.668 | 0.408 |
| 27 | 0.0029 | 0.0170 | 0.605 | 0.668 | 0.404 |
| 28 | 0.0027 | 0.0171 | 0.605 | 0.668 | 0.401 |
| 29 | 0.0027 | 0.0172 | 0.605 | 0.668 | 0.405 |
| 30 | 0.0027 | 0.0172 | 0.605 | 0.668 | 0.405 |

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
  insample_run: v1_base_r2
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
augment:
  mixup: 0.0
select_metric: map_off
```
