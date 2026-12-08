# Stage 1 v3: v3_plain_s1

Train 12,656 / val 765 clips; 11.47M trainable parameters; 3.5 min. Best epoch by val `map_off`.

## Best epoch (val)

| | mAP A | mAP V | mAP off | F1 A | F1 V | F1 off | P off | R off |
|---|---|---|---|---|---|---|---|---|
| v3_plain_s1 (epoch 12) | 0.605 | 0.668 | 0.435 | 0.591 | 0.565 | 0.433 | 0.428 | 0.438 |
| v0 zero-shot | 0.539 | 0.592 | 0.290 | 0.362 | 0.415 | 0.121 | 0.098 | 0.159 |

| | acc A | acc V | acc off |
|---|---|---|---|
| v3_plain_s1 (epoch 12) | 0.994 | 0.996 | 0.996 |
| v0 zero-shot | 0.991 | 0.994 | 0.993 |

Off-screen threshold (all classes; best off-screen F1 on val): O = σ(z_off) (the learned off-screen head) ≥ 0.414. Diagnostic head thresholds (best A / V F1): A ≥ -0.59 (p ≥ 0.356), V ≥ -0.96 (p ≥ 0.277). The product rule σ(z_A)·(1−σ(z_V)) on this run's own A and V would get mAP off 0.394, F1 off 0.426. Tuned on val, so the thresholded numbers are a little optimistic.

Off-screen F1 by clip slice:

| | F1 off: voice-over | F1 off: background music | F1 off: static image | F1 off: none of these |
|---|---|---|---|---|
| v3_plain_s1 (epoch 12) | 0.614 | 0.373 | 0.590 | 0.318 |
| v0 zero-shot | 0.064 | 0.136 | 0.303 | 0.102 |

Per class: `per_class.csv`. Every epoch: `metrics.jsonl`. Val logits: `val_logits.npz`. Figures: `method_b/notebooks/pe-av/02_v1_av_decoders.ipynb`.

## Learning curve (epoch 0 = untrained)

| epoch | train loss | val loss | mAP A | mAP V | mAP off |
|---|---|---|---|---|---|
| 0 | – | 0.0218 | 0.605 | 0.668 | 0.107 |
| 1 | 0.0074 | 0.0125 | 0.605 | 0.668 | 0.407 |
| 2 | 0.0055 | 0.0132 | 0.605 | 0.668 | 0.415 |
| 3 | 0.0052 | 0.0127 | 0.605 | 0.668 | 0.416 |
| 4 | 0.0051 | 0.0119 | 0.605 | 0.668 | 0.421 |
| 5 | 0.0050 | 0.0117 | 0.605 | 0.668 | 0.424 |
| 6 | 0.0049 | 0.0126 | 0.605 | 0.668 | 0.422 |
| 7 | 0.0049 | 0.0128 | 0.605 | 0.668 | 0.426 |
| 8 | 0.0048 | 0.0136 | 0.605 | 0.668 | 0.426 |
| 9 | 0.0048 | 0.0135 | 0.605 | 0.668 | 0.424 |
| 10 | 0.0047 | 0.0126 | 0.605 | 0.668 | 0.426 |
| 11 | 0.0046 | 0.0130 | 0.605 | 0.668 | 0.425 |
| 12 | 0.0046 | 0.0127 | 0.605 | 0.668 | 0.435 |
| 13 | 0.0045 | 0.0129 | 0.605 | 0.668 | 0.417 |
| 14 | 0.0045 | 0.0124 | 0.605 | 0.668 | 0.421 |
| 15 | 0.0044 | 0.0122 | 0.605 | 0.668 | 0.428 |
| 16 | 0.0043 | 0.0129 | 0.605 | 0.668 | 0.420 |
| 17 | 0.0042 | 0.0139 | 0.605 | 0.668 | 0.425 |
| 18 | 0.0041 | 0.0142 | 0.605 | 0.668 | 0.422 |
| 19 | 0.0040 | 0.0135 | 0.605 | 0.668 | 0.427 |
| 20 | 0.0038 | 0.0140 | 0.605 | 0.668 | 0.419 |
| 21 | 0.0037 | 0.0143 | 0.605 | 0.668 | 0.411 |
| 22 | 0.0035 | 0.0148 | 0.605 | 0.668 | 0.413 |
| 23 | 0.0033 | 0.0160 | 0.605 | 0.668 | 0.416 |
| 24 | 0.0031 | 0.0162 | 0.605 | 0.668 | 0.412 |
| 25 | 0.0029 | 0.0165 | 0.605 | 0.668 | 0.408 |
| 26 | 0.0027 | 0.0171 | 0.605 | 0.668 | 0.416 |
| 27 | 0.0026 | 0.0173 | 0.605 | 0.668 | 0.408 |
| 28 | 0.0026 | 0.0176 | 0.605 | 0.668 | 0.411 |
| 29 | 0.0025 | 0.0175 | 0.605 | 0.668 | 0.406 |
| 30 | 0.0025 | 0.0176 | 0.605 | 0.668 | 0.406 |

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
  seed: 1
loss:
  kind: bce
augment:
  mixup: 0.0
select_metric: map_off
```
