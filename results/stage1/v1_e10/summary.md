# Stage 1 v1: v1_e10

Train 11,406 / val 765 clips (1,250 more train clips were held out for the old calibrations and not trained on); 21.09M trainable parameters; 10.8 min. Best epoch by val `offscreen_ap`.

## Best epoch (val)

| | mAP A | mAP V | mAP off | F1 A | F1 V | F1 off | P off | R off | clip acc off |
|---|---|---|---|---|---|---|---|---|---|
| v1_e10 (epoch 7) | 0.602 | 0.673 | 0.401 | 0.590 | 0.592 | 0.412 | 0.466 | 0.369 | 0.412 |
| v0 zero-shot | 0.539 | 0.592 | 0.290 | 0.362 | 0.415 | 0.121 | 0.098 | 0.159 | 0.111 |

| | acc A | acc V | acc off | clip acc off |
|---|---|---|---|---|
| v1_e10 (epoch 7) | 0.994 | 0.996 | 0.997 | 0.412 |
| v0 zero-shot | 0.991 | 0.994 | 0.993 | 0.111 |

Off-screen threshold (all classes; best off-screen F1 on val): O = σ(z_A)·(1−σ(z_V)) ≥ 0.599. Diagnostic head thresholds (best A / V F1): A ≥ -0.21 (p ≥ 0.448), V ≥ -0.72 (p ≥ 0.326). Tuned on val, so the thresholded numbers are a little optimistic.

Off-screen F1 and clip accuracy by clip slice:

| | F1 off: voice-over | F1 off: background music | F1 off: static image | F1 off: none of these | clip acc: voice-over | clip acc: background music | clip acc: static image | clip acc: none of these |
|---|---|---|---|---|---|---|---|---|
| v1_e10 (epoch 7) | 0.616 | 0.354 | 0.526 | 0.274 | 0.366 | 0.233 | 0.370 | 0.478 |
| v0 zero-shot | 0.064 | 0.136 | 0.303 | 0.102 | 0.098 | 0.178 | 0.185 | 0.090 |

Per class: `per_class.csv`. Every epoch: `metrics.jsonl`. Val logits: `val_logits.npz`. Figures: `notebooks/03_v1_av_decoders.ipynb`.

## Learning curve (epoch 0 = untrained)

| epoch | train loss | val loss | mAP A | mAP V | off-screen AP (old) |
|---|---|---|---|---|---|
| 0 | – | 1.3082 | 0.022 | 0.013 | 0.003 |
| 1 | 0.0901 | 0.0388 | 0.382 | 0.490 | 0.261 |
| 2 | 0.0343 | 0.0312 | 0.540 | 0.622 | 0.359 |
| 3 | 0.0291 | 0.0299 | 0.567 | 0.640 | 0.363 |
| 4 | 0.0266 | 0.0296 | 0.580 | 0.648 | 0.353 |
| 5 | 0.0239 | 0.0288 | 0.603 | 0.672 | 0.356 |
| 6 | 0.0214 | 0.0288 | 0.607 | 0.671 | 0.367 |
| 7 | 0.0188 | 0.0292 | 0.602 | 0.673 | 0.368 |
| 8 | 0.0162 | 0.0301 | 0.593 | 0.668 | 0.353 |
| 9 | 0.0143 | 0.0308 | 0.588 | 0.674 | 0.348 |
| 10 | 0.0132 | 0.0310 | 0.586 | 0.672 | 0.351 |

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
select_metric: offscreen_ap
calibration:
  holdout: 0.1
track:
  clips:
  - oRLzsvwP-0I_000030
  extra: 11
```
