# Stage 1 v1: v1_e10

Train 11,406 / val 765 / calibration hold-out 1,250 clips; 21.09M trainable parameters; 10.8 min. Best epoch by val `offscreen_ap`. Thresholds for best F1 are tuned on val, so treat them as optimistic.

## Best epoch (val)

| | map_a | map_v | offscreen_ap | offscreen_ap_given_audible | clip_offscreen_ap | best_f1_f1 | best_f1_precision | best_f1_recall |
|---|---|---|---|---|---|---|---|---|
| v1_e10 (epoch 7) | 0.602 | 0.673 | 0.368 | 0.784 | 0.773 | 0.402 | 0.467 | 0.353 |
| v0 zero-shot (template mean) | 0.539 | 0.592 | 0.055 | 0.686 | 0.477 | 0.000 | 0.000 | 0.000 |

| | offscreen_ap[voice_over] | offscreen_ap[background_music] | offscreen_ap[static_image] | offscreen_ap[no_flags] |
|---|---|---|---|---|
| v1_e10 (epoch 7) | 0.607 | 0.291 | 0.504 | 0.219 |
| v0 zero-shot (template mean) | 0.050 | 0.067 | 0.262 | 0.034 |

Best-F1 thresholds: A ≥ 0.60, V < 0.20. Per-class AP: `per_class.csv`. Every epoch: `metrics.jsonl`. The four calibrations of these logits (rank, global Platt, per-class Platt, clip z-score + Platt): [calib/summary.md](calib/summary.md). Figures: `notebooks/03_v1_av_decoders.ipynb`.

## Learning curve (epoch 0 = untrained)

| epoch | train loss | val loss | mAP A | mAP V | off-screen AP | given audible |
|---|---|---|---|---|---|---|
| 0 | – | 1.3082 | 0.022 | 0.013 | 0.003 | 0.419 |
| 1 | 0.0901 | 0.0388 | 0.382 | 0.490 | 0.261 | 0.731 |
| 2 | 0.0343 | 0.0312 | 0.540 | 0.622 | 0.359 | 0.782 |
| 3 | 0.0291 | 0.0299 | 0.567 | 0.640 | 0.363 | 0.792 |
| 4 | 0.0266 | 0.0296 | 0.580 | 0.648 | 0.353 | 0.782 |
| 5 | 0.0239 | 0.0288 | 0.603 | 0.672 | 0.356 | 0.797 |
| 6 | 0.0214 | 0.0288 | 0.607 | 0.671 | 0.367 | 0.780 |
| 7 | 0.0188 | 0.0292 | 0.602 | 0.673 | 0.368 | 0.784 |
| 8 | 0.0162 | 0.0301 | 0.593 | 0.668 | 0.353 | 0.778 |
| 9 | 0.0143 | 0.0308 | 0.588 | 0.674 | 0.348 | 0.778 |
| 10 | 0.0132 | 0.0310 | 0.586 | 0.672 | 0.351 | 0.779 |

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
