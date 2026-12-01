# Stage 1 v1: v1_small

Train 11,372 / val 765 / calibration hold-out 1,284 clips; 4.25M trainable parameters; 12.6 min. Best epoch by val `offscreen_ap`. Thresholds for best F1 are tuned on val, so treat them as optimistic.

## Best epoch (val)

| | map_a | map_v | offscreen_ap | offscreen_ap_given_audible | clip_offscreen_ap | best_f1_f1 | best_f1_precision | best_f1_recall |
|---|---|---|---|---|---|---|---|---|
| v1_small (epoch 3) | 0.529 | 0.636 | 0.367 | 0.809 | 0.782 | 0.402 | 0.452 | 0.363 |
| v0 zero-shot (template mean) | 0.539 | 0.592 | 0.055 | 0.686 | 0.477 | 0.000 | 0.000 | 0.000 |

| | offscreen_ap[voice_over] | offscreen_ap[background_music] | offscreen_ap[static_image] | offscreen_ap[no_flags] |
|---|---|---|---|---|
| v1_small (epoch 3) | 0.583 | 0.299 | 0.520 | 0.232 |
| v0 zero-shot (template mean) | 0.050 | 0.067 | 0.262 | 0.034 |

Best-F1 thresholds: A ≥ 0.50, V < 0.25. Per-class AP: `per_class.csv`. Every epoch: `metrics.jsonl`. The four calibrations of these logits (rank, global Platt, per-class Platt, clip z-score + Platt): [calib/summary.md](calib/summary.md). Figures: `notebooks/03_v1_av_decoders.ipynb`.

## Learning curve (epoch 0 = untrained)

| epoch | train loss | val loss | mAP A | mAP V | off-screen AP | given audible |
|---|---|---|---|---|---|---|
| 0 | – | 1.1586 | 0.018 | 0.012 | 0.006 | 0.484 |
| 1 | 0.1059 | 0.0443 | 0.232 | 0.342 | 0.247 | 0.733 |
| 2 | 0.0378 | 0.0326 | 0.482 | 0.591 | 0.338 | 0.776 |
| 3 | 0.0312 | 0.0303 | 0.529 | 0.636 | 0.367 | 0.809 |
| 4 | 0.0286 | 0.0303 | 0.553 | 0.635 | 0.359 | 0.800 |
| 5 | 0.0268 | 0.0296 | 0.574 | 0.637 | 0.353 | 0.781 |
| 6 | 0.0254 | 0.0298 | 0.574 | 0.652 | 0.352 | 0.786 |
| 7 | 0.0241 | 0.0294 | 0.576 | 0.665 | 0.352 | 0.781 |
| 8 | 0.0229 | 0.0301 | 0.585 | 0.663 | 0.363 | 0.792 |
| 9 | 0.0217 | 0.0303 | 0.575 | 0.664 | 0.349 | 0.783 |
| 10 | 0.0205 | 0.0309 | 0.579 | 0.661 | 0.343 | 0.786 |
| 11 | 0.0193 | 0.0315 | 0.574 | 0.667 | 0.316 | 0.779 |
| 12 | 0.0181 | 0.0319 | 0.588 | 0.663 | 0.325 | 0.772 |
| 13 | 0.0169 | 0.0328 | 0.578 | 0.662 | 0.329 | 0.764 |
| 14 | 0.0157 | 0.0339 | 0.582 | 0.655 | 0.324 | 0.765 |
| 15 | 0.0146 | 0.0347 | 0.570 | 0.650 | 0.310 | 0.767 |
| 16 | 0.0134 | 0.0357 | 0.560 | 0.654 | 0.310 | 0.767 |
| 17 | 0.0123 | 0.0368 | 0.560 | 0.651 | 0.311 | 0.772 |
| 18 | 0.0113 | 0.0384 | 0.549 | 0.654 | 0.312 | 0.764 |
| 19 | 0.0103 | 0.0394 | 0.560 | 0.664 | 0.307 | 0.772 |
| 20 | 0.0094 | 0.0406 | 0.548 | 0.652 | 0.291 | 0.766 |
| 21 | 0.0085 | 0.0421 | 0.540 | 0.661 | 0.298 | 0.760 |
| 22 | 0.0078 | 0.0433 | 0.546 | 0.648 | 0.293 | 0.756 |
| 23 | 0.0072 | 0.0445 | 0.540 | 0.652 | 0.298 | 0.763 |
| 24 | 0.0067 | 0.0454 | 0.543 | 0.651 | 0.291 | 0.761 |
| 25 | 0.0062 | 0.0459 | 0.547 | 0.647 | 0.294 | 0.761 |
| 26 | 0.0058 | 0.0469 | 0.540 | 0.647 | 0.289 | 0.758 |
| 27 | 0.0057 | 0.0474 | 0.540 | 0.647 | 0.291 | 0.758 |
| 28 | 0.0054 | 0.0475 | 0.539 | 0.646 | 0.289 | 0.759 |
| 29 | 0.0053 | 0.0477 | 0.540 | 0.649 | 0.290 | 0.759 |
| 30 | 0.0053 | 0.0477 | 0.540 | 0.647 | 0.290 | 0.758 |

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
  d_model: 256
  layers: 1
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
select_metric: offscreen_ap
calibration:
  holdout: 0.1
track:
  clips:
  - oRLzsvwP-0I_000030
  extra: 11
```
