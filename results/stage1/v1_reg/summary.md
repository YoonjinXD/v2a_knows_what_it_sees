# Stage 1 v1: v1_reg

Train 11,398 / val 765 / calibration hold-out 1,258 clips; 21.09M trainable parameters; 18.7 min. Best epoch by val `offscreen_ap`. Thresholds for best F1 are tuned on val, so treat them as optimistic.

## Best epoch (val)

| | map_a | map_v | offscreen_ap | offscreen_ap_given_audible | clip_offscreen_ap | best_f1_f1 | best_f1_precision | best_f1_recall |
|---|---|---|---|---|---|---|---|---|
| v1_reg (epoch 7) | 0.605 | 0.664 | 0.387 | 0.780 | 0.794 | 0.419 | 0.420 | 0.419 |
| v0 zero-shot (template mean) | 0.539 | 0.592 | 0.055 | 0.686 | 0.477 | 0.000 | 0.000 | 0.000 |

| | offscreen_ap[voice_over] | offscreen_ap[background_music] | offscreen_ap[static_image] | offscreen_ap[no_flags] |
|---|---|---|---|---|
| v1_reg (epoch 7) | 0.601 | 0.309 | 0.479 | 0.255 |
| v0 zero-shot (template mean) | 0.050 | 0.067 | 0.262 | 0.034 |

Best-F1 thresholds: A ≥ 0.50, V < 0.20. Per-class AP: `per_class.csv`. Every epoch: `metrics.jsonl`. The four calibrations of these logits (rank, global Platt, per-class Platt, clip z-score + Platt): [calib/summary.md](calib/summary.md). Figures: `notebooks/03_v1_av_decoders.ipynb`.

## Learning curve (epoch 0 = untrained)

| epoch | train loss | val loss | mAP A | mAP V | off-screen AP | given audible |
|---|---|---|---|---|---|---|
| 0 | – | 1.3082 | 0.022 | 0.013 | 0.003 | 0.419 |
| 1 | 0.0934 | 0.0405 | 0.363 | 0.477 | 0.278 | 0.742 |
| 2 | 0.0354 | 0.0321 | 0.519 | 0.616 | 0.353 | 0.790 |
| 3 | 0.0305 | 0.0307 | 0.564 | 0.629 | 0.344 | 0.797 |
| 4 | 0.0283 | 0.0309 | 0.569 | 0.635 | 0.356 | 0.788 |
| 5 | 0.0271 | 0.0303 | 0.593 | 0.646 | 0.356 | 0.798 |
| 6 | 0.0256 | 0.0297 | 0.605 | 0.660 | 0.359 | 0.790 |
| 7 | 0.0246 | 0.0293 | 0.605 | 0.664 | 0.387 | 0.780 |
| 8 | 0.0234 | 0.0300 | 0.588 | 0.673 | 0.360 | 0.793 |
| 9 | 0.0226 | 0.0302 | 0.601 | 0.663 | 0.359 | 0.786 |
| 10 | 0.0216 | 0.0306 | 0.600 | 0.668 | 0.359 | 0.784 |
| 11 | 0.0205 | 0.0311 | 0.594 | 0.668 | 0.349 | 0.784 |
| 12 | 0.0194 | 0.0314 | 0.601 | 0.669 | 0.350 | 0.781 |
| 13 | 0.0184 | 0.0326 | 0.588 | 0.669 | 0.329 | 0.777 |
| 14 | 0.0173 | 0.0330 | 0.587 | 0.669 | 0.333 | 0.792 |
| 15 | 0.0161 | 0.0335 | 0.597 | 0.665 | 0.339 | 0.772 |
| 16 | 0.0150 | 0.0344 | 0.586 | 0.676 | 0.318 | 0.778 |
| 17 | 0.0139 | 0.0353 | 0.584 | 0.664 | 0.331 | 0.780 |
| 18 | 0.0128 | 0.0362 | 0.580 | 0.664 | 0.339 | 0.778 |
| 19 | 0.0115 | 0.0373 | 0.588 | 0.669 | 0.321 | 0.779 |
| 20 | 0.0105 | 0.0383 | 0.581 | 0.674 | 0.314 | 0.775 |
| 21 | 0.0094 | 0.0400 | 0.576 | 0.663 | 0.323 | 0.769 |
| 22 | 0.0086 | 0.0413 | 0.575 | 0.670 | 0.321 | 0.774 |
| 23 | 0.0079 | 0.0416 | 0.577 | 0.663 | 0.315 | 0.775 |
| 24 | 0.0072 | 0.0429 | 0.577 | 0.661 | 0.315 | 0.771 |
| 25 | 0.0067 | 0.0435 | 0.578 | 0.665 | 0.318 | 0.774 |
| 26 | 0.0062 | 0.0445 | 0.574 | 0.663 | 0.318 | 0.775 |
| 27 | 0.0060 | 0.0447 | 0.572 | 0.666 | 0.317 | 0.774 |
| 28 | 0.0057 | 0.0449 | 0.573 | 0.663 | 0.319 | 0.775 |
| 29 | 0.0056 | 0.0450 | 0.573 | 0.659 | 0.319 | 0.774 |
| 30 | 0.0056 | 0.0450 | 0.573 | 0.664 | 0.319 | 0.775 |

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
  dropout: 0.3
train:
  epochs: 30
  batch_size: 64
  lr: 0.0005
  weight_decay: 0.1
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
