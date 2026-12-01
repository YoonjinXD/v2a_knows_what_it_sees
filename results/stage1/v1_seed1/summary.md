# Stage 1 v1: v1_seed1

Train 11,401 / val 765 / calibration hold-out 1,255 clips; 21.09M trainable parameters; 18.1 min. Best epoch by val `offscreen_ap`. Thresholds for best F1 are tuned on val, so treat them as optimistic.

## Best epoch (val)

| | map_a | map_v | offscreen_ap | offscreen_ap_given_audible | clip_offscreen_ap | best_f1_f1 | best_f1_precision | best_f1_recall |
|---|---|---|---|---|---|---|---|---|
| v1_seed1 (epoch 10) | 0.594 | 0.667 | 0.373 | 0.780 | 0.776 | 0.419 | 0.469 | 0.379 |
| v0 zero-shot (template mean) | 0.539 | 0.592 | 0.055 | 0.686 | 0.477 | 0.000 | 0.000 | 0.000 |

| | offscreen_ap[voice_over] | offscreen_ap[background_music] | offscreen_ap[static_image] | offscreen_ap[no_flags] |
|---|---|---|---|---|
| v1_seed1 (epoch 10) | 0.599 | 0.297 | 0.512 | 0.219 |
| v0 zero-shot (template mean) | 0.050 | 0.067 | 0.262 | 0.034 |

Best-F1 thresholds: A ≥ 0.70, V < 0.30. Per-class AP: `per_class.csv`. Every epoch: `metrics.jsonl`. The four calibrations of these logits (rank, global Platt, per-class Platt, clip z-score + Platt): [calib/summary.md](calib/summary.md). Figures: `notebooks/03_v1_av_decoders.ipynb`.

## Learning curve (epoch 0 = untrained)

| epoch | train loss | val loss | mAP A | mAP V | off-screen AP | given audible |
|---|---|---|---|---|---|---|
| 0 | – | 1.2334 | 0.014 | 0.012 | 0.002 | 0.410 |
| 1 | 0.0883 | 0.0391 | 0.393 | 0.472 | 0.312 | 0.742 |
| 2 | 0.0341 | 0.0317 | 0.533 | 0.626 | 0.356 | 0.788 |
| 3 | 0.0294 | 0.0304 | 0.575 | 0.633 | 0.368 | 0.780 |
| 4 | 0.0270 | 0.0300 | 0.577 | 0.639 | 0.343 | 0.791 |
| 5 | 0.0252 | 0.0293 | 0.590 | 0.653 | 0.363 | 0.785 |
| 6 | 0.0240 | 0.0302 | 0.588 | 0.662 | 0.351 | 0.776 |
| 7 | 0.0227 | 0.0302 | 0.597 | 0.656 | 0.367 | 0.771 |
| 8 | 0.0214 | 0.0309 | 0.597 | 0.661 | 0.331 | 0.770 |
| 9 | 0.0201 | 0.0309 | 0.592 | 0.658 | 0.364 | 0.777 |
| 10 | 0.0187 | 0.0316 | 0.594 | 0.667 | 0.373 | 0.780 |
| 11 | 0.0173 | 0.0328 | 0.587 | 0.651 | 0.339 | 0.773 |
| 12 | 0.0158 | 0.0324 | 0.594 | 0.656 | 0.341 | 0.767 |
| 13 | 0.0142 | 0.0349 | 0.579 | 0.660 | 0.340 | 0.757 |
| 14 | 0.0127 | 0.0355 | 0.584 | 0.656 | 0.336 | 0.764 |
| 15 | 0.0111 | 0.0378 | 0.568 | 0.659 | 0.342 | 0.753 |
| 16 | 0.0095 | 0.0390 | 0.566 | 0.656 | 0.313 | 0.762 |
| 17 | 0.0080 | 0.0413 | 0.575 | 0.654 | 0.334 | 0.766 |
| 18 | 0.0066 | 0.0429 | 0.571 | 0.644 | 0.348 | 0.758 |
| 19 | 0.0055 | 0.0453 | 0.566 | 0.641 | 0.327 | 0.759 |
| 20 | 0.0043 | 0.0474 | 0.563 | 0.629 | 0.337 | 0.762 |
| 21 | 0.0035 | 0.0493 | 0.578 | 0.635 | 0.336 | 0.757 |
| 22 | 0.0028 | 0.0514 | 0.575 | 0.637 | 0.340 | 0.761 |
| 23 | 0.0023 | 0.0532 | 0.568 | 0.630 | 0.327 | 0.756 |
| 24 | 0.0019 | 0.0550 | 0.566 | 0.628 | 0.334 | 0.757 |
| 25 | 0.0016 | 0.0559 | 0.569 | 0.633 | 0.333 | 0.757 |
| 26 | 0.0014 | 0.0573 | 0.569 | 0.634 | 0.332 | 0.754 |
| 27 | 0.0013 | 0.0578 | 0.567 | 0.633 | 0.337 | 0.754 |
| 28 | 0.0012 | 0.0581 | 0.570 | 0.632 | 0.337 | 0.753 |
| 29 | 0.0012 | 0.0583 | 0.568 | 0.632 | 0.335 | 0.753 |
| 30 | 0.0012 | 0.0583 | 0.568 | 0.631 | 0.335 | 0.753 |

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
  epochs: 30
  batch_size: 64
  lr: 0.0005
  weight_decay: 0.05
  warmup_epochs: 1
  grad_clip: 1.0
  seed: 1
select_metric: offscreen_ap
calibration:
  holdout: 0.1
track:
  clips:
  - oRLzsvwP-0I_000030
  extra: 11
```
