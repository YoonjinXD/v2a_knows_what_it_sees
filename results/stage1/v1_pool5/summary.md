# Stage 1 v1: v1_pool5

Train 11,388 / val 765 clips (1,268 more train clips were held out for the old calibrations and not trained on); 21.09M trainable parameters; 12.3 min. Best epoch by val `offscreen_ap`.

## Best epoch (val)

| | mAP A | mAP V | mAP off | F1 A | F1 V | F1 off | P off | R off | clip acc off |
|---|---|---|---|---|---|---|---|---|---|
| v1_pool5 (epoch 7) | 0.580 | 0.656 | 0.380 | 0.573 | 0.564 | 0.414 | 0.448 | 0.386 | 0.408 |
| v0 zero-shot | 0.539 | 0.592 | 0.290 | 0.362 | 0.415 | 0.121 | 0.098 | 0.159 | 0.111 |

| | acc A | acc V | acc off | clip acc off |
|---|---|---|---|---|
| v1_pool5 (epoch 7) | 0.994 | 0.995 | 0.997 | 0.408 |
| v0 zero-shot | 0.991 | 0.994 | 0.993 | 0.111 |

Off-screen threshold (all classes; best off-screen F1 on val): O = σ(z_A)·(1−σ(z_V)) ≥ 0.513. Diagnostic head thresholds (best A / V F1): A ≥ -1.09 (p ≥ 0.251), V ≥ -1.36 (p ≥ 0.205). Tuned on val, so the thresholded numbers are a little optimistic.

Off-screen F1 and clip accuracy by clip slice:

| | F1 off: voice-over | F1 off: background music | F1 off: static image | F1 off: none of these | clip acc: voice-over | clip acc: background music | clip acc: static image | clip acc: none of these |
|---|---|---|---|---|---|---|---|---|
| v1_pool5 (epoch 7) | 0.618 | 0.328 | 0.488 | 0.297 | 0.373 | 0.252 | 0.321 | 0.469 |
| v0 zero-shot | 0.064 | 0.136 | 0.303 | 0.102 | 0.098 | 0.178 | 0.185 | 0.090 |

Per class: `per_class.csv`. Every epoch: `metrics.jsonl`. Val logits: `val_logits.npz`. Figures: `notebooks/03_v1_av_decoders.ipynb`.

## Learning curve (epoch 0 = untrained)

| epoch | train loss | val loss | mAP A | mAP V | off-screen AP (old) |
|---|---|---|---|---|---|
| 0 | – | 1.3228 | 0.020 | 0.013 | 0.003 |
| 1 | 0.0915 | 0.0412 | 0.329 | 0.515 | 0.281 |
| 2 | 0.0355 | 0.0326 | 0.504 | 0.611 | 0.316 |
| 3 | 0.0306 | 0.0311 | 0.530 | 0.643 | 0.320 |
| 4 | 0.0284 | 0.0311 | 0.558 | 0.649 | 0.352 |
| 5 | 0.0266 | 0.0316 | 0.579 | 0.659 | 0.363 |
| 6 | 0.0252 | 0.0302 | 0.585 | 0.647 | 0.352 |
| 7 | 0.0240 | 0.0307 | 0.580 | 0.656 | 0.369 |
| 8 | 0.0228 | 0.0298 | 0.576 | 0.667 | 0.366 |
| 9 | 0.0216 | 0.0306 | 0.589 | 0.671 | 0.361 |
| 10 | 0.0203 | 0.0309 | 0.587 | 0.652 | 0.339 |
| 11 | 0.0192 | 0.0315 | 0.590 | 0.666 | 0.332 |
| 12 | 0.0179 | 0.0317 | 0.586 | 0.663 | 0.342 |
| 13 | 0.0168 | 0.0324 | 0.579 | 0.664 | 0.341 |
| 14 | 0.0153 | 0.0334 | 0.573 | 0.651 | 0.327 |
| 15 | 0.0139 | 0.0346 | 0.585 | 0.670 | 0.332 |
| 16 | 0.0124 | 0.0355 | 0.572 | 0.659 | 0.316 |
| 17 | 0.0108 | 0.0374 | 0.577 | 0.658 | 0.324 |
| 18 | 0.0094 | 0.0385 | 0.574 | 0.649 | 0.320 |
| 19 | 0.0081 | 0.0404 | 0.569 | 0.651 | 0.315 |
| 20 | 0.0068 | 0.0422 | 0.562 | 0.644 | 0.311 |
| 21 | 0.0057 | 0.0435 | 0.567 | 0.646 | 0.310 |
| 22 | 0.0048 | 0.0455 | 0.558 | 0.651 | 0.325 |
| 23 | 0.0040 | 0.0472 | 0.553 | 0.653 | 0.314 |
| 24 | 0.0035 | 0.0486 | 0.558 | 0.654 | 0.321 |
| 25 | 0.0030 | 0.0497 | 0.561 | 0.655 | 0.322 |
| 26 | 0.0027 | 0.0506 | 0.561 | 0.653 | 0.314 |
| 27 | 0.0024 | 0.0510 | 0.563 | 0.654 | 0.320 |
| 28 | 0.0023 | 0.0513 | 0.561 | 0.651 | 0.319 |
| 29 | 0.0022 | 0.0514 | 0.561 | 0.655 | 0.319 |
| 30 | 0.0022 | 0.0515 | 0.560 | 0.655 | 0.319 |

## Config

```yaml
version: v1
embeddings: data/embeddings/pe-av-large
queries: head
template: mean
pool:
  audio: 5
  video: 6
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
  seed: 0
select_metric: offscreen_ap
calibration:
  holdout: 0.1
track:
  clips:
  - oRLzsvwP-0I_000030
  extra: 11
```
