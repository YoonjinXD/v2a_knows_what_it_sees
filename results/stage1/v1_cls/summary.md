# Stage 1 v1: v1_cls

Train 11,383 / val 765 clips (1,273 more train clips were held out for the old calibrations and not trained on); 21.09M trainable parameters; 15.0 min. Best epoch by val `offscreen_ap`.

## Best epoch (val)

| | mAP A | mAP V | mAP off | F1 A | F1 V | F1 off | P off | R off | clip acc off |
|---|---|---|---|---|---|---|---|---|---|
| v1_cls (epoch 8) | 0.546 | 0.605 | 0.351 | 0.569 | 0.555 | 0.413 | 0.531 | 0.338 | 0.456 |
| v0 zero-shot | 0.539 | 0.592 | 0.290 | 0.362 | 0.415 | 0.121 | 0.098 | 0.159 | 0.111 |

| | acc A | acc V | acc off | clip acc off |
|---|---|---|---|---|
| v1_cls (epoch 8) | 0.993 | 0.996 | 0.997 | 0.456 |
| v0 zero-shot | 0.991 | 0.994 | 0.993 | 0.111 |

Off-screen threshold (all classes; best off-screen F1 on val): O = σ(z_A)·(1−σ(z_V)) ≥ 0.585. Diagnostic head thresholds (best A / V F1): A ≥ -0.93 (p ≥ 0.283), V ≥ -1.01 (p ≥ 0.266). Tuned on val, so the thresholded numbers are a little optimistic.

Off-screen F1 and clip accuracy by clip slice:

| | F1 off: voice-over | F1 off: background music | F1 off: static image | F1 off: none of these | clip acc: voice-over | clip acc: background music | clip acc: static image | clip acc: none of these |
|---|---|---|---|---|---|---|---|---|
| v1_cls (epoch 8) | 0.642 | 0.303 | 0.455 | 0.293 | 0.431 | 0.282 | 0.272 | 0.538 |
| v0 zero-shot | 0.064 | 0.136 | 0.303 | 0.102 | 0.098 | 0.178 | 0.185 | 0.090 |

Per class: `per_class.csv`. Every epoch: `metrics.jsonl`. Val logits: `val_logits.npz`. Figures: `notebooks/03_v1_av_decoders.ipynb`.

## Learning curve (epoch 0 = untrained)

| epoch | train loss | val loss | mAP A | mAP V | off-screen AP (old) |
|---|---|---|---|---|---|
| 0 | – | 1.4594 | 0.016 | 0.015 | 0.003 |
| 1 | 0.1056 | 0.0618 | 0.052 | 0.051 | 0.136 |
| 2 | 0.0524 | 0.0439 | 0.257 | 0.316 | 0.289 |
| 3 | 0.0411 | 0.0375 | 0.363 | 0.459 | 0.318 |
| 4 | 0.0354 | 0.0340 | 0.461 | 0.536 | 0.343 |
| 5 | 0.0321 | 0.0327 | 0.497 | 0.577 | 0.352 |
| 6 | 0.0299 | 0.0317 | 0.525 | 0.608 | 0.355 |
| 7 | 0.0281 | 0.0307 | 0.530 | 0.618 | 0.367 |
| 8 | 0.0266 | 0.0305 | 0.546 | 0.605 | 0.378 |
| 9 | 0.0253 | 0.0301 | 0.550 | 0.625 | 0.361 |
| 10 | 0.0241 | 0.0306 | 0.550 | 0.611 | 0.352 |
| 11 | 0.0228 | 0.0310 | 0.550 | 0.643 | 0.354 |
| 12 | 0.0215 | 0.0311 | 0.548 | 0.638 | 0.357 |
| 13 | 0.0203 | 0.0308 | 0.553 | 0.648 | 0.354 |
| 14 | 0.0190 | 0.0314 | 0.558 | 0.641 | 0.363 |
| 15 | 0.0177 | 0.0319 | 0.550 | 0.648 | 0.335 |
| 16 | 0.0164 | 0.0323 | 0.553 | 0.631 | 0.349 |
| 17 | 0.0149 | 0.0337 | 0.554 | 0.628 | 0.337 |
| 18 | 0.0135 | 0.0349 | 0.532 | 0.637 | 0.341 |
| 19 | 0.0122 | 0.0353 | 0.541 | 0.650 | 0.351 |
| 20 | 0.0109 | 0.0368 | 0.537 | 0.639 | 0.333 |
| 21 | 0.0097 | 0.0385 | 0.528 | 0.635 | 0.321 |
| 22 | 0.0085 | 0.0400 | 0.519 | 0.644 | 0.335 |
| 23 | 0.0077 | 0.0410 | 0.525 | 0.640 | 0.325 |
| 24 | 0.0068 | 0.0425 | 0.516 | 0.632 | 0.323 |
| 25 | 0.0062 | 0.0433 | 0.521 | 0.638 | 0.316 |
| 26 | 0.0058 | 0.0442 | 0.520 | 0.633 | 0.320 |
| 27 | 0.0054 | 0.0447 | 0.520 | 0.634 | 0.320 |
| 28 | 0.0052 | 0.0451 | 0.517 | 0.634 | 0.320 |
| 29 | 0.0051 | 0.0452 | 0.519 | 0.631 | 0.319 |
| 30 | 0.0050 | 0.0452 | 0.517 | 0.630 | 0.319 |

## Config

```yaml
version: v1
embeddings: data/embeddings/pe-av-large
queries: cls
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
  seed: 0
select_metric: offscreen_ap
calibration:
  holdout: 0.1
track:
  clips:
  - oRLzsvwP-0I_000030
  extra: 11
```
