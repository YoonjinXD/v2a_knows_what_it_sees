# Stage 1 v1: v1_small

Train 11,372 / val 765 clips (1,284 more train clips were held out for the old calibrations and not trained on); 4.25M trainable parameters; 12.6 min. Best epoch by val `offscreen_ap`.

## Best epoch (val)

| | mAP A | mAP V | mAP off | F1 A | F1 V | F1 off | P off | R off | clip acc off |
|---|---|---|---|---|---|---|---|---|---|
| v1_small (epoch 3) | 0.529 | 0.636 | 0.355 | 0.562 | 0.550 | 0.414 | 0.440 | 0.390 | 0.388 |
| v0 zero-shot | 0.539 | 0.592 | 0.290 | 0.362 | 0.415 | 0.121 | 0.098 | 0.159 | 0.111 |

| | acc A | acc V | acc off | clip acc off |
|---|---|---|---|---|
| v1_small (epoch 3) | 0.994 | 0.995 | 0.997 | 0.388 |
| v0 zero-shot | 0.991 | 0.994 | 0.993 | 0.111 |

Off-screen threshold (all classes; best off-screen F1 on val): O = σ(z_A)·(1−σ(z_V)) ≥ 0.473. Diagnostic head thresholds (best A / V F1): A ≥ -0.63 (p ≥ 0.348), V ≥ -0.94 (p ≥ 0.28). Tuned on val, so the thresholded numbers are a little optimistic.

Off-screen F1 and clip accuracy by clip slice:

| | F1 off: voice-over | F1 off: background music | F1 off: static image | F1 off: none of these | clip acc: voice-over | clip acc: background music | clip acc: static image | clip acc: none of these |
|---|---|---|---|---|---|---|---|---|
| v1_small (epoch 3) | 0.612 | 0.341 | 0.509 | 0.303 | 0.346 | 0.270 | 0.321 | 0.446 |
| v0 zero-shot | 0.064 | 0.136 | 0.303 | 0.102 | 0.098 | 0.178 | 0.185 | 0.090 |

Per class: `per_class.csv`. Every epoch: `metrics.jsonl`. Val logits: `val_logits.npz`. Figures: `notebooks/03_v1_av_decoders.ipynb`.

## Learning curve (epoch 0 = untrained)

| epoch | train loss | val loss | mAP A | mAP V | off-screen AP (old) |
|---|---|---|---|---|---|
| 0 | – | 1.1586 | 0.018 | 0.012 | 0.006 |
| 1 | 0.1059 | 0.0443 | 0.232 | 0.342 | 0.247 |
| 2 | 0.0378 | 0.0326 | 0.482 | 0.591 | 0.338 |
| 3 | 0.0312 | 0.0303 | 0.529 | 0.636 | 0.367 |
| 4 | 0.0286 | 0.0303 | 0.553 | 0.635 | 0.359 |
| 5 | 0.0268 | 0.0296 | 0.574 | 0.637 | 0.353 |
| 6 | 0.0254 | 0.0298 | 0.574 | 0.652 | 0.352 |
| 7 | 0.0241 | 0.0294 | 0.576 | 0.665 | 0.352 |
| 8 | 0.0229 | 0.0301 | 0.585 | 0.663 | 0.363 |
| 9 | 0.0217 | 0.0303 | 0.575 | 0.664 | 0.349 |
| 10 | 0.0205 | 0.0309 | 0.579 | 0.661 | 0.343 |
| 11 | 0.0193 | 0.0315 | 0.574 | 0.667 | 0.316 |
| 12 | 0.0181 | 0.0319 | 0.588 | 0.663 | 0.325 |
| 13 | 0.0169 | 0.0328 | 0.578 | 0.662 | 0.329 |
| 14 | 0.0157 | 0.0339 | 0.582 | 0.655 | 0.324 |
| 15 | 0.0146 | 0.0347 | 0.570 | 0.650 | 0.310 |
| 16 | 0.0134 | 0.0357 | 0.560 | 0.654 | 0.310 |
| 17 | 0.0123 | 0.0368 | 0.560 | 0.651 | 0.311 |
| 18 | 0.0113 | 0.0384 | 0.549 | 0.654 | 0.312 |
| 19 | 0.0103 | 0.0394 | 0.560 | 0.664 | 0.307 |
| 20 | 0.0094 | 0.0406 | 0.548 | 0.652 | 0.291 |
| 21 | 0.0085 | 0.0421 | 0.540 | 0.661 | 0.298 |
| 22 | 0.0078 | 0.0433 | 0.546 | 0.648 | 0.293 |
| 23 | 0.0072 | 0.0445 | 0.540 | 0.652 | 0.298 |
| 24 | 0.0067 | 0.0454 | 0.543 | 0.651 | 0.291 |
| 25 | 0.0062 | 0.0459 | 0.547 | 0.647 | 0.294 |
| 26 | 0.0058 | 0.0469 | 0.540 | 0.647 | 0.289 |
| 27 | 0.0057 | 0.0474 | 0.540 | 0.647 | 0.291 |
| 28 | 0.0054 | 0.0475 | 0.539 | 0.646 | 0.289 |
| 29 | 0.0053 | 0.0477 | 0.540 | 0.649 | 0.290 |
| 30 | 0.0053 | 0.0477 | 0.540 | 0.647 | 0.290 |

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
