# Stage 1 v1: v1_linear

Train 11,383 / val 765 clips (1,273 more train clips were held out for the old calibrations and not trained on); 1.12M trainable parameters; 13.3 min. Best epoch by val `offscreen_ap`.

## Best epoch (val)

| | mAP A | mAP V | mAP off | F1 A | F1 V | F1 off | P off | R off | clip acc off |
|---|---|---|---|---|---|---|---|---|---|
| v1_linear (epoch 25) | 0.519 | 0.657 | 0.337 | 0.563 | 0.583 | 0.396 | 0.427 | 0.369 | 0.407 |
| v0 zero-shot | 0.539 | 0.592 | 0.290 | 0.362 | 0.415 | 0.121 | 0.098 | 0.159 | 0.111 |

| | acc A | acc V | acc off | clip acc off |
|---|---|---|---|---|
| v1_linear (epoch 25) | 0.993 | 0.996 | 0.997 | 0.407 |
| v0 zero-shot | 0.991 | 0.994 | 0.993 | 0.111 |

Off-screen threshold (all classes; best off-screen F1 on val): O = σ(z_A)·(1−σ(z_V)) ≥ 0.479. Diagnostic head thresholds (best A / V F1): A ≥ -1.47 (p ≥ 0.187), V ≥ -1.09 (p ≥ 0.252). Tuned on val, so the thresholded numbers are a little optimistic.

Off-screen F1 and clip accuracy by clip slice:

| | F1 off: voice-over | F1 off: background music | F1 off: static image | F1 off: none of these | clip acc: voice-over | clip acc: background music | clip acc: static image | clip acc: none of these |
|---|---|---|---|---|---|---|---|---|
| v1_linear (epoch 25) | 0.623 | 0.321 | 0.468 | 0.267 | 0.405 | 0.245 | 0.272 | 0.467 |
| v0 zero-shot | 0.064 | 0.136 | 0.303 | 0.102 | 0.098 | 0.178 | 0.185 | 0.090 |

Per class: `per_class.csv`. Every epoch: `metrics.jsonl`. Val logits: `val_logits.npz`. Figures: `notebooks/03_v1_av_decoders.ipynb`.

## Learning curve (epoch 0 = untrained)

| epoch | train loss | val loss | mAP A | mAP V | off-screen AP (old) |
|---|---|---|---|---|---|
| 0 | – | 1.4402 | 0.018 | 0.011 | 0.003 |
| 1 | 0.4120 | 0.0735 | 0.052 | 0.027 | 0.120 |
| 2 | 0.0638 | 0.0543 | 0.160 | 0.161 | 0.206 |
| 3 | 0.0508 | 0.0464 | 0.255 | 0.384 | 0.239 |
| 4 | 0.0437 | 0.0420 | 0.323 | 0.514 | 0.255 |
| 5 | 0.0393 | 0.0392 | 0.365 | 0.579 | 0.268 |
| 6 | 0.0362 | 0.0375 | 0.394 | 0.611 | 0.277 |
| 7 | 0.0340 | 0.0363 | 0.411 | 0.625 | 0.282 |
| 8 | 0.0322 | 0.0354 | 0.433 | 0.635 | 0.295 |
| 9 | 0.0307 | 0.0347 | 0.447 | 0.642 | 0.300 |
| 10 | 0.0296 | 0.0344 | 0.460 | 0.648 | 0.297 |
| 11 | 0.0286 | 0.0340 | 0.467 | 0.651 | 0.303 |
| 12 | 0.0277 | 0.0336 | 0.478 | 0.655 | 0.308 |
| 13 | 0.0269 | 0.0335 | 0.484 | 0.654 | 0.309 |
| 14 | 0.0262 | 0.0333 | 0.489 | 0.658 | 0.311 |
| 15 | 0.0256 | 0.0332 | 0.495 | 0.661 | 0.311 |
| 16 | 0.0251 | 0.0331 | 0.498 | 0.660 | 0.313 |
| 17 | 0.0247 | 0.0330 | 0.502 | 0.663 | 0.313 |
| 18 | 0.0242 | 0.0330 | 0.504 | 0.662 | 0.313 |
| 19 | 0.0239 | 0.0329 | 0.508 | 0.664 | 0.313 |
| 20 | 0.0236 | 0.0329 | 0.511 | 0.660 | 0.308 |
| 21 | 0.0234 | 0.0329 | 0.514 | 0.659 | 0.314 |
| 22 | 0.0232 | 0.0328 | 0.517 | 0.660 | 0.315 |
| 23 | 0.0230 | 0.0328 | 0.519 | 0.659 | 0.315 |
| 24 | 0.0228 | 0.0328 | 0.519 | 0.658 | 0.314 |
| 25 | 0.0227 | 0.0328 | 0.519 | 0.657 | 0.316 |
| 26 | 0.0226 | 0.0328 | 0.520 | 0.658 | 0.315 |
| 27 | 0.0225 | 0.0328 | 0.520 | 0.656 | 0.315 |
| 28 | 0.0224 | 0.0328 | 0.521 | 0.657 | 0.315 |
| 29 | 0.0224 | 0.0328 | 0.521 | 0.657 | 0.315 |
| 30 | 0.0224 | 0.0328 | 0.521 | 0.657 | 0.315 |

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
  kind: linear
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
