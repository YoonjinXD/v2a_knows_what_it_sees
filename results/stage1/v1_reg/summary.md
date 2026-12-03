# Stage 1 v1: v1_reg

Train 11,398 / val 765 clips (1,258 more train clips were held out for the old calibrations and not trained on); 21.09M trainable parameters; 18.7 min. Best epoch by val `offscreen_ap`.

## Best epoch (val)

| | mAP A | mAP V | mAP off | F1 A | F1 V | F1 off | P off | R off | clip acc off |
|---|---|---|---|---|---|---|---|---|---|
| v1_reg (epoch 7) | 0.605 | 0.664 | 0.375 | 0.595 | 0.579 | 0.424 | 0.444 | 0.406 | 0.408 |
| v0 zero-shot | 0.539 | 0.592 | 0.290 | 0.362 | 0.415 | 0.121 | 0.098 | 0.159 | 0.111 |

| | acc A | acc V | acc off | clip acc off |
|---|---|---|---|---|
| v1_reg (epoch 7) | 0.994 | 0.996 | 0.997 | 0.408 |
| v0 zero-shot | 0.991 | 0.994 | 0.993 | 0.111 |

Off-screen threshold (all classes; best off-screen F1 on val): O = σ(z_A)·(1−σ(z_V)) ≥ 0.573. Diagnostic head thresholds (best A / V F1): A ≥ -0.67 (p ≥ 0.339), V ≥ -0.97 (p ≥ 0.274). Tuned on val, so the thresholded numbers are a little optimistic.

Off-screen F1 and clip accuracy by clip slice:

| | F1 off: voice-over | F1 off: background music | F1 off: static image | F1 off: none of these | clip acc: voice-over | clip acc: background music | clip acc: static image | clip acc: none of these |
|---|---|---|---|---|---|---|---|---|
| v1_reg (epoch 7) | 0.621 | 0.332 | 0.516 | 0.314 | 0.379 | 0.258 | 0.346 | 0.467 |
| v0 zero-shot | 0.064 | 0.136 | 0.303 | 0.102 | 0.098 | 0.178 | 0.185 | 0.090 |

Per class: `per_class.csv`. Every epoch: `metrics.jsonl`. Val logits: `val_logits.npz`. Figures: `notebooks/03_v1_av_decoders.ipynb`.

## Learning curve (epoch 0 = untrained)

| epoch | train loss | val loss | mAP A | mAP V | off-screen AP (old) |
|---|---|---|---|---|---|
| 0 | – | 1.3082 | 0.022 | 0.013 | 0.003 |
| 1 | 0.0934 | 0.0405 | 0.363 | 0.477 | 0.278 |
| 2 | 0.0354 | 0.0321 | 0.519 | 0.616 | 0.353 |
| 3 | 0.0305 | 0.0307 | 0.564 | 0.629 | 0.344 |
| 4 | 0.0283 | 0.0309 | 0.569 | 0.635 | 0.356 |
| 5 | 0.0271 | 0.0303 | 0.593 | 0.646 | 0.356 |
| 6 | 0.0256 | 0.0297 | 0.605 | 0.660 | 0.359 |
| 7 | 0.0246 | 0.0293 | 0.605 | 0.664 | 0.387 |
| 8 | 0.0234 | 0.0300 | 0.588 | 0.673 | 0.360 |
| 9 | 0.0226 | 0.0302 | 0.601 | 0.663 | 0.359 |
| 10 | 0.0216 | 0.0306 | 0.600 | 0.668 | 0.359 |
| 11 | 0.0205 | 0.0311 | 0.594 | 0.668 | 0.349 |
| 12 | 0.0194 | 0.0314 | 0.601 | 0.669 | 0.350 |
| 13 | 0.0184 | 0.0326 | 0.588 | 0.669 | 0.329 |
| 14 | 0.0173 | 0.0330 | 0.587 | 0.669 | 0.333 |
| 15 | 0.0161 | 0.0335 | 0.597 | 0.665 | 0.339 |
| 16 | 0.0150 | 0.0344 | 0.586 | 0.676 | 0.318 |
| 17 | 0.0139 | 0.0353 | 0.584 | 0.664 | 0.331 |
| 18 | 0.0128 | 0.0362 | 0.580 | 0.664 | 0.339 |
| 19 | 0.0115 | 0.0373 | 0.588 | 0.669 | 0.321 |
| 20 | 0.0105 | 0.0383 | 0.581 | 0.674 | 0.314 |
| 21 | 0.0094 | 0.0400 | 0.576 | 0.663 | 0.323 |
| 22 | 0.0086 | 0.0413 | 0.575 | 0.670 | 0.321 |
| 23 | 0.0079 | 0.0416 | 0.577 | 0.663 | 0.315 |
| 24 | 0.0072 | 0.0429 | 0.577 | 0.661 | 0.315 |
| 25 | 0.0067 | 0.0435 | 0.578 | 0.665 | 0.318 |
| 26 | 0.0062 | 0.0445 | 0.574 | 0.663 | 0.318 |
| 27 | 0.0060 | 0.0447 | 0.572 | 0.666 | 0.317 |
| 28 | 0.0057 | 0.0449 | 0.573 | 0.663 | 0.319 |
| 29 | 0.0056 | 0.0450 | 0.573 | 0.659 | 0.319 |
| 30 | 0.0056 | 0.0450 | 0.573 | 0.664 | 0.319 |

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
