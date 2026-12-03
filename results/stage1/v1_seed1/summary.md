# Stage 1 v1: v1_seed1

Train 11,401 / val 765 clips (1,255 more train clips were held out for the old calibrations and not trained on); 21.09M trainable parameters; 18.1 min. Best epoch by val `offscreen_ap`.

## Best epoch (val)

| | mAP A | mAP V | mAP off | F1 A | F1 V | F1 off | P off | R off | clip acc off |
|---|---|---|---|---|---|---|---|---|---|
| v1_seed1 (epoch 10) | 0.594 | 0.667 | 0.378 | 0.585 | 0.570 | 0.432 | 0.530 | 0.365 | 0.446 |
| v0 zero-shot | 0.539 | 0.592 | 0.290 | 0.362 | 0.415 | 0.121 | 0.098 | 0.159 | 0.111 |

| | acc A | acc V | acc off | clip acc off |
|---|---|---|---|---|
| v1_seed1 (epoch 10) | 0.994 | 0.996 | 0.997 | 0.446 |
| v0 zero-shot | 0.991 | 0.994 | 0.993 | 0.111 |

Off-screen threshold (all classes; best off-screen F1 on val): O = σ(z_A)·(1−σ(z_V)) ≥ 0.722. Diagnostic head thresholds (best A / V F1): A ≥ -0.66 (p ≥ 0.342), V ≥ -1.15 (p ≥ 0.241). Tuned on val, so the thresholded numbers are a little optimistic.

Off-screen F1 and clip accuracy by clip slice:

| | F1 off: voice-over | F1 off: background music | F1 off: static image | F1 off: none of these | clip acc: voice-over | clip acc: background music | clip acc: static image | clip acc: none of these |
|---|---|---|---|---|---|---|---|---|
| v1_seed1 (epoch 10) | 0.633 | 0.376 | 0.565 | 0.279 | 0.399 | 0.270 | 0.395 | 0.517 |
| v0 zero-shot | 0.064 | 0.136 | 0.303 | 0.102 | 0.098 | 0.178 | 0.185 | 0.090 |

Per class: `per_class.csv`. Every epoch: `metrics.jsonl`. Val logits: `val_logits.npz`. Figures: `notebooks/03_v1_av_decoders.ipynb`.

## Learning curve (epoch 0 = untrained)

| epoch | train loss | val loss | mAP A | mAP V | off-screen AP (old) |
|---|---|---|---|---|---|
| 0 | – | 1.2334 | 0.014 | 0.012 | 0.002 |
| 1 | 0.0883 | 0.0391 | 0.393 | 0.472 | 0.312 |
| 2 | 0.0341 | 0.0317 | 0.533 | 0.626 | 0.356 |
| 3 | 0.0294 | 0.0304 | 0.575 | 0.633 | 0.368 |
| 4 | 0.0270 | 0.0300 | 0.577 | 0.639 | 0.343 |
| 5 | 0.0252 | 0.0293 | 0.590 | 0.653 | 0.363 |
| 6 | 0.0240 | 0.0302 | 0.588 | 0.662 | 0.351 |
| 7 | 0.0227 | 0.0302 | 0.597 | 0.656 | 0.367 |
| 8 | 0.0214 | 0.0309 | 0.597 | 0.661 | 0.331 |
| 9 | 0.0201 | 0.0309 | 0.592 | 0.658 | 0.364 |
| 10 | 0.0187 | 0.0316 | 0.594 | 0.667 | 0.373 |
| 11 | 0.0173 | 0.0328 | 0.587 | 0.651 | 0.339 |
| 12 | 0.0158 | 0.0324 | 0.594 | 0.656 | 0.341 |
| 13 | 0.0142 | 0.0349 | 0.579 | 0.660 | 0.340 |
| 14 | 0.0127 | 0.0355 | 0.584 | 0.656 | 0.336 |
| 15 | 0.0111 | 0.0378 | 0.568 | 0.659 | 0.342 |
| 16 | 0.0095 | 0.0390 | 0.566 | 0.656 | 0.313 |
| 17 | 0.0080 | 0.0413 | 0.575 | 0.654 | 0.334 |
| 18 | 0.0066 | 0.0429 | 0.571 | 0.644 | 0.348 |
| 19 | 0.0055 | 0.0453 | 0.566 | 0.641 | 0.327 |
| 20 | 0.0043 | 0.0474 | 0.563 | 0.629 | 0.337 |
| 21 | 0.0035 | 0.0493 | 0.578 | 0.635 | 0.336 |
| 22 | 0.0028 | 0.0514 | 0.575 | 0.637 | 0.340 |
| 23 | 0.0023 | 0.0532 | 0.568 | 0.630 | 0.327 |
| 24 | 0.0019 | 0.0550 | 0.566 | 0.628 | 0.334 |
| 25 | 0.0016 | 0.0559 | 0.569 | 0.633 | 0.333 |
| 26 | 0.0014 | 0.0573 | 0.569 | 0.634 | 0.332 |
| 27 | 0.0013 | 0.0578 | 0.567 | 0.633 | 0.337 |
| 28 | 0.0012 | 0.0581 | 0.570 | 0.632 | 0.337 |
| 29 | 0.0012 | 0.0583 | 0.568 | 0.632 | 0.335 |
| 30 | 0.0012 | 0.0583 | 0.568 | 0.631 | 0.335 |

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
