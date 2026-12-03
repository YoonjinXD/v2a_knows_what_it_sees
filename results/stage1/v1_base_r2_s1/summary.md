# Stage 1 v1: v1_base_r2_s1

Train 12,656 / val 765 clips; 21.09M trainable parameters; 10.4 min. Best epoch by val `map_off`.

## Best epoch (val)

| | mAP A | mAP V | mAP off | F1 A | F1 V | F1 off | P off | R off | clip acc off |
|---|---|---|---|---|---|---|---|---|---|
| v1_base_r2_s1 (epoch 10) | 0.614 | 0.655 | 0.412 | 0.597 | 0.565 | 0.416 | 0.439 | 0.395 | 0.393 |
| v0 zero-shot | 0.539 | 0.592 | 0.290 | 0.362 | 0.415 | 0.121 | 0.098 | 0.159 | 0.111 |

| | acc A | acc V | acc off | clip acc off |
|---|---|---|---|---|
| v1_base_r2_s1 (epoch 10) | 0.994 | 0.996 | 0.997 | 0.393 |
| v0 zero-shot | 0.991 | 0.994 | 0.993 | 0.111 |

Off-screen threshold (all classes; best off-screen F1 on val): O = σ(z_A)·(1−σ(z_V)) ≥ 0.617. Diagnostic head thresholds (best A / V F1): A ≥ -0.45 (p ≥ 0.389), V ≥ -0.76 (p ≥ 0.319). Tuned on val, so the thresholded numbers are a little optimistic.

Off-screen F1 and clip accuracy by clip slice:

| | F1 off: voice-over | F1 off: background music | F1 off: static image | F1 off: none of these | clip acc: voice-over | clip acc: background music | clip acc: static image | clip acc: none of these |
|---|---|---|---|---|---|---|---|---|
| v1_base_r2_s1 (epoch 10) | 0.622 | 0.360 | 0.541 | 0.283 | 0.373 | 0.252 | 0.346 | 0.448 |
| v0 zero-shot | 0.064 | 0.136 | 0.303 | 0.102 | 0.098 | 0.178 | 0.185 | 0.090 |

Per class: `per_class.csv`. Every epoch: `metrics.jsonl`. Val logits: `val_logits.npz`. Figures: `notebooks/03_v1_av_decoders.ipynb`.

## Learning curve (epoch 0 = untrained)

| epoch | train loss | val loss | mAP A | mAP V | mAP off |
|---|---|---|---|---|---|
| 0 | – | 1.2334 | 0.014 | 0.012 | 0.009 |
| 1 | 0.0849 | 0.0381 | 0.417 | 0.522 | 0.306 |
| 2 | 0.0334 | 0.0306 | 0.557 | 0.622 | 0.353 |
| 3 | 0.0291 | 0.0301 | 0.576 | 0.641 | 0.376 |
| 4 | 0.0270 | 0.0291 | 0.588 | 0.661 | 0.376 |
| 5 | 0.0251 | 0.0295 | 0.592 | 0.667 | 0.382 |
| 6 | 0.0239 | 0.0296 | 0.609 | 0.667 | 0.384 |
| 7 | 0.0226 | 0.0305 | 0.599 | 0.667 | 0.384 |
| 8 | 0.0214 | 0.0298 | 0.608 | 0.667 | 0.369 |
| 9 | 0.0201 | 0.0308 | 0.589 | 0.658 | 0.378 |
| 10 | 0.0188 | 0.0309 | 0.614 | 0.655 | 0.412 |
| 11 | 0.0173 | 0.0323 | 0.591 | 0.670 | 0.384 |
| 12 | 0.0159 | 0.0334 | 0.583 | 0.664 | 0.338 |
| 13 | 0.0143 | 0.0338 | 0.591 | 0.664 | 0.368 |
| 14 | 0.0126 | 0.0357 | 0.586 | 0.660 | 0.361 |
| 15 | 0.0110 | 0.0369 | 0.585 | 0.661 | 0.367 |
| 16 | 0.0095 | 0.0385 | 0.586 | 0.664 | 0.378 |
| 17 | 0.0079 | 0.0410 | 0.592 | 0.646 | 0.387 |
| 18 | 0.0066 | 0.0424 | 0.595 | 0.653 | 0.379 |
| 19 | 0.0053 | 0.0459 | 0.576 | 0.656 | 0.355 |
| 20 | 0.0043 | 0.0470 | 0.587 | 0.650 | 0.371 |
| 21 | 0.0034 | 0.0508 | 0.583 | 0.644 | 0.363 |
| 22 | 0.0028 | 0.0516 | 0.588 | 0.650 | 0.383 |
| 23 | 0.0023 | 0.0534 | 0.591 | 0.648 | 0.377 |
| 24 | 0.0019 | 0.0549 | 0.590 | 0.647 | 0.377 |
| 25 | 0.0016 | 0.0565 | 0.587 | 0.642 | 0.381 |
| 26 | 0.0014 | 0.0571 | 0.592 | 0.643 | 0.380 |
| 27 | 0.0013 | 0.0573 | 0.592 | 0.642 | 0.378 |
| 28 | 0.0012 | 0.0580 | 0.590 | 0.644 | 0.381 |
| 29 | 0.0011 | 0.0581 | 0.589 | 0.644 | 0.376 |
| 30 | 0.0011 | 0.0582 | 0.589 | 0.645 | 0.376 |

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
select_metric: map_off
track:
  clips:
  - oRLzsvwP-0I_000030
  extra: 11
```
