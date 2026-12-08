# Stage 1 v1: v1_r5_fold3

Train 9,489 / val 765 clips (cross-fit for v3: 3,167 more train clips, fold 3 of 4, were held out and answered at the end); 32.55M trainable parameters; 13.5 min. Best epoch by val `map_off`.

## Best epoch (val)

| | mAP A | mAP V | mAP off | F1 A | F1 V | F1 off | P off | R off |
|---|---|---|---|---|---|---|---|---|
| v1_r5_fold3 (epoch 15) | 0.597 | 0.687 | 0.427 | 0.589 | 0.578 | 0.437 | 0.533 | 0.371 |
| v0 zero-shot | 0.539 | 0.592 | 0.290 | 0.362 | 0.415 | 0.121 | 0.098 | 0.159 |

| | acc A | acc V | acc off |
|---|---|---|---|
| v1_r5_fold3 (epoch 15) | 0.994 | 0.996 | 0.997 |
| v0 zero-shot | 0.991 | 0.994 | 0.993 |

Off-screen threshold (all classes; best off-screen F1 on val): O = σ(z_off) (the learned off-screen head) ≥ 0.492. Diagnostic head thresholds (best A / V F1): A ≥ -0.71 (p ≥ 0.329), V ≥ -1.16 (p ≥ 0.238). The product rule σ(z_A)·(1−σ(z_V)) on this run's own A and V would get mAP off 0.372, F1 off 0.406. Tuned on val, so the thresholded numbers are a little optimistic.

Off-screen F1 by clip slice:

| | F1 off: voice-over | F1 off: background music | F1 off: static image | F1 off: none of these |
|---|---|---|---|---|
| v1_r5_fold3 (epoch 15) | 0.598 | 0.358 | 0.528 | 0.345 |
| v0 zero-shot | 0.064 | 0.136 | 0.303 | 0.102 |

Per class: `per_class.csv`. Every epoch: `metrics.jsonl`. Val logits: `val_logits.npz`. Figures: `method_b/notebooks/pe-av/02_v1_av_decoders.ipynb`.

## Learning curve (epoch 0 = untrained)

| epoch | train loss | val loss | mAP A | mAP V | mAP off |
|---|---|---|---|---|---|
| 0 | – | 1.6879 | 0.022 | 0.013 | 0.012 |
| 1 | 0.1249 | 0.0538 | 0.327 | 0.439 | 0.293 |
| 2 | 0.0513 | 0.0421 | 0.518 | 0.614 | 0.372 |
| 3 | 0.0450 | 0.0423 | 0.549 | 0.638 | 0.411 |
| 4 | 0.0423 | 0.0404 | 0.573 | 0.662 | 0.395 |
| 5 | 0.0404 | 0.0400 | 0.580 | 0.670 | 0.414 |
| 6 | 0.0385 | 0.0396 | 0.590 | 0.659 | 0.424 |
| 7 | 0.0372 | 0.0396 | 0.601 | 0.670 | 0.420 |
| 8 | 0.0356 | 0.0391 | 0.593 | 0.679 | 0.410 |
| 9 | 0.0344 | 0.0402 | 0.608 | 0.681 | 0.417 |
| 10 | 0.0330 | 0.0404 | 0.596 | 0.693 | 0.414 |
| 11 | 0.0314 | 0.0406 | 0.587 | 0.682 | 0.407 |
| 12 | 0.0303 | 0.0408 | 0.592 | 0.686 | 0.390 |
| 13 | 0.0288 | 0.0409 | 0.595 | 0.686 | 0.417 |
| 14 | 0.0268 | 0.0417 | 0.598 | 0.677 | 0.403 |
| 15 | 0.0254 | 0.0425 | 0.597 | 0.687 | 0.427 |
| 16 | 0.0238 | 0.0434 | 0.587 | 0.687 | 0.402 |
| 17 | 0.0226 | 0.0433 | 0.604 | 0.688 | 0.423 |
| 18 | 0.0210 | 0.0453 | 0.587 | 0.693 | 0.406 |
| 19 | 0.0197 | 0.0453 | 0.590 | 0.691 | 0.393 |
| 20 | 0.0183 | 0.0471 | 0.592 | 0.686 | 0.415 |
| 21 | 0.0177 | 0.0466 | 0.592 | 0.692 | 0.421 |
| 22 | 0.0168 | 0.0485 | 0.587 | 0.694 | 0.406 |
| 23 | 0.0161 | 0.0479 | 0.592 | 0.691 | 0.410 |
| 24 | 0.0159 | 0.0484 | 0.597 | 0.694 | 0.414 |
| 25 | 0.0151 | 0.0486 | 0.590 | 0.687 | 0.411 |
| 26 | 0.0149 | 0.0492 | 0.591 | 0.680 | 0.414 |
| 27 | 0.0149 | 0.0493 | 0.590 | 0.691 | 0.409 |
| 28 | 0.0144 | 0.0492 | 0.594 | 0.693 | 0.412 |
| 29 | 0.0142 | 0.0494 | 0.592 | 0.689 | 0.410 |
| 30 | 0.0140 | 0.0493 | 0.592 | 0.690 | 0.410 |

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
  seed: 0
audio_extra: null
ast_embeddings: data/embeddings/ast-audioset
offscreen_head: true
loss:
  kind: bce
  gamma_pos: 0.0
  gamma_neg: 4.0
  clip: 0.05
augment:
  time_mask: 0
  max_mask_frac: 0.1
  token_drop: 0.0
  mixup: 0.4
crossfit:
  folds: 4
  index: 3
  seed: 0
select_metric: map_off
track:
  clips:
  - oRLzsvwP-0I_000030
  extra: 11
```
