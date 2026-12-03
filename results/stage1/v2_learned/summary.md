# Stage 1 v2: v2_learned

Sync decoder (input: `learned`) on top of the frozen v1 run `v1_base_r2_s1` (its A and V). 10,117 train clips with an AV class give one sync example each per epoch; 18.30M trainable parameters; 6.1 min. Best epoch by val `sync_auc`.

## Did S learn sync? (val sync set, best epoch)

| | matching vs shifted | matching vs swapped | matching vs swapped same video | vs all |
|---|---|---|---|---|
| ROC AUC | 0.499 | 0.542 | 0.581 | 0.521 |
| pairs | 806 | 682 | 53 | matching: 1072 |

`sync_auc` (the selection metric) = 0.521, the mean of the first two. Swapped examples can be told apart by content alone (another scene); only the shifted and same-video columns show timing. 0.5 = chance.

## Off-screen on VGGSounder val: v2 against its v1 base

| | mAP A | mAP V | mAP off | F1 A | F1 V | F1 off | P off | R off |
|---|---|---|---|---|---|---|---|---|
| v2_learned (epoch 15) | 0.614 | 0.655 | 0.408 | 0.597 | 0.565 | 0.410 | 0.414 | 0.406 |
| v1_base_r2_s1 (v1 base: A and V) | 0.614 | 0.655 | 0.412 | 0.597 | 0.565 | 0.416 | 0.439 | 0.395 |
| (predict nothing) | 0.008 | 0.005 | 0.005 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

| | acc A | acc V | acc off |
|---|---|---|---|
| v2_learned (epoch 15) | 0.994 | 0.996 | 0.996 |
| v1_base_r2_s1 (v1 base: A and V) | 0.994 | 0.996 | 0.997 |
| (predict nothing) | 0.992 | 0.995 | 0.997 |

Off-screen threshold (all classes; best off-screen F1 on val): O = σ(z_A)·(1 − σ(z_V)·σ(z_S)) ≥ 0.633; the v1 base alone, O = σ(z_A)·(1 − σ(z_V)) ≥ 0.617. Tuned on val, so the thresholded numbers are a little optimistic.

Off-screen F1 by clip slice:

| | F1 off: voice-over | F1 off: background music | F1 off: static image | F1 off: none of these |
|---|---|---|---|---|
| v2_learned (epoch 15) | 0.610 | 0.364 | 0.536 | 0.279 |
| v1_base_r2_s1 (v1 base: A and V) | 0.622 | 0.360 | 0.541 | 0.283 |
| (predict nothing) | 0.000 | 0.000 | 0.000 | 0.000 |

## What S changes on real val pairs

- True off-screen pairs that v1's V calls visible (σ(z_V) ≥ 0.5), the case only S can fix: 45; called off-screen by v1 0.000, by v2 0.111.
- True on-screen (AV) pairs wrongly called off-screen (the cost): v1 0.130, v2 0.179 of 1072.
- S alone: ROC AUC on-screen vs those off-screen pairs 0.603, vs all off-screen pairs 0.462; mean P(in sync) on-screen 0.554, off-screen 0.559.

## Learning curve (epoch 0 = untrained)

| epoch | train loss | val sync loss | AUC shifted | AUC swapped | AUC same video | mAP off | F1 off |
|---|---|---|---|---|---|---|---|
| 0 | – | 0.818 | 0.486 | 0.501 | 0.552 | 0.409 | 0.412 |
| 1 | 0.752 | 0.768 | 0.506 | 0.500 | 0.506 | 0.394 | 0.397 |
| 2 | 0.737 | 0.696 | 0.494 | 0.520 | 0.496 | 0.396 | 0.405 |
| 3 | 0.716 | 0.696 | 0.502 | 0.506 | 0.486 | 0.403 | 0.412 |
| 4 | 0.709 | 0.713 | 0.491 | 0.507 | 0.449 | 0.405 | 0.408 |
| 5 | 0.704 | 0.715 | 0.509 | 0.517 | 0.411 | 0.410 | 0.413 |
| 6 | 0.704 | 0.748 | 0.493 | 0.513 | 0.583 | 0.408 | 0.413 |
| 7 | 0.698 | 0.770 | 0.501 | 0.520 | 0.550 | 0.410 | 0.412 |
| 8 | 0.696 | 0.710 | 0.505 | 0.514 | 0.417 | 0.404 | 0.412 |
| 9 | 0.690 | 0.751 | 0.500 | 0.527 | 0.447 | 0.410 | 0.413 |
| 10 | 0.692 | 0.700 | 0.501 | 0.539 | 0.500 | 0.405 | 0.410 |
| 11 | 0.691 | 0.696 | 0.501 | 0.527 | 0.481 | 0.406 | 0.414 |
| 12 | 0.690 | 0.720 | 0.499 | 0.535 | 0.536 | 0.409 | 0.412 |
| 13 | 0.685 | 0.721 | 0.502 | 0.539 | 0.537 | 0.409 | 0.410 |
| 14 | 0.687 | 0.721 | 0.500 | 0.541 | 0.580 | 0.408 | 0.410 |
| 15 | 0.689 | 0.718 | 0.499 | 0.542 | 0.581 | 0.408 | 0.410 |

## Sync examples

Window 6.0 s, shifts [1.0, 2.0] s, mix {'matching': 0.5, 'shifted': 0.25, 'swapped': 0.25}. No shifted examples for static-image clips (1351 train clips) or audio more stationary than the train 0.8 quantile (0.862; 2532 train clips): 7709 of 10117 train clips with an AV class can be shifted; 622 have a same-video partner. Val sync set: `sync_val.npz`.

## Config

```yaml
version: v2
embeddings: data/embeddings/pe-av-large
model_dir: data/models/pe-av-large
base_run: v1_base_r2_s1
input: learned
template: mean
model:
  d_model: 512
  layers: 2
  heads: 8
  dropout: 0.1
  fusion_layers: 2
sync:
  window_seconds: 6.0
  shift_seconds:
  - 1.0
  - 2.0
  mix:
    matching: 0.5
    shifted: 0.25
    swapped: 0.25
  same_video_swap: 0.5
  stationary_quantile: 0.8
  val_seed: 0
train:
  epochs: 15
  batch_size: 64
  lr: 0.0005
  weight_decay: 0.05
  warmup_epochs: 1
  grad_clip: 1.0
  seed: 0
select_metric: sync_auc
```
