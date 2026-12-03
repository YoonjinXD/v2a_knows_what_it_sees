# Stage 1 runs on val

Every run with saved val logits, scored the same way (`scripts/evaluate.py`, definitions in `src/v2a_offscreen/eval/metrics.py`). Off-screen = O = σ(z_A)·(1−σ(z_V)) ≥ t_O, one threshold for all 309 classes, tuned on val for best off-screen F1. F1 A / V use their own diagnostic thresholds t_A, t_V (best A / V F1). mAP needs no threshold. The last row is a reference that predicts nothing (its mAP is the share of positives, i.e. chance).

## Ranking (no threshold)

| | mAP A | mAP V | mAP off |
|---|---|---|---|
| v0/pe-av-large | 0.539 | 0.592 | 0.290 |
| v1_base | 0.594 | 0.661 | 0.379 |
| v1_base_r2 | 0.605 | 0.668 | 0.394 |
| v1_base_r2_s1 | 0.614 | 0.655 | 0.412 |
| v1_cls | 0.546 | 0.605 | 0.351 |
| v1_e10 | 0.602 | 0.673 | 0.401 |
| v1_e10_r2 | 0.597 | 0.668 | 0.392 |
| v1_e10_r2_s1 | 0.611 | 0.674 | 0.395 |
| v1_linear | 0.519 | 0.657 | 0.337 |
| v1_pool5 | 0.580 | 0.656 | 0.380 |
| v1_reg | 0.605 | 0.664 | 0.375 |
| v1_seed1 | 0.594 | 0.667 | 0.378 |
| v1_small | 0.529 | 0.636 | 0.355 |
| (predict nothing) | 0.008 | 0.005 | 0.005 |

## At the tuned thresholds

| | F1 A | F1 V | F1 off | P off | R off | clip acc off | t_O | t_A | t_V |
|---|---|---|---|---|---|---|---|---|---|
| v0/pe-av-large | 0.362 | 0.415 | 0.121 | 0.098 | 0.159 | 0.111 | 0.001 | -7.449 | -6.905 |
| v1_base | 0.579 | 0.552 | 0.419 | 0.461 | 0.384 | 0.396 | 0.550 | -0.602 | -0.658 |
| v1_base_r2 | 0.591 | 0.565 | 0.426 | 0.442 | 0.410 | 0.393 | 0.601 | -0.595 | -0.959 |
| v1_base_r2_s1 | 0.597 | 0.565 | 0.416 | 0.439 | 0.395 | 0.393 | 0.617 | -0.452 | -0.758 |
| v1_cls | 0.569 | 0.555 | 0.413 | 0.531 | 0.338 | 0.456 | 0.585 | -0.929 | -1.014 |
| v1_e10 | 0.590 | 0.592 | 0.412 | 0.466 | 0.369 | 0.412 | 0.599 | -0.208 | -0.724 |
| v1_e10_r2 | 0.603 | 0.593 | 0.415 | 0.423 | 0.408 | 0.376 | 0.547 | -0.581 | -0.587 |
| v1_e10_r2_s1 | 0.606 | 0.587 | 0.416 | 0.549 | 0.335 | 0.431 | 0.607 | -0.771 | -0.531 |
| v1_linear | 0.563 | 0.583 | 0.396 | 0.427 | 0.369 | 0.407 | 0.479 | -1.473 | -1.090 |
| v1_pool5 | 0.573 | 0.564 | 0.414 | 0.448 | 0.386 | 0.408 | 0.513 | -1.091 | -1.355 |
| v1_reg | 0.595 | 0.579 | 0.424 | 0.444 | 0.406 | 0.408 | 0.573 | -0.669 | -0.973 |
| v1_seed1 | 0.585 | 0.570 | 0.432 | 0.530 | 0.365 | 0.446 | 0.722 | -0.656 | -1.147 |
| v1_small | 0.562 | 0.550 | 0.414 | 0.440 | 0.390 | 0.388 | 0.473 | -0.626 | -0.944 |
| (predict nothing) | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.439 | inf | inf | inf |

## Accuracy

Pair accuracy is close to 1 for any model: fewer than 1% of the (clip, class) pairs are positive, so calling everything negative (last row) already scores ~0.99. Clip accuracy (all of a clip's off-screen calls exactly right) is stricter, but predicting nothing still gets every clip without an off-screen sound right. Compare against the last row, not against 0.

| | acc A | acc V | acc off | clip acc off |
|---|---|---|---|---|
| v0/pe-av-large | 0.991 | 0.994 | 0.993 | 0.111 |
| v1_base | 0.994 | 0.996 | 0.997 | 0.396 |
| v1_base_r2 | 0.994 | 0.996 | 0.997 | 0.393 |
| v1_base_r2_s1 | 0.994 | 0.996 | 0.997 | 0.393 |
| v1_cls | 0.993 | 0.996 | 0.997 | 0.456 |
| v1_e10 | 0.994 | 0.996 | 0.997 | 0.412 |
| v1_e10_r2 | 0.994 | 0.996 | 0.996 | 0.376 |
| v1_e10_r2_s1 | 0.994 | 0.996 | 0.997 | 0.431 |
| v1_linear | 0.993 | 0.996 | 0.997 | 0.407 |
| v1_pool5 | 0.994 | 0.995 | 0.997 | 0.408 |
| v1_reg | 0.994 | 0.996 | 0.997 | 0.408 |
| v1_seed1 | 0.994 | 0.996 | 0.997 | 0.446 |
| v1_small | 0.994 | 0.995 | 0.997 | 0.388 |
| (predict nothing) | 0.992 | 0.995 | 0.997 | 0.439 |
