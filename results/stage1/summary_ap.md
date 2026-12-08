# Stage 1 runs on val: Pooled AP, Macro AP, Precision, Recall, F1

`scripts/method_b/evaluate.py`, from each run's saved val logits (765 clips × 309 classes). Off-screen score O as in `summary.md` (product rule, with S for v2, σ(z_off) for runs with the learned head and for v3). **Pooled AP**: AP over all (clip, class) pairs together, so frequent classes weigh more. **Macro AP**: AP per class, mean over classes with a positive (= mAP off of `summary.md`). **Precision / Recall / F1**: over all pairs at the one threshold t_O tuned on val for best F1. The last row predicts nothing (its AP is the share of positives).

## Off-screen

| run | kind | Pooled AP | Macro AP | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| v0/pe-av-large | v0 | 0.055 | 0.290 | 0.098 | 0.159 | 0.121 |
| v1_base | v1 | 0.369 | 0.379 | 0.461 | 0.384 | 0.419 |
| v1_base_r2 | v1 | 0.376 | 0.394 | 0.442 | 0.410 | 0.426 |
| v1_base_r2_s1 | v1 | 0.364 | 0.412 | 0.439 | 0.395 | 0.416 |
| v1_cls | v1 | 0.378 | 0.351 | 0.531 | 0.338 | 0.413 |
| v1_e10 | v1 | 0.368 | 0.401 | 0.466 | 0.369 | 0.412 |
| v1_e10_r2 | v1 | 0.375 | 0.392 | 0.423 | 0.408 | 0.415 |
| v1_e10_r2_s1 | v1 | 0.379 | 0.395 | 0.549 | 0.335 | 0.416 |
| v1_linear | v1 | 0.316 | 0.337 | 0.427 | 0.369 | 0.396 |
| v1_pool5 | v1 | 0.369 | 0.380 | 0.448 | 0.386 | 0.414 |
| v1_r4_asl | v1 | 0.292 | 0.340 | 0.361 | 0.387 | 0.374 |
| v1_r4_asl_s1 | v1 | 0.291 | 0.334 | 0.344 | 0.391 | 0.366 |
| v1_r4_ast | v1 | 0.361 | 0.403 | 0.418 | 0.405 | 0.411 |
| v1_r4_ast_s1 | v1 | 0.331 | 0.390 | 0.408 | 0.378 | 0.392 |
| v1_r4_mask | v1 | 0.375 | 0.404 | 0.426 | 0.415 | 0.420 |
| v1_r4_mask_s1 | v1 | 0.335 | 0.405 | 0.380 | 0.402 | 0.391 |
| v1_r4_mixup | v1 | 0.356 | 0.407 | 0.395 | 0.399 | 0.397 |
| v1_r4_mixup_s1 | v1 | 0.359 | 0.395 | 0.458 | 0.376 | 0.413 |
| v1_r4_off | v1 | 0.428 | 0.430 | 0.439 | 0.483 | 0.460 |
| v1_r4_off_s1 | v1 | 0.411 | 0.429 | 0.546 | 0.373 | 0.444 |
| v1_r5_fold0 | v1 (cross-fit fold for v3) | 0.427 | 0.451 | 0.486 | 0.434 | 0.458 |
| v1_r5_fold1 | v1 (cross-fit fold for v3) | 0.411 | 0.431 | 0.462 | 0.466 | 0.464 |
| v1_r5_fold2 | v1 (cross-fit fold for v3) | 0.391 | 0.454 | 0.406 | 0.469 | 0.436 |
| v1_r5_fold3 | v1 (cross-fit fold for v3) | 0.397 | 0.427 | 0.533 | 0.371 | 0.437 |
| v1_r5_off_mixup | v1 | 0.424 | 0.446 | 0.440 | 0.475 | 0.457 |
| v1_r5_off_mixup_s1 | v1 | 0.413 | 0.438 | 0.504 | 0.430 | 0.464 |
| v1_reg | v1 | 0.387 | 0.375 | 0.444 | 0.406 | 0.424 |
| v1_seed1 | v1 | 0.373 | 0.378 | 0.530 | 0.365 | 0.432 |
| v1_small | v1 | 0.367 | 0.355 | 0.440 | 0.390 | 0.414 |
| v2_fusion | v2 | 0.364 | 0.407 | 0.454 | 0.375 | 0.411 |
| v2_learned | v2 | 0.363 | 0.408 | 0.414 | 0.406 | 0.410 |
| v3 | v3 | 0.458 | 0.515 | 0.597 | 0.408 | 0.485 |
| v3_insample | v3 | 0.436 | 0.485 | 0.442 | 0.514 | 0.476 |
| v3_insample_s1 | v3 | 0.438 | 0.467 | 0.515 | 0.435 | 0.472 |
| v3_mix | v3 | 0.448 | 0.515 | 0.572 | 0.413 | 0.480 |
| v3_mix_s1 | v3 | 0.458 | 0.522 | 0.472 | 0.471 | 0.471 |
| v3_plain | v3 | 0.389 | 0.433 | 0.492 | 0.401 | 0.442 |
| v3_plain_s1 | v3 | 0.372 | 0.435 | 0.428 | 0.438 | 0.433 |
| v3_s1 | v3 | 0.457 | 0.505 | 0.455 | 0.490 | 0.472 |
| (predict nothing) | reference | 0.003 | 0.005 | 0.000 | 0.000 | 0.000 |

## Audible and visible (threshold-free)

v2 and v3 runs carry the A and V of the v1 runs they build on (v3: the mean of the 4 cross-fit folds).

| run | kind | Pooled AP A | Macro AP A | Pooled AP V | Macro AP V |
|---|---|---|---|---|---|
| v0/pe-av-large | v0 | 0.295 | 0.539 | 0.338 | 0.592 |
| v1_base | v1 | 0.602 | 0.594 | 0.549 | 0.661 |
| v1_base_r2 | v1 | 0.620 | 0.605 | 0.569 | 0.668 |
| v1_base_r2_s1 | v1 | 0.617 | 0.614 | 0.570 | 0.655 |
| v1_cls | v1 | 0.582 | 0.546 | 0.539 | 0.605 |
| v1_e10 | v1 | 0.628 | 0.602 | 0.608 | 0.673 |
| v1_e10_r2 | v1 | 0.631 | 0.597 | 0.606 | 0.668 |
| v1_e10_r2_s1 | v1 | 0.631 | 0.611 | 0.595 | 0.674 |
| v1_linear | v1 | 0.549 | 0.519 | 0.561 | 0.657 |
| v1_pool5 | v1 | 0.589 | 0.580 | 0.569 | 0.656 |
| v1_r4_asl | v1 | 0.600 | 0.577 | 0.576 | 0.662 |
| v1_r4_asl_s1 | v1 | 0.593 | 0.569 | 0.567 | 0.648 |
| v1_r4_ast | v1 | 0.615 | 0.588 | 0.578 | 0.671 |
| v1_r4_ast_s1 | v1 | 0.603 | 0.594 | 0.564 | 0.664 |
| v1_r4_mask | v1 | 0.627 | 0.603 | 0.565 | 0.660 |
| v1_r4_mask_s1 | v1 | 0.618 | 0.607 | 0.563 | 0.657 |
| v1_r4_mixup | v1 | 0.624 | 0.619 | 0.601 | 0.693 |
| v1_r4_mixup_s1 | v1 | 0.620 | 0.613 | 0.589 | 0.687 |
| v1_r4_off | v1 | 0.615 | 0.604 | 0.581 | 0.663 |
| v1_r4_off_s1 | v1 | 0.601 | 0.589 | 0.581 | 0.666 |
| v1_r5_fold0 | v1 (cross-fit fold for v3) | 0.611 | 0.607 | 0.579 | 0.678 |
| v1_r5_fold1 | v1 (cross-fit fold for v3) | 0.602 | 0.603 | 0.584 | 0.667 |
| v1_r5_fold2 | v1 (cross-fit fold for v3) | 0.610 | 0.595 | 0.573 | 0.659 |
| v1_r5_fold3 | v1 (cross-fit fold for v3) | 0.604 | 0.597 | 0.588 | 0.687 |
| v1_r5_off_mixup | v1 | 0.610 | 0.610 | 0.578 | 0.680 |
| v1_r5_off_mixup_s1 | v1 | 0.630 | 0.618 | 0.594 | 0.683 |
| v1_reg | v1 | 0.621 | 0.605 | 0.586 | 0.664 |
| v1_seed1 | v1 | 0.610 | 0.594 | 0.573 | 0.667 |
| v1_small | v1 | 0.579 | 0.529 | 0.549 | 0.636 |
| v2_fusion | v2 | 0.617 | 0.614 | 0.570 | 0.655 |
| v2_learned | v2 | 0.617 | 0.614 | 0.570 | 0.655 |
| v3 | v3 | 0.660 | 0.650 | 0.638 | 0.704 |
| v3_insample | v3 | 0.610 | 0.610 | 0.578 | 0.680 |
| v3_insample_s1 | v3 | 0.610 | 0.610 | 0.578 | 0.680 |
| v3_mix | v3 | 0.660 | 0.650 | 0.638 | 0.704 |
| v3_mix_s1 | v3 | 0.660 | 0.650 | 0.638 | 0.704 |
| v3_plain | v3 | 0.620 | 0.605 | 0.569 | 0.668 |
| v3_plain_s1 | v3 | 0.620 | 0.605 | 0.569 | 0.668 |
| v3_s1 | v3 | 0.660 | 0.650 | 0.638 | 0.704 |
| (predict nothing) | reference | 0.008 | 0.008 | 0.005 | 0.005 |
