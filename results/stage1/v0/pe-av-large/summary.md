# v0 zero-shot: pe-av-large on val (765 clips)

No training. A and V are PE-AV's own audio-text and video-text match probabilities for each class prompt. Thresholds for best F1 are tuned on this same split, so treat them as optimistic.

## Main metrics

| | map_a | map_v | offscreen_ap | offscreen_ap_given_audible | clip_offscreen_ap | best_f1_f1 | best_f1_precision | best_f1_recall |
|---|---|---|---|---|---|---|---|---|
| "{}" | 0.456 | 0.539 | 0.044 | 0.652 | 0.459 | 0.000 | 0.000 | 0.000 |
| "the sound of {}" | 0.521 | 0.577 | 0.052 | 0.669 | 0.477 | 0.000 | 0.000 | 0.000 |
| "a video of {}" | 0.566 | 0.600 | 0.054 | 0.709 | 0.527 | 0.000 | 0.000 | 0.000 |
| template mean | 0.539 | 0.592 | 0.055 | 0.686 | 0.477 | 0.000 | 0.000 | 0.000 |

## Off-screen AP by clip slice

| | offscreen_ap[voice_over] | offscreen_ap[background_music] | offscreen_ap[static_image] | offscreen_ap[no_flags] |
|---|---|---|---|---|
| "{}" | 0.050 | 0.059 | 0.227 | 0.024 |
| "the sound of {}" | 0.050 | 0.064 | 0.244 | 0.032 |
| "a video of {}" | 0.042 | 0.057 | 0.269 | 0.037 |
| template mean | 0.050 | 0.067 | 0.262 | 0.034 |

## Sanity checks

| | top1_original_label_a | top1_original_label_v | mean_prob_a_positive | mean_prob_a_negative |
|---|---|---|---|---|
| "{}" | 0.414 | 0.413 | 0.001 | 0.000 |
| "the sound of {}" | 0.446 | 0.446 | 0.001 | 0.000 |
| "a video of {}" | 0.456 | 0.451 | 0.001 | 0.000 |
| template mean | 0.465 | 0.452 | 0.001 | 0.000 |

Top-1 on the original single VGGSound label: the PE-AV paper reports 47.1% (A→T) and 48.0% (V→T) on VGGSound with its own prompts. Values far below that mean the encoder or preprocessing is broken.

Best template by off-screen AP: template mean: thresholds A ≥ 0.05, V < 0.05. Per-class AP for it: `per_class.csv`.

Pairs: 1,803 audible, of which 731 off-screen.
