# v0 zero-shot: pe-av-large on val (765 clips)

No training. A and V are PE-AV's own audio-text and video-text logits for each class prompt (mean of the prompt templates, the same queries v1 uses): `z = emb · text · scale + bias`.

## Metrics

| | mAP A | mAP V | mAP off | F1 A | F1 V | F1 off | P off | R off | clip acc off |
|---|---|---|---|---|---|---|---|---|---|
| v0 zero-shot | 0.539 | 0.592 | 0.290 | 0.362 | 0.415 | 0.121 | 0.098 | 0.159 | 0.111 |

| | acc A | acc V | acc off | clip acc off |
|---|---|---|---|---|
| v0 zero-shot | 0.991 | 0.994 | 0.993 | 0.111 |

Off-screen threshold (all classes; best off-screen F1 on val): O = σ(z_A)·(1−σ(z_V)) ≥ 0.000652. Diagnostic head thresholds (best A / V F1): A ≥ -7.45 (p ≥ 0.000582), V ≥ -6.91 (p ≥ 0.001). Tuned on val, so the thresholded numbers are a little optimistic. v0's raw probabilities are tiny (bias ≈ −10), so its thresholds (and t_O) sit far below 0.5.

Off-screen F1 and clip accuracy by clip slice:

| | F1 off: voice-over | F1 off: background music | F1 off: static image | F1 off: none of these | clip acc: voice-over | clip acc: background music | clip acc: static image | clip acc: none of these |
|---|---|---|---|---|---|---|---|---|
| v0 zero-shot | 0.064 | 0.136 | 0.303 | 0.102 | 0.098 | 0.178 | 0.185 | 0.090 |

## Sanity check

Top-1 on the original single VGGSound label: A 46.5%, V 45.2%. The PE-AV paper reports 47.1% (A→T) and 48.0% (V→T) on VGGSound with its own prompts; values far below that mean the encoder or preprocessing is broken.

Pairs: 1,803 audible, of which 731 off-screen. Per class: `per_class.csv`. Val logits: `val_logits.npz`. Figures: `notebooks/02_v0_zero_shot.ipynb`.
