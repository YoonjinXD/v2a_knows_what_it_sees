# Off-screen detection results on the VGGSounder test split

1,474 clips × 309 VGGSound classes = 455,466 (clip, class) cells, of which 1,493 are off-screen (modality `A`).
Metrics are those of `v2a_knows_what_it_sees` (`scripts/share_metrics/measure_map_f1.py`):

- **mAP off**: per class, the average precision of the off-screen score over clips; mean over classes.
  Measures ranking, needs no threshold.
- **F1 off**: F1 of a yes/no decision over all cells. Ours is the judge's own `remove`; no threshold is tuned.
- **Correct** = off-screen cells the judge removed (true positives). **False alarms** = removed cells that are
  not off-screen (false positives). **Missed** = off-screen cells not removed (false negatives).

All runs use the same saved outputs of Modules 1–3 (audio tagger, audio captioner, video tagger, LLM judge). They
differ only in how judged sounds are turned into the score table. Every run used `--no-threshold-search`.

## Summary

| Pipeline | Class step | Tagger floor | mAP off | F1 off | Precision | Recall |
|---|---|---|---|---|---|---|
| `tagger_video` | class map (step 7) | – | 0.114 | 0.226 | 0.202 | 0.257 |
| `tagger_video` | LLM mapping (step 8) | – | 0.127 | 0.253 | 0.347 | 0.199 |
| `tagger_video` | class map | yes (step 9) | 0.184 | 0.226 | 0.202 | 0.257 |
| `tagger_video` | LLM mapping | yes (step 9) | 0.214 | 0.253 | 0.347 | 0.199 |
| `tagger_caption_video` | class map (step 7) | – | 0.151 | 0.221 | 0.185 | 0.275 |
| `tagger_caption_video` | LLM mapping (step 8) | – | 0.154 | **0.301** | 0.385 | 0.247 |
| `tagger_caption_video` | class map | yes (step 9) | 0.206 | 0.221 | 0.185 | 0.275 |
| `tagger_caption_video` | LLM mapping | yes (step 9) | **0.218** | **0.301** | 0.385 | 0.247 |

References from the repo (on **val**, 765 clips, because its test split is locked; its F1 threshold is tuned on
val): zero-shot PE-AV (v0) mAP off 0.290, F1 off 0.121; best trained model (v1_r5_off_mixup) mAP off 0.446,
F1 off 0.457. This is a comparison of scale, not a head-to-head result.

Clip-level F1 (background music and voice-over are per-clip flags, not classes) does not depend on the class step
or the floor: background music 0.757 / 0.752, voice-over 0.683 / 0.691 (`tagger_video` / `tagger_caption_video`).

## Step 7: AudioSet class map (the planned scoring)

Folder: `step7_class_map/`. Each judged sound is placed in every VGGSound class its AudioSet labels map to. Score
for mAP = verdict weight (off_screen 1, uncertain 0.5, others 0) × tagger strength (0.5 if the tagger never scored
the sound).

| Pipeline | mAP off | F1 off | Correct | False alarms | Missed | Oracle mAP | Oracle F1 |
|---|---|---|---|---|---|---|---|
| `tagger_video` | 0.114 | 0.226 | 383 | 1,517 | 1,110 | 0.154 | 0.326 |
| `tagger_caption_video` | 0.151 | 0.221 | 410 | 1,812 | 1,083 | 0.202 | 0.329 |

The *mapping oracle* keeps each sound only in the classes the labels say are heard in the clip. It uses the labels,
so it is an upper bound on what the class map costs, not a result. A mapped sound lands in 4.4 classes on average
(e.g. `Speech` → male, female and child speech), which is where most false alarms come from.

## Step 8: LLM class mapping (post-hoc, pre-registered)

Folder: `step8_llm_mapping/` (rules: `preregistration_vgg_mapping.md`; details: `llm_map_comparison.md`).
One Claude Haiku 5.5 call per clip picks at most 3 VGGSound classes for each judged sound, from its name, AudioSet
labels, evidence and the judge's reason. It does not see verdicts or labels. Everything else is as in step 7.

| Pipeline | Class step | mAP off | F1 off | Precision | Recall | Correct | False alarms |
|---|---|---|---|---|---|---|---|
| `tagger_video` | class map | 0.114 | 0.226 | 0.202 | 0.257 | 383 | 1,517 |
| `tagger_video` | LLM mapping | 0.127 | 0.253 | 0.347 | 0.199 | 297 | 559 |
| `tagger_caption_video` | class map | 0.151 | 0.221 | 0.185 | 0.275 | 410 | 1,812 |
| `tagger_caption_video` | LLM mapping | 0.154 | 0.301 | 0.385 | 0.247 | 369 | 589 |

- **False alarms drop by about two thirds.** A placed sound lands in 1.3–1.5 classes instead of 4.4. For
  `tagger_caption_video` the false alarms (589) match the class-map oracle's (588) without using any label.
- **Recall drops somewhat.** `tagger_caption_video` loses 66 correct pairs and gains 25; `tagger_video` loses 87
  and gains 1. Most losses are speech: for an unspecified "speech" the LLM picks one or two of male, female and
  child speech, or none, where the class map put it in all three.
- **The captioner now helps F1** (0.253 → 0.301). With the class map, the two pipelines had about the same F1
  (0.226 vs 0.221).
- **mAP barely moves** (0.151 → 0.154). 616 of 1,238 caption-only sounds now get a class, but they enter the
  table as `uncertain` with a low score.

## Step 9: tagger floor for mAP (post-hoc, pre-registered)

Folder: `step9_tagger_floor/` (rules: `preregistration_tagger_floor.md`; details: `tagger_floor_results.md`).
Every cell the judge left at score 0 gets 0.01 × the tagger score of its class (the best tagger strength among the
AudioSet labels mapped to it). Judge-scored cells are unchanged and stay above every floor-only cell (the smallest
judge score is 0.0316), so the floor only orders the cells the judge left at 0. F1 does not use the score.

| Pipeline | Class step | mAP off | + tagger floor | Off-screen pairs moved off 0 |
|---|---|---|---|---|
| `tagger_video` | class map | 0.114 | 0.184 | 803 |
| `tagger_video` | LLM mapping | 0.127 | 0.214 | 928 |
| `tagger_caption_video` | class map | 0.151 | 0.206 | 743 |
| `tagger_caption_video` | LLM mapping | 0.154 | 0.218 | 761 |

- mAP rises by 0.055–0.087 in every setting; F1 is unchanged.
- The off-screen pairs the floor reaches have a much higher tagger score than other cells (median 0.125 vs 0.014,
  `tagger_caption_video` with the LLM mapping), so they move ahead of most negatives.
- The gap to the repo's zero-shot PE-AV (0.290 on val) shrinks from about 0.14 to about 0.07.
- Not measured: the floor alone, without the judge (not pre-registered).

## Analysis: caption-only sounds

Folder: `analysis_caption_only/` (`code/caption_only_check.py`). In `tagger_caption_video`, 1,238 sounds come from
the caption only; the judge marks almost all of them `uncertain` and never removes them. Matching each one's name to
the clip's own labels by keywords (about 80% correct in a hand check of 40):

| Caption-only sound matches… | Count |
|---|---|
| an off-screen label (A) | 112 |
| an on-screen label (AV or V) | 141 |
| no label of the clip | 985 |

They reach 121 off-screen pairs, 107 of which no tagger sound reaches, so at most about +7% recall is available
there. By the same keyword match, the share of sounds that name a heard sound is 63.2% when tagger and caption
agree, 20.1% for caption-only and 16.5% for tagger-only sounds.

## How test was used

1. **Step 7** was the planned scoring: every choice fixed before any test score was seen, run once.
2. **Steps 8 and 9** are post-hoc. What to change was chosen after analysing earlier test scores, so they are not
   blind designs. Their rules were written down before each run (`preregistration_*.md`), they have no value tuned
   on test, each was run once, and all results are reported side by side.

Test has therefore been scored three times, each with fixed rules. Steps 8 and 9 should be confirmed on the dev
subset (`run_dev_pipeline_colab.ipynb`).
