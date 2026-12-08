# Off-screen evaluation: `llm_judge_tagger_caption_video`

1474 clips, 309 classes, 1493 off-screen pairs (2.7% in classes with no AudioSet match). Sounds placed by LLM (outputs/test/vgg_map_tagger_caption_video/_all.json). Tagger floor 0.01 on cells the judge left at 0 (mAP only).

| | mAP off | F1 off (judge) | precision | recall |
|---|---|---|---|---|
| plain mapping | 0.218 | 0.301 | 0.385 | 0.247 |
| mapping oracle | 0.230 | 0.314 | 0.429 | 0.247 |

Clip level (flags VGGSounder gives per clip, not per class):

| | F1 | precision | recall |
|---|---|---|---|
| background_music | 0.752 | 0.815 | 0.697 |
| voice_over | 0.691 | 0.659 | 0.726 |

Where the off-screen pairs go (strongest verdict among the sounds landing in their class):

| | pairs | share |
|---|---|---|
| class has no AudioSet match | 0 | 0.0% |
| judge: off_screen (found) | 369 | 24.7% |
| judge: uncertain | 223 | 14.9% |
| judge: on_screen | 130 | 8.7% |
| judge: false_detection | 22 | 1.5% |
| no judged sound lands in this class | 749 | 50.2% |

F1 off (judge) by clip slice: voice_over 0.501, background_music 0.237, static_image 0.345, none of these 0.190

Sounds: candidate_classes_total 4504, mapped_sounds 3353, no_tagger_score[off_screen] 2, no_tagger_score[on_screen] 8, no_tagger_score[uncertain] 596, sounds[false_detection] 1612, sounds[off_screen] 783, sounds[on_screen] 998, sounds[uncertain] 2115, unmapped_sounds[false_detection] 1205, unmapped_sounds[off_screen] 86, unmapped_sounds[on_screen] 54, unmapped_sounds[uncertain] 810
