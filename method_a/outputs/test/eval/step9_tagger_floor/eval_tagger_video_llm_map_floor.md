# Off-screen evaluation: `llm_judge_tagger_video`

1474 clips, 309 classes, 1493 off-screen pairs (2.7% in classes with no AudioSet match). Sounds placed by LLM (outputs/test/vgg_map_tagger_video/_all.json). Tagger floor 0.01 on cells the judge left at 0 (mAP only).

| | mAP off | F1 off (judge) | precision | recall |
|---|---|---|---|---|
| plain mapping | 0.214 | 0.253 | 0.347 | 0.199 |
| mapping oracle | 0.226 | 0.282 | 0.484 | 0.199 |

Clip level (flags VGGSounder gives per clip, not per class):

| | F1 | precision | recall |
|---|---|---|---|
| background_music | 0.757 | 0.809 | 0.711 |
| voice_over | 0.683 | 0.598 | 0.795 |

Where the off-screen pairs go (strongest verdict among the sounds landing in their class):

| | pairs | share |
|---|---|---|
| class has no AudioSet match | 0 | 0.0% |
| judge: off_screen (found) | 297 | 19.9% |
| judge: uncertain | 124 | 8.3% |
| judge: on_screen | 108 | 7.2% |
| judge: false_detection | 36 | 2.4% |
| no judged sound lands in this class | 928 | 62.2% |

F1 off (judge) by clip slice: voice_over 0.439, background_music 0.188, static_image 0.275, none of these 0.132

Sounds: candidate_classes_total 3245, mapped_sounds 2148, sounds[false_detection] 1820, sounds[off_screen] 740, sounds[on_screen] 828, sounds[uncertain] 690, unmapped_sounds[false_detection] 1429, unmapped_sounds[off_screen] 230, unmapped_sounds[on_screen] 32, unmapped_sounds[uncertain] 239
