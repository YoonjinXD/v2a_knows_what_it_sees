# Off-screen evaluation: `llm_judge_tagger_video`

1474 clips, 309 classes, 1493 off-screen pairs (2.7% in classes with no AudioSet match, never findable). Sounds placed by class map (data/class_map_vggsound_audioset.json). Tagger floor 0.01 on cells the judge left at 0 (mAP only).

| | mAP off | F1 off (judge) | precision | recall |
|---|---|---|---|---|
| plain mapping | 0.184 | 0.226 | 0.202 | 0.257 |
| mapping oracle | 0.231 | 0.326 | 0.446 | 0.257 |

Clip level (flags VGGSounder gives per clip, not per class):

| | F1 | precision | recall |
|---|---|---|---|
| background_music | 0.757 | 0.809 | 0.711 |
| voice_over | 0.683 | 0.598 | 0.795 |

Where the off-screen pairs go (strongest verdict among the sounds landing in their class):

| | pairs | share |
|---|---|---|
| class has no AudioSet match | 41 | 2.7% |
| judge: off_screen (found) | 383 | 25.7% |
| judge: uncertain | 162 | 10.9% |
| judge: on_screen | 151 | 10.1% |
| judge: false_detection | 144 | 9.6% |
| no judged sound lands in this class | 612 | 41.0% |

F1 off (judge) by clip slice: voice_over 0.370, background_music 0.175, static_image 0.236, none of these 0.137

Sounds: candidate_classes_total 12493, mapped_sounds 2851, sounds[false_detection] 1820, sounds[off_screen] 740, sounds[on_screen] 828, sounds[uncertain] 690, unmapped_sounds[false_detection] 686, unmapped_sounds[off_screen] 237, unmapped_sounds[on_screen] 100, unmapped_sounds[uncertain] 204
