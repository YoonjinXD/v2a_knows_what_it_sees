# Off-screen evaluation: `llm_judge_tagger_caption_video`

1474 clips, 309 classes, 1493 off-screen pairs (2.7% in classes with no AudioSet match, never findable). Sounds placed by class map (data/class_map_vggsound_audioset.json). Tagger floor 0.01 on cells the judge left at 0 (mAP only).

| | mAP off | F1 off (judge) | precision | recall |
|---|---|---|---|---|
| plain mapping | 0.206 | 0.221 | 0.185 | 0.275 |
| mapping oracle | 0.262 | 0.329 | 0.411 | 0.275 |

Clip level (flags VGGSounder gives per clip, not per class):

| | F1 | precision | recall |
|---|---|---|---|
| background_music | 0.752 | 0.815 | 0.697 |
| voice_over | 0.691 | 0.659 | 0.726 |

Where the off-screen pairs go (strongest verdict among the sounds landing in their class):

| | pairs | share |
|---|---|---|
| class has no AudioSet match | 41 | 2.7% |
| judge: off_screen (found) | 410 | 27.5% |
| judge: uncertain | 195 | 13.1% |
| judge: on_screen | 174 | 11.7% |
| judge: false_detection | 62 | 4.2% |
| no judged sound lands in this class | 611 | 40.9% |

F1 off (judge) by clip slice: voice_over 0.340, background_music 0.192, static_image 0.264, none of these 0.143

Sounds: candidate_classes_total 12754, mapped_sounds 2968, sounds[false_detection] 1612, sounds[off_screen] 783, sounds[on_screen] 998, sounds[uncertain] 2115, unmapped_sounds[false_detection] 694, unmapped_sounds[off_screen] 244, unmapped_sounds[on_screen] 155, unmapped_sounds[uncertain] 1447
