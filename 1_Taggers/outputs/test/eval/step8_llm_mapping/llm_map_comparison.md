# Test results: AudioSet class map vs. LLM class mapping (run once, as pre-registered)

Same judge outputs, same scoring; only the step that places each judged sound in VGGSound classes differs.
Rules: `preregistration_vgg_mapping.md`. Full reports: `../step7_class_map/eval_<pipeline>.md` (class map) and
`eval_<pipeline>_llm_map.md` (LLM mapping). 1,474 clips, 1,493 off-screen pairs, `--no-threshold-search`.

| Pipeline | Class placement | mAP off | F1 off | Precision | Recall | Correct | False alarms |
|---|---|---|---|---|---|---|---|
| `tagger_video` | AudioSet class map | 0.114 | 0.226 | 0.202 | 0.257 | 383 | 1,517 |
| `tagger_video` | **LLM mapping** | **0.127** | **0.253** | 0.347 | 0.199 | 297 | 559 |
| `tagger_video` | (class map oracle, upper bound) | 0.154 | 0.326 | 0.446 | 0.257 | 383 | 475 |
| `tagger_caption_video` | AudioSet class map | 0.151 | 0.221 | 0.185 | 0.275 | 410 | 1,812 |
| `tagger_caption_video` | **LLM mapping** | **0.154** | **0.301** | 0.385 | 0.247 | 369 | 589 |
| `tagger_caption_video` | (class map oracle, upper bound) | 0.202 | 0.329 | 0.411 | 0.275 | 410 | 588 |

**What changed.**

- False alarms drop by about two thirds (1,517 → 559; 1,812 → 589). A placed sound now lands in 1.5 / 1.3
  classes instead of 4.4. For `tagger_caption_video` the false alarms are as low as the oracle's (589 vs 588).
- Recall drops. `tagger_video` loses 87 correct pairs and gains 1; `tagger_caption_video` loses 66 and gains 25.
  Most losses are speech: for an unspecified "speech" the LLM picks male or female speech, or none, where the
  class map put it in all three speech classes. 230 (`tagger_video`) and 86 (`tagger_caption_video`) off-screen
  sounds get no class at all, mostly "background music", which has no VGGSound class.
- Caption-only sounds: 616 of 1,238 now get a class and enter the mAP ranking as `uncertain`. This adds little
  to mAP (0.151 → 0.154); the gain from the mapping in mAP is small for both pipelines.
- Clip-level background-music and voice-over F1 do not depend on the class step and are unchanged.

**Conclusion.** With the LLM mapping, F1 off rises from 0.226 to 0.253 (`tagger_video`) and from 0.221 to
0.301 (`tagger_caption_video`), and the captioner now helps F1 as well as mAP. The remaining gap to the oracle
is recall lost on unspecified speech. The idea for this step came from analysing the first test scoring; no
setting was tuned on test, but the result should be confirmed on the dev subset.
