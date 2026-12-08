# Test results: tagger floor for mAP (run once, as pre-registered)

Rule: `preregistration_tagger_floor.md`. Cells the judge left at score 0 get 0.01 × the tagger score of the
class (best tagger strength among the AudioSet labels the class map links to it). Cells with a judge score are
unchanged, and all of them stay above every floor-only cell (smallest judge score 0.0316). F1 does not use the
score and is unchanged. Full reports: `eval_<pipeline>[_llm_map]_floor.md`.

| Pipeline | Class step | mAP off | mAP off + floor | Oracle mAP | Oracle mAP + floor | F1 off |
|---|---|---|---|---|---|---|
| `tagger_video` | class map | 0.114 | **0.184** | 0.154 | 0.231 | 0.226 |
| `tagger_video` | LLM mapping | 0.127 | **0.214** | 0.137 | 0.226 | 0.253 |
| `tagger_caption_video` | class map | 0.151 | **0.206** | 0.202 | 0.262 | 0.221 |
| `tagger_caption_video` | LLM mapping | 0.154 | **0.218** | 0.165 | 0.230 | 0.301 |

- The floor fills about 135,000–138,000 of the 455,466 cells, including 743–928 of the 1,493 off-screen pairs
  that had score 0.
- mAP rises by 0.055–0.087 in every setting. Best: `tagger_caption_video` with the LLM mapping, mAP off 0.218 and
  F1 off 0.301.
- The gain is largest where more off-screen pairs had score 0 (`tagger_video`, LLM mapping: 928 filled).
- The repo's zero-shot PE-AV baseline has mAP off 0.290 on val; the gap shrinks from about 0.14 to about 0.07.

**Not measured:** the tagger floor alone, without the judge. It would show how much of the ranking comes from the
tagger and how much from the judge, but it was not pre-registered, so it was not run on test.

**Contact with test.** The idea came from looking at test scores. No value was tuned; 0.01 was fixed in advance
and not varied. To be confirmed on the dev subset.
