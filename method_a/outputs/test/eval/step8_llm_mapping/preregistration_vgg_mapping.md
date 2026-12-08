# Pre-registration: LLM mapping to VGGSound classes (written before the test run)

**Why.** The first test scoring (`eval_*.md`) showed that the AudioSet → VGGSound class map costs a lot: each
judged sound lands in 4.4 VGGSound classes on average, and the mapping oracle (each sound only in its right
class) raises mAP off from 0.151 to 0.202 for `tagger_caption_video`. Also, 1,238 caption-only sounds have no
AudioSet labels and are never scored. There is no time to develop this on the dev subset, so the change is
kept to one step and every setting is fixed here, before it is run on test.

**What changes.** Only how a judged sound is placed in the 309 VGGSound classes.

- The judge outputs (`outputs/test/llm_judge_<variant>/`) are reused unchanged: same sounds, verdicts,
  `remove`, spans and SAM prompts. The judge is not run again.
- One extra LLM call per clip (`code/map_to_vggsound.py`, model `claude-haiku-5-5`, effort `low`) gets the
  list of 309 VGGSound class names and, for each judged sound, its name, AudioSet labels, evidence and the
  judge's reason. It returns, for each sound, **at most 3 classes from the list, best first, or none**.
  It does not see verdicts, labels, or any answer key.
- `evaluate.py --vgg-classes` places each sound in exactly those classes instead of the class map.

**What stays the same (all values set before the first test run).**

- Score of a sound = verdict weight × tagger strength. Weights: off_screen 1, uncertain 0.5, on_screen 0,
  false_detection 0. Tagger strength: best clip score of the sound's AudioSet labels; 0.5 when the tagger
  never scored them (this is the existing `--missing-strength` default, and covers caption-only sounds).
- F1 off uses the judge's own `remove` decision, no threshold, `--no-threshold-search`.
- Same 1,474 test clips, labels `vggsounder+background-music.csv`, same metric code.

**Run once.** Both variants (`tagger_video`, `tagger_caption_video`) are mapped and scored once. The result is
reported next to the original scoring, whatever it is. No setting above is changed after seeing it.

**Known contact with test.** The idea came from analysing the first test scoring (the mapping oracle and the
caption-only check), so this is not a fully blind design: the choice of *what* to change was informed by test,
but no value was tuned on it. The result should be confirmed on the dev subset when there is time.
