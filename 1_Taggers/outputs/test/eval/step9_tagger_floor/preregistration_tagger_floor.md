# Pre-registration: tagger floor for mAP (written before the test run)

**Why.** mAP ranks every (clip, class) cell, but only cells reached by a judged sound get a score; all others
are 0 and tie at the bottom. With the LLM mapping, 901 of the 1,493 test off-screen pairs have score 0. The audio
tagger has a score for most cells (`clip_scores`, every AudioSet class whose best sustained score is >= 0.01), but
the scoring only uses it for judged sounds. This was found by analysing the test scores (step 8), so, as for
step 8, the rule is fixed here before it is run, and nothing is tuned.

**Rule** (`evaluate.py --tagger-floor 0.01`).

- Tagger score of a cell: the highest tagger strength (as in step 7: the clip score's `mean`, or an event's
  confidence) among the AudioSet labels the class map (step 2) links to that VGGSound class; 0 if none.
- For every cell whose judge score is 0, the score becomes **0.01 × tagger score**. Cells with a judge score are
  not changed.
- The smallest non-zero judge score on test is 0.0316 and a tagger score is at most 1, so every cell the judge
  scored stays above every floor-only cell: the judge's ranking is kept and the floor only orders the cells it
  left at 0. (This check uses scores, not labels.)
- F1 is unchanged: it uses the judge's `remove`, not the score.

**Runs.** Both pipelines, with the class map (step 7) and with the LLM mapping (step 8): four runs, each once,
all reported next to the runs without the floor. The value 0.01 is not varied.

**Known contact with test.** The idea came from looking at test scores (how many off-screen pairs have score 0 but
a tagger score). No value was tuned on test. It should be confirmed on the dev subset.
