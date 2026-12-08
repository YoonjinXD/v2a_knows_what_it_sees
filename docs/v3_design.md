# v3: an off-screen decoder that reads the audio and video answers

Status: trained (2026-12-07). v3 (cross-fit, 2026-12-07): mAP off 0.515 / 0.505, F1 off 0.485 / 0.472 against `v1_r5_off_mixup`'s 0.446 / 0.438 and 0.457 / 0.464. Its val answers are the mean of the 4 fold models, which are better than one model's (mAP A 0.650 vs 0.610, V 0.704 vs 0.680; the product rule on them: mAP off 0.432); over that product rule v3 adds +0.083 / +0.073, like the in-sample control over its own (+0.075 / +0.057). It also beats averaging the v1 heads' logits (2 seeds 0.461, 4 runs 0.467). Val mAP off peaks between epochs 3 and 14 (0.50 ± 0.01) and falls to 0.40 by epoch 30 (val loss lowest at epochs 3–6), so the best-epoch pick flatters it by ~0.01. Figure: [figures/v3_pipeline.png](figures/v3_pipeline.png)
(`docs/figures/scripts/v3_pipeline.py`). How to run: [method_b/cluster/README.md](../method_b/cluster/README.md#v3-steps-9-and-10).

## Pipeline

1. **Audio decoder** (frozen, from v1): for each class j, "can it be heard?" → A_1 … A_309.
2. **Video decoder** (frozen, from v1): for each class j, "can it be seen?" → V_1 … V_309.
3. **Off-screen decoder** (trained): for each class k, "heard but not seen?" → O_k.
   - **Keys / values:** all 618 answers from steps 1 and 2. One answer is one token, e.g. "A of dog barking =
     0.92" = the class's text embedding (projected) + an A / V tag + the value (a small MLP on the answer). The
     class and the tag have to be in the token, or the decoder could not tell the 618 numbers apart.
   - **Query:** the text embedding of class k, plus class k's own two answers (A_k, V_k).
   - **Size:** 2 layers, d = 512, 8 heads, the same body and class-specific readout as the other decoders
     (11.5M parameters).
4. **Decision:** off-screen if O_k ≥ t_O (one threshold, tuned on val, as before).

There is no product rule. The off-screen decoder learns "heard and not seen" itself, from the off-screen labels
(A = 1 and V = 0), with BCE.

**What is new:** class k can use **every** class's answers, not only its own. For example, "male speech" can
check V of "man speaking".

**Why the query carries the class's own answers.** With the text embedding alone, the decoder first has to find
class k's two answers among the 618 tokens before it can learn anything: at the start its attention is spread
evenly, so its own answers make up 2 of 618 inputs and the gradient that would teach it where to look is tiny. On
planted answers (noisy copies of the true A / V labels, the fixture of `method_b/tests/test_v3.py`), the text-only query
never learned: off-screen mAP stayed at the class prior (0.09) for 40 epochs while the product rule on the same
answers scored 1.0. With its own answers in the query it reached 1.0 within 4 epochs. The attention over all 618
answers is unchanged, so the cross-class reading is still there. The text-only query remains an option
(`model.own_answers: false`).

## Design decision: keep the A / V decoders class-aligned and supervised

We could drop the A / V class outputs and let v3 read free latent slots. We don't, for four reasons:

1. The A / V labels are the dense supervision. Off-screen positives are ~0.3% of pairs, and an off-screen head
   learned from scratch stalled.
2. Hear-only / see-only decoders are the project's anti-cheating idea.
3. The A / V columns drive the diagnostics (F1 A / V, the oracle check, on-screen vs absent) and the slides.
4. Dropping them would change two things at once.

## Pre-check: are the frozen answers more confident on train? (done)

v3 trains on A / V answers from decoders that were themselves trained on the same clips. Check: train vs val BCE
of `v1_r5_off_mixup` at its best epoch ([evaluation/results/v3_check/bce_gap.md](../evaluation/results/v3_check/bce_gap.md),
[figures/v3_calibration_check.png](figures/v3_calibration_check.png)).

| v1_r5_off_mixup | A val / train | V val / train |
|---|---|---|
| seed 0 | 1.50 | 1.36 |
| seed 1 | 1.82 | 1.65 |

The training-clip answers are clearly tighter than the val ones. A v3 that learns on them would trust A and V more
than it should on val.

**Fix (training detail only, the pipeline does not change):** make the training-clip answers the way val answers
are made, by a decoder that never saw the clip. Split train into 4 folds (whole YouTube videos per fold, classes
spread evenly: `data/splits.py: crossfit_folds`), train the `v1_r5_off_mixup` setting 4 times on 3 folds each
(`v1_r5_fold0..3`, `crossfit.folds=4 crossfit.index=<i>`), and let each run answer the held-out fold. On val, v3
reads the mean of the 4 runs' answers, so its mAP A / V columns are those of a 4-model average, not of
`v1_r5_off_mixup`.

## Runs (val only, best epoch by `map_off`)

| run | what it tests |
|---|---|
| `v1_r5_off_mixup` / `_s1` (exist) | baseline: mAP off 0.446 / 0.438, F1 off 0.457 / 0.464 |
| `v3`, `v3_s1` | the pipeline above, cross-fit answers for train |
| `v3_insample`, `v3_insample_s1` | the same, trained on the ordinary (in-sample) answers of `v1_r5_off_mixup`: does cross-fitting matter? |

Seeds vary the v3 decoder; the 4 fold runs are trained once (seed 0).

**Success:** mAP off above the baseline on **both** seeds by more than seed noise (~0.01). Also report F1 off at
t_O, the voice-over and background-music slices, and the predict-nothing row. Each run's `eval.json` also has the
product rule on the same answers (`map_off_product`, `f1_off_product`).

**For the talk:** the off-screen decoder's attention (`models/v3.py: forward_with_attention`, needs the run's
`best.pt`). On the default clip (`oRLzsvwP-0I_000030`), which answers does "male speech" look at?

## Code

| file | what |
|---|---|
| `method_b/v2a_offscreen/models/v3.py` | `AnswerDecoder` (answer tokens, query, decoder, readout), `load_v3` |
| `method_b/v2a_offscreen/training/answers.py` | where the answers come from: cross-fit held-out files or in-sample (`answer_split`) |
| `method_b/v2a_offscreen/training/train_v3.py` | v3 training; writes the files of a v1 run with the learned head, so `evaluation/evaluate.py` and notebook 02's run table read v3 runs as they are |
| `method_b/v2a_offscreen/training/train_v1.py` | `crossfit.*`: train on 3 of 4 folds, answer the 4th (`outputs/stage1/<run>/heldout_logits.npz`) |
| `configs/model/v3.yaml`, `method_b/scripts/train_v3.py`, `method_b/scripts/answer_split.py` | config and entry points |
| `method_b/cluster/09_v3_answers.sh`, `method_b/cluster/10_train_v3.sh` | the two cluster steps |
| `method_b/tests/test_v3.py` | folds, held-out answers, v3 learning planted answers, checkpoint reload, re-scoring |

## Order

1. ~~Pre-check~~ (done).
2. Cluster step 9: the 4 fold runs and the in-sample answers (5 GPU jobs at once, ~15–25 min).
3. Cluster step 10: `v3`, `v3_s1`, `v3_insample`, `v3_insample_s1` (minutes each).
