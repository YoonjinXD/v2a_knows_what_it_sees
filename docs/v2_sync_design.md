# v2 design: the Sync decoder (phase 4)

Status: **implemented 2026-12-03** (code, tests, [cluster step 7](../method_b/cluster/README.md#v2-round-1-step-7)); no
cluster runs yet. The four open decisions were settled the same day with the recommended options (section 8).
Section numbers refer to [project_overview.md](project_overview.md).

## 1. What v2 adds

v1 answers two questions per class: can I hear it (A), can I see it (V). v2 adds the third from Section 4:
**is the thing I see making the sound right now (S)?** It targets the case v1 cannot catch: a person is
visible, laughter is heard, but the visible person is not the one laughing.

v2 changes only the S column. A and V are the chosen v1 baseline run, **frozen**, so the v2 against v1 comparison
measures S alone. In the code, v2 reads the base run's saved val logits (`base_run`), so its A and V columns are
v1's exactly and no v1 checkpoint is needed. The decision rule becomes

    O = σ(z_A) · (1 − σ(z_V) · σ(z_S)),   off-screen if O ≥ t_O

with one t_O for all classes, tuned on val, exactly as in v1 (`inference/decision.py: score` already takes
`z_s`).

## 2. What we know before building it

From a probe on the laptop (13 cached val clips, PE-AV large in float16; one-off script, not in the repo) and
from v1's val logits.

**The fusion encoder can run on the tokens we already cache.** PE-AV's AV fusion module takes exactly the
cached `audio_tokens` (250 × 1792) and `video_tokens` (300 × 1792). It projects the video tokens, resamples
them to the audio rate (nearest, 300 → 250), concatenates the two streams per time step and runs 6 transformer
layers (hidden 1792, about 0.25B parameters) with a CLS token. Re-running only this module on cached tokens
reproduces PE-AV's own fused embedding exactly (cosine 1.0000 on 12 clips). It is fast: 117 windows of 6 s took
9 s on the Mac. **So v2 needs no new extraction step:** shifted and swapped inputs are built from the cache
and fused on the fly during training.

**PE-AV's pooled outputs ignore timing.** Shifting the audio against the video barely moves them, while
swapping in another clip's audio moves them a lot:

| Audio change (6 s window) | PE-AV AV-text logit of the clip's AV classes | Fused CLS moves | Fused tokens move |
|---|---|---|---|
| shifted ±0.2 s | −0.01 to +0.06 | 0.17–0.21 | 0.86 |
| shifted ±2 s | −0.02 to +0.03 | 0.31–0.35 | 0.90–0.92 |
| swapped with another clip | **−0.57** | **1.05** | **1.31** |

"Moves" = mean distance to the aligned window's output, as a share of that output's typical centred size.
A linear probe on pooled fused features (CLS, mean or max of the tokens) cannot tell aligned from 1 s-shifted
windows on held-out clips (ROC AUC 0.49–0.52, chance). So there is **no zero-shot S** (nothing like v0 for this
column), and **a sync head must read the fused tokens, not the CLS**. The fused tokens do carry the audio
position by position (they move almost as much under a 0.2 s shift as under 2 s), which is the necessary
ingredient. Whether a trained decoder can read alignment out of them is the first thing v2 has to show.

**On VGGSounder val, S can only add a little.** Only 5–8% of the true off-screen pairs get σ(z_V) ≥ 0.5 from
v1 (39 of 731 for v1_base, 56 for v1_e10); everywhere else V already does S's job. Even a perfect S (0 on every
true off-screen pair, 1 elsewhere) lifts v1's off-screen F1 only from 0.419 to 0.471 and mAP off from 0.379 to
0.434 (v1_e10: 0.412 → 0.478 and 0.401 → 0.452). A wrong S on an on-screen pair turns it into a false
off-screen call. **The main evidence for S has to come from the sync tests in section 6**, not from the
VGGSounder headline.

**There is enough data for the sync examples.** In train, 10,117 of 12,656 clips (80%) have at least one AV
(audible and visible) class, 18,580 AV pairs in all. Every class has at least 2 AV clips to swap with (302 of
309 have 10 or more). 482 YouTube videos have more than one clip, giving 311 same-video clip pairs that share
an AV class: the hardest swaps (same scene, different moment).

## 3. Model

    cached audio tokens ─┐                       ┌─ shift / swap (training only)
    cached video tokens ─┴─> [window, pairing] ──┴─> frozen PE-AV fusion ─> fused tokens (T × 1792)
                                                                               │
                         class queries: PE-AV text_av(prompt) ─> Sync decoder ─┴─> z_S (309)

- **Sync decoder**: the same `QueryDecoder` as A and V (2 layers, d = 512, class-specific readout), with
  PE-AV's `text_av` prompt embeddings as queries (the head that pairs with the fused embedding) and the fused
  tokens as memory. About 10.5 M trained parameters.
- **Frozen fusion**: a new `AVFusion` wrapper loads only the fusion weights (projections, CLS/ResNet embedder,
  6 layers, norm, output) from the PE-AV checkpoint and runs them under `no_grad`.
- **Input (decided: both in round 1).** The overview's plan is PE-AV's fused tokens (`input: pe_fusion`). The
  probe says PE-AV's fusion was not trained to care about timing, so round 1 also runs a control
  (`input: learned`): the decoder reads the raw audio and video tokens (video resampled to the audio rate) through
  a small fusion trained from the sync examples alone (per-time concatenation, a learned position embedding and
  2 transformer layers). If the frozen fused tokens do as well, keep them.

## 4. Sync examples (Section 5, "How we make the sync answers ourselves")

Every training example is a **6 s window**: 150 audio tokens and 180 video frames, starting on a 0.2 s grid
(5 audio tokens = 6 frames, so the two streams stay exactly aligned). All examples have the same length, so
length or padding cannot reveal the answer. Every clip has at least 8 s of real media (shorter ones are
excluded), so a 6 s window leaves 2–4 s of room for the shift; windows never reach into padding.

| Example | Video window | Audio window | S label |
|---|---|---|---|
| Matching | clip i, start s | clip i, start s | 1 |
| Shifted | clip i, start s | clip i, start s + δ, 1.0 s ≤ \|δ\| ≤ 2.0 s | 0 |
| Swapped, same class | clip i | clip j: another YouTube video with an AV class in common with i | 0 |
| Swapped, same video | clip i | clip j: another clip of the same YouTube video, sharing an AV class (311 pairs) | 0 |

- **Which pairs get a loss.** S is only asked where both halves of the question exist: class k must be audible
  in the audio's source clip and visible in the video's source clip (VGGSounder A/AV and V/AV marks). All other
  (clip, class) pairs are masked out, so S never learns plain visibility (V's job) or plain audibility (A's).
- **Mix**: half matching, a quarter shifted, a quarter swapped; when a clip has a same-video partner, half of its
  swaps use it. One example per train clip with an AV class per epoch, drawn afresh each epoch. To tune later.
- **Shifts of 0.2–1.0 s are left out at first**: slow sounds can look aligned at small offsets. They can come
  in later as hard negatives.
- **Continuous sounds (decided: an audio-only score).** Shifting wind or engine noise changes nothing, so a
  shifted example labeled 0 is noise (Section 10's risk). Each clip gets a stationarity score from its audio
  tokens alone, before training (`data/sync.py: audio_stationarity`: cosine similarity of its 1 s means, centred
  on the train mean token, at 1 and 2 s lags). Clips above the train 0.8 quantile (the 20% most stationary)
  get no shifted examples; a shift that is refused becomes a swap, so the share of negatives stays the same.
  The same rule skips **static-image clips** (VGGSounder flag): without motion a shift cannot be seen either.
  Rejected: (a) a fixed list of continuous classes (the overview's rule; a class is not always continuous),
  (c) no special case.
- **Label noise from cropping.** VGGSounder labels are per clip; a 6 s window can miss a short sound (a single
  bark at 9 s). Matching windows then teach S = 1 for a sound that is not in the window. 6 s of 10 s keeps
  this rare; a 7 s window is the alternative if it shows up.
- At inference the whole 10 s clip goes through the fusion and the decoder (no shifting). Whether training on
  6 s and testing on 10 s matters is checked on the val sync set (full clip against the mean over windows).

## 5. Training

- Train only the Sync decoder (and the control's small fusion layer); A, V and PE-AV stay frozen. Loss: BCE on
  the S logits over the unmasked pairs. Same optimiser and schedule as v1 (AdamW 5e-4, cosine, 30 epochs at
  most; v1 overfit after epoch 5–7, so 10–15 is likely enough).
- Cost: the fusion forward adds roughly 5 TFLOP per batch of 64 windows (tens of ms on an A100), so a run
  should take about as long as a v1 run (15–30 min). Tokens are already loaded into RAM as in v1 (~25 GB for
  train in float16).
- **Model selection (decided: val sync AUC)**: the epoch with the best `sync_auc`, the mean of two ROC AUCs on
  a fixed val sync set: matching against shifted and matching against swapped (section 6, first row). The mean
  keeps the easy swaps from hiding a failure on the shifts. Chosen over val mAP off, because S can move mAP off
  by at most ~0.05 and the selection would be mostly noise. The val sync set is built once with a fixed seed
  from val clips only.

## 6. Evaluation

All on val during development; test numbers once, at the end.

| Test | What it shows | Data |
|---|---|---|
| **Val sync set** | Did S learn sync at all? ROC AUC of S, matching against each kind of negative, reported separately: shifted (by size), swapped same class, swapped same video | 617 val clips with an AV class, one example of each kind (fixed seed) |
| **VGGSounder val, v2 against v1** | The usual table (mAP off, F1 off, precision, recall, slices, predict-nothing row) with O including S | 765 val clips |
| **The pairs S is for** | Of the true off-screen pairs with σ(z_V) ≥ 0.5 (39–56), how many v2 now calls off-screen; of the true on-screen pairs, how many S wrongly flips (the cost) | val |
| **Test-Sync** (Section 8) | Real "seen but not the source" cases, hand-labeled | to build (decide, below) |

**Shortcut to watch.** Swapped examples can be solved by content alone (another scene, other acoustics); the
table in section 2 shows PE-AV's fused CLS already moves strongly under a swap but hardly under a shift. If S scores well on swaps and near chance
on shifts, it has learned "does this audio belong to this scene", which says nothing about the person who is
visible but silent. That is why the shifted and same-video results are reported separately, and why
"S learned sync" means shifted AUC clearly above 0.5.

**Test-Sync (decided: from outside VGGSounder; who labels is open).** Section 8 plans 200–300 hand-labeled
clips. Taking them from our test split means someone looks at test clips, which hard rule 1 forbids during
development. Instead: clips from VGGSound that are not in VGGSounder, from YouTube videos that appear in none of
our splits, labeled without looking at model outputs. The team still has to decide who labels and how many.

## 7. Implementation

Done (2026-12-03; tests in `method_b/tests/test_pe_av.py`, `test_sync.py`, `test_v2_training.py`,
`test_metrics.py`):

1. `encoders/pe_av.py`: `AVFusion` keeps only the fusion weights (0.27B parameters) and reproduces the full
   model's fused tokens and CLS on a tiny random PE-AV, with and without padding.
2. `data/sync.py`: windows, the four kinds of examples, S labels and masks, the stationarity score, the fixed
   val sync set. Replaces the early `sync_examples.py` scaffold (circular shifts, never used).
3. `models/v2.py`: `SyncModel` (the Sync decoder on PE-AV's fused tokens, or on the learned fusion) and
   `load_sync`.
4. `eval/metrics.py`: `offscreen_score(z_a, z_v, z_s)`, `sync_scores` (AUC per kind), `sync_effect` (what S
   changes on real val pairs); `report.py: write_eval` stores `z_s`; `evaluation/evaluate.py` re-scores v2 runs.
5. `training/train_v2.py`, `method_b/scripts/train_v2.py` (`--check`), `configs/model/v2_sync.yaml`,
   `method_b/cluster/07_train_sync.sh`. A synthetic store with a planted timing signal is learned (shifted AUC 0.82–0.91
   with a tiny model), and a smoke run on the laptop with the real PE-AV weights on the cached clips runs end
   to end.

Next:

6. The round-1 runs on the cluster: frozen PE-AV fused tokens against the learned-fusion control
   ([method_b/cluster/README.md](../method_b/cluster/README.md#v2-round-1-step-7)).
7. `notebooks/04_v2_sync.ipynb`, the team notebook for v2, once there are results: S on a val clip (matching
   against shifted against swapped), the sync AUCs, v2 against v1 on val.

## 8. Decisions (2026-12-03)

1. **Input to the Sync decoder**: both in round 1, PE-AV's frozen fused tokens and the learned-fusion control.
2. **Continuous sounds**: an audio-only stationarity score; the 20% most stationary train clips, and
   static-image clips, get no shifted examples.
3. **Model selection**: val sync AUC (mean of matching vs shifted and matching vs swapped).
4. **Test-Sync**: VGGSound clips outside VGGSounder, from YouTube videos in none of our splits. Still open: who
   labels them and how many.
