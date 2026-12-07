# DL4M Final: training-free detection of off-screen sounds for video-to-audio (V2A)

A video-to-audio model should only produce sounds whose source is visible. This project builds a
**training-free pipeline** that lists the sounds in a clip and decides, for each one, whether its source is on
screen. The sounds it marks off-screen (background music, voice-over, sounds from outside the frame) are the ones a
later step would remove.

No model is trained. Off-the-shelf audio and video models describe the clip, and an LLM (Claude Haiku 5.5)
compares their outputs. The only tuned value, the audio tagger's threshold, was chosen on a separate dev subset.
The test split was scored once, with every scoring choice fixed beforehand.

**Main result** (VGGSounder test, 1,474 clips; metrics as in `v2a_knows_what_it_sees`):

| | mAP off | F1 off | background music, clip level F1 |
|---|---|---|---|
| tagger + video → judge | 0.114 | **0.226** | 0.757 |
| tagger + caption + video → judge | **0.151** | 0.221 | 0.752 |
| reference: repo's zero-shot PE-AV (v0), on **val**, threshold tuned on val | 0.290 | 0.121 | – |
| reference: repo's best trained model, on **val** | 0.446 | 0.457 | – |

The judge doubles the zero-shot baseline's F1 and is much better on voice-over clips (0.37 vs 0.06). It ranks
worse (mAP), because it scores only the sounds it detects. The main bottleneck is the audio tagger: 41% of the
off-screen sounds are never detected, so the judge never sees them. Details in [Results and analysis](#results-and-analysis).

---

## Contents

- [Pipeline](#pipeline)
- [Status](#status)
- [Folder layout](#folder-layout)
- [Data](#data)
- [Step by step](#step-by-step) (steps 0–7)
- [Results and analysis](#results-and-analysis)
- [Limitations and methodological notes](#limitations-and-methodological-notes)
- [Future work](#future-work)
- [Reproducing](#reproducing)
- [Archive](#archive-archiv)

---

## Pipeline

![Pipeline: PANNs and BEATs (audio taggers), Audio Flamingo 3 (audio captioner) and Qwen2.5-VL (video tagger) feed an LLM judge in two pipelines](figures/pipeline.png)

Figure source: `code/figures/pipeline_figure.py` (writes `figures/pipeline.png` and `.pdf`).

Two pipelines are compared: `tagger_video` (the judge sees Modules 1a and 2) and `tagger_caption_video` (the
judge also sees the AF3 caption).

---

## Status

| Step | What | Status |
|---|---|---|
| 0 | Pilot on 6 train clips, one notebook per module | done |
| 1 | Download the locked test split (1,474 clips) | done |
| 2 | VGGSound → AudioSet class map | done (v2) |
| 3 | Tune the audio tagger threshold on 150 dev clips | done: `PANNs >= 0.1 or BEATs >= 0.5` |
| 4 | Run Modules 1a, 1b and 2 on the test split | done, 1,474/1,474 each, 0 errors |
| 5 | LLM judge on the test split, two pipelines | done, 1,474/1,474 each, 0 errors |
| 6 | Module 4: remove the sounds with SAM Audio | not built |
| 7 | Evaluation of off-screen detection (as in `v2a_knows_what_it_sees`) | done, test scored once |

---

## Folder layout

The local folder mirrors the Google Drive folder `MyDrive/DL4M_final/`, where Colab reads and writes.

```
DL4M Final/
├── README.md
├── *.ipynb                       Colab notebooks (table below)
├── code/                         Python modules (the notebooks copy them to /content/)
│   ├── audio_tagger.py           Module 1a
│   ├── audio_captioner.py        Module 1b
│   ├── video_tagger.py           Module 2
│   ├── llm_judge.py              Module 3
│   ├── run_inference.py          runs Module 1a / 1b / 2 over a folder of clips, resumably
│   ├── make_class_map.py         step 2
│   ├── tune_threshold.py         step 3
│   ├── analyze_misses.py         step 3 (diagnostics)
│   ├── evaluate.py               step 7
│   ├── figures/pipeline_figure.py   draws figures/pipeline.png
│   └── beats/                    official BEATs source (microsoft/unilm), needed by audio_tagger.py
├── figures/                      pipeline.png / .pdf (the figure under Pipeline)
├── models/                       PANNs and BEATs checkpoints, 659 MB, git-ignored (AF3 and Qwen are downloaded in Colab)
├── data/
│   ├── vggsounder/               the 6 pilot clips (train split) + VGGSounder labels and metadata
│   ├── dev_subset/               150 dev clip ids (val split) + their labels
│   ├── class_map_vggsound_audioset.json   step 2 output
│   └── test_ids.txt              the 1,474 test ids (repo test.txt minus exclude.csv)
├── outputs/
│   ├── dev/                      step 3: threshold choice and miss analysis on the dev subset
│   └── test/                     steps 4, 5 and 7 on the 1,474 test clips
│       ├── audio_tagger/  audio_captioner/  video_tagger/      one JSON per clip each
│       ├── llm_judge_tagger_video/  llm_judge_tagger_caption_video/
│       └── eval/                 step 7: eval_<pipeline>.md / .json
└── archiv/                       superseded outputs and versions, kept for the record
```

On Drive only: `data/vggsounder_test.tar` (the 1,474 test clips, 3 GB), the dev tagger outputs
(`outputs/dev/audio_tagger/`), and the pilot judge runs (`outputs/pilot/`).

| Notebook | Step | Runtime |
|---|---|---|
| `setup_colab.ipynb`, `setup_audio_caption_colab.ipynb`, `setup_video_colab.ipynb` | 0: pilot, one per module | T4 GPU |
| `download_test_split_colab.ipynb` | 1: download the test split | CPU |
| `tune_audio_tagger_colab.ipynb` | 3: choose the tagger threshold | T4 GPU |
| `run_inference_colab.ipynb` | 4: Modules 1a, 1b, 2 on test | T4 GPU |
| `run_llm_judge_colab.ipynb` | 5: LLM judge on pilot and test | CPU |
| `run_dev_pipeline_colab.ipynb` | optional: the whole pipeline + evaluation on the 150 dev clips (not run) | T4 GPU |

**File naming.** Every output file starts with the clip id (`<YouTube id>_<start second>`, e.g.
`Rd4J03pDav8_000348`). Some YouTube ids start with `_` (19 test clips, e.g. `_2inBMAc3q0_000010`), so never skip
files by a leading `_`; skip only `_summary.json`, `_errors.jsonl` and `_batch*.json`. Every output folder has a
`_summary.json` (counts, settings, timing) and, if anything failed, an `_errors.jsonl` (failed clips are retried
on the next run).

---

## Data

| Set | Clips | Source | Used for |
|---|---|---|---|
| pilot | 6 | VGGSounder, **train** split | building and debugging every module |
| dev subset | 150 | VGGSounder, a fixed random sample of the **val** split | choosing the audio tagger threshold (step 3) |
| test | 1,474 | locked test split of `v2a_knows_what_it_sees` (1,493 minus 19 with broken media) | final results only |

Clips come from the HF dataset `11hu83/vggsound`, pinned at revision `dc7815aa…`. Each clip is 10 s:
`<clip id>/audio.wav` and `<clip id>/video.mp4`.

Labels come from VGGSounder v1.0, file `vggsounder+background-music.csv`. For each clip they list VGGSound classes
(309 in all), each marked `A` (heard, not seen = **off-screen**), `V` (seen, not heard) or `AV` (on-screen). Each
clip also has the flags `background_music`, `static_image` and `voice_over`. **The judge never sees labels**; they
are used only in steps 3 and 7.

**Same test set as the repo.** The repo's test split is `data/splits/test.txt` (1,493 clips). It excludes 19 at
load time (`exclude.csv`: 12 shorter than 8 s, 7 with silent audio). That leaves 1,474, and our ids match them
exactly. All 1,474 have labels in `vggsounder+background-music.csv`. Do not use `vggsounder.csv`: VGGSounder
leaves out every clip with background music there (3,055 clips), so it covers only 1,170 test clips.

---

## Step by step

### Step 0: pilot (6 train clips)

One setup notebook per module. Each installs its packages, mounts Drive, copies the code from
`DL4M_final/code/`, gets the weights, and runs the module on the 6 pilot clips.

| Notebook | Module | What it does |
|---|---|---|
| `setup_colab.ipynb` | 1a audio tagger | Installs `panns_inference`, downloads the BEATs source, copies the PANNs and BEATs checkpoints from Drive `models/`, runs `audio_tagger.py`. |
| `setup_audio_caption_colab.ipynb` | 1b audio captioner | Downloads Audio Flamingo 3 (~16.5 GB, 4-bit on a T4), fetches the 6 clips' audio from HF, captions them. |
| `setup_video_colab.ipynb` | 2 video tagger | Downloads Qwen2.5-VL, tags the 6 clips' video. |

Pilot outputs: `archiv/pilot_6clips_outputs/`. They used the old tagger setting (`mean >= 0.3`) and are the input
of the pilot judge runs in step 5.

### Step 1: download the test split

`download_test_split_colab.ipynb` (run once):

1. The 1,474 test ids are embedded in the notebook and checked against a sha256.
2. It downloads `audio.wav` + `video.mp4` for each id from the pinned HF revision (resumable).
3. Only when every clip is complete, it writes one uncompressed tar to Drive: `data/vggsounder_test.tar` (3 GB).

Later notebooks copy and unpack this tar into `/content/data/vggsounder_test/clips/` (about a minute).

### Step 2: VGGSound → AudioSet class map

The taggers predict AudioSet classes, while the labels are VGGSound classes. `code/make_class_map.py` writes
`data/class_map_vggsound_audioset.json`, which lists for each of the 309 VGGSound classes the AudioSet classes that
count as evidence for it (e.g. `"playing cello"` → `Cello`, `Bowed string instrument`). 46 VGGSound classes have no
AudioSet match (e.g. `slot machine`, `scuba diving`). v1 is in `archiv/`; v2 fixed the gaps found by
`analyze_misses.py` and widened entries by AudioSet parent classes.

```bash
python code/make_class_map.py data/vggsounder/metadata/classes.csv <audioset class_labels_indices.csv> data/class_map_vggsound_audioset.json
```

### Step 3: choose the audio tagger threshold on the dev subset

`tune_audio_tagger_colab.ipynb` runs the audio tagger on the 150 dev clips, saving per-class scores, then:

- **`code/tune_threshold.py`** scores a grid of 26 rules fixed in advance (`mean`, `max` and
  `PANNs >= a or BEATs >= b`) at clip level against the audible (A / AV) labels. It picks the rule with the
  **highest F2**, which weights recall 4× over precision, with ties going to higher precision. Recall is favoured
  because a sound the tagger misses can never be removed, while the judge can still reject a false alarm.
- **`code/analyze_misses.py`** lists the audible labels the chosen rule misses and what the tagger heard instead.

Result (`outputs/dev/threshold_choice_map_v2.md`, `outputs/dev/miss_analysis_map_v2.md`):

| Rule | Recall | Precision | F2 | AudioSet classes fired per clip |
|---|---|---|---|---|
| **chosen: `PANNs >= 0.1 or BEATs >= 0.5`** | 0.716 | 0.552 | 0.676 | 5.4 |
| loosest rule in the grid: `max >= 0.1` | 0.838 | 0.294 | 0.611 | 14.5 |
| pilot setting: `mean >= 0.3` | 0.575 | 0.781 | 0.607 | 2.6 |

`outputs/dev/threshold_choice.json` stores the choice; step 4 reads it. Its `metrics` block still holds the
numbers from class map v1 (recall 0.65, precision 0.53). Rerunning with map v2 gave the numbers above and chose the
same rule.

### Step 4: Modules 1a, 1b and 2 on the test split

`run_inference_colab.ipynb` needs a **T4 GPU runtime** (Runtime → Run all). It checks for a GPU, installs packages,
mounts Drive, copies `code/` and the tagger weights, and unpacks the test tar. Then it runs each module as its own
process through `code/run_inference.py`. Each process loads its model once, writes one JSON per clip to
`outputs/test/<module>/`, and skips clips already done, so after a Colab disconnect it resumes where it stopped.

| Module | Script | Model | Output per clip | Speed on test (T4) |
|---|---|---|---|---|
| 1a audio tagger | `audio_tagger.py` | PANNs Cnn14_DecisionLevelMax (32 kHz, frame-wise) + BEATs iter3+ AS2M cpt2 (16 kHz, 1 s window, 0.25 s hop) | `<clip>.events.json` | 0.21 s / clip |
| 1b audio captioner | `audio_captioner.py` | `nvidia/audio-flamingo-3-hf` (4-bit) | `<clip>.audio_caption.audio-flamingo-3-hf.json` | 21.4 s / clip |
| 2 video tagger | `video_tagger.py` | `Qwen/Qwen2.5-VL-7B-Instruct`, 2 fps, ≤ 360×640 px per frame | `<clip>.video_tags.json` | 48.1 s / clip |

**Module 1a, audio tagger.** Both models' probabilities are put on a shared 0.05 s grid. A class is active where
`PANNs >= 0.1 or BEATs >= 0.5`. Segments of the same class closer than 0.15 s are merged, and segments shorter
than 0.2 s are dropped. Output fields:
- `events`: the ensemble events, each with class, start, end and confidence. These go to the judge.
- `panns_events`, `beats_events`: each model's own events, saved for inspection. The judge does not get them;
  it sees each ensemble event's `panns_conf` and `beats_conf` instead.
- `clip_scores`: per class, the best score held for at least `min_dur` (used by steps 3 and 7).
- `config`: the settings used.

**Module 1b, audio captioner.** AF3 answers in two parts:
1. A neutral free caption ("describe all the sounds you hear").
2. Separate multiple-choice questions: speech present? → (only if yes) voice-over? Music present? → (only if
   yes) background score? plus a short description of the music.

The model only ever writes a caption, a letter or a short phrase. The script builds the JSON, so it is always well
formed. Fields: `free_caption`, `speech {present, voice_over}`, `music {present, background_score, description}`,
`raw_answers`.

**Module 2, video tagger.** Qwen2.5-VL describes only what is **visible**. Fields under `tags`: `scene`,
`visible_sound_sources` (each with `source`, `action`, `possible_sounds`, `time`), `people` (count, and whether
anyone is talking or singing on screen), `musical_instruments_visible`, `is_static_image`, `has_edited_overlay`,
`other_visible_objects`. If the JSON can't be parsed, `parse_error` is set and the judge gets `raw_response`.

All three folders hold 1,474/1,474 clips with no errors (tagger finished 2026-12-03, captioner 2026-12-04, video
tagger 2026-12-06).

### Step 5: LLM judge, two pipelines

`run_llm_judge_colab.ipynb` needs only a **CPU runtime**, because the judge calls the Claude API. The API key comes
from Colab Secrets (`ANTHROPIC_API_KEY`) and is never written into code.

`code/llm_judge.py` reads a clip's module outputs and asks **Claude Haiku 5.5** (`claude-haiku-5-5`, effort
`medium`, structured JSON output) to:

1. merge the detections into a list of distinct sounds, and
2. decide for each sound whether its source is visible.

| Pipeline (`--variant`) | The judge sees | Output folder |
|---|---|---|
| `tagger_video` | audio tagger + video tagger | `outputs/test/llm_judge_tagger_video/` |
| `tagger_caption_video` | audio tagger + AF3 caption + video tagger | `outputs/test/llm_judge_tagger_caption_video/` |

For each sound, the judge gives:

| Field | Meaning |
|---|---|
| `name`, `audioset_labels` | the sound and the tagger classes behind it |
| `evidence` | `tagger`, `caption` or `both` (always `tagger` in `tagger_video`) |
| `spans` | `[{start, end}]` in seconds, from the tagger events |
| `visible_source` | what in the video could make it, if anything |
| `verdict` | `on_screen`, `off_screen`, `uncertain` or `false_detection` |
| `remove` | `true` only for `off_screen` |
| `sam_prompt` | short text prompt for SAM Audio |
| `reason` | one or two sentences |

Each `<clip>.judge.json` also stores the clip's `remove` list, the `settings` (variant, model, effort, prompt
version and sha; a folder never mixes settings), the input file names, token `usage` and the `request_id`.

**Cross-check rule (caption pipeline, prompt v2).** A sound that **only** the caption mentions has no timestamps
and no second source, so it is forced to `uncertain` and never removed. Speech and music are the exception, because
AF3 answers dedicated yes/no questions about them.

The notebook first runs both pipelines on the 6 pilot clips (sync mode, a quick check). Then it sends the test
clips through the **Message Batches API** (half price). The batch id is saved in `_batch.json` and renamed to
`_batch_<id>.done.json` when the batch ends. Running the cell again only collects results; it never sends a
second batch.

Test run (`outputs/test/llm_judge_*/_summary.json`, 1,474/1,474 clips, 0 errors):

| | `tagger_video` | `tagger_caption_video` |
|---|---|---|
| sounds judged | 4,078 | 5,508 |
| off_screen (removed) | 740 | 783 |
| on_screen | 828 | 998 |
| uncertain | 690 | 2,115 |
| false_detection | 1,820 | 1,612 |
| clips with at least one removal | 632 | 632 |
| tokens in / out | 3.56 M / 1.82 M | 4.23 M / 2.45 M |
| cost (batch, $0.05 / $0.25 per M tokens) | ≈ $0.63 | ≈ $0.83 |

In the caption pipeline, 1,238 sounds come from the caption only. 1,219 of them are `uncertain` (the cross-check
rule), and only 3 are `off_screen`.

### Step 6: Module 4, SAM Audio (not built)

Planned: for every sound with `remove: true`, separate it from the mix using `sam_prompt` and `spans`, then
subtract it. A flag `--remove-verdicts off_screen,uncertain` would also remove `uncertain` sounds, a second
ablation from the saved verdicts at no extra API cost.

Starting point: in the team repo `v2a_knows_what_it_sees`, Stage 2 on `main` is only a plan
(`configs/stage2.yaml`; `src/v2a_offscreen/stage2/pipeline.py` raises `NotImplementedError`). Working SAM Audio
code is on the branch `DACVAE&PE-Core`, in `notebooks/dacvae_pe_core/01_dacvae_pe_core_smoke.ipynb` (section 6)
and `06_inspect_clip_and_sam_audio_colab.ipynb`. It loads `facebook/sam-audio-small` (gated on Hugging Face) and
calls `SAMAudioProcessor(audios=[mix], descriptions=[text])` and then
`model.separate(batch, predict_spans=False, reranking_candidates=1)`. That returns `target` (the named sound) and
`residual` (everything else, i.e. the audio with the sound removed). The processor also accepts time anchors
(`["+", start, end]`), which our judge's `spans` could fill.

### Step 7: evaluation

**Metrics.** The same as `v2a_knows_what_it_sees` (`scripts/share_metrics/measure_map_f1.py`,
`src/v2a_offscreen/eval/metrics.py`). They grade a table with one row per clip and one column per VGGSound class
(309). A cell is off-screen when VGGSounder marks that (clip, class) as modality `A`.

- **mAP off**: for each class, the average precision of the off-screen score over clips; the mean over classes
  with at least one off-screen clip. Needs a score per cell, no threshold.
- **F1 off**: precision, recall and F1 over all (clip, class) cells of a yes/no decision.

Our metric functions were checked against the repo's `measure_map_f1.py` on random tables, and they agree exactly.

**From judge output to the table** (`code/evaluate.py`). The judge outputs sounds, not a table, so:

1. *Class mapping.* Each judged sound has AudioSet labels. The inverted step 2 class map puts the sound in every
   VGGSound class one of its labels belongs to (e.g. `Speech` → male, female and child speech). Sounds with no
   AudioSet label (most caption-only sounds) or only unmapped labels (e.g. `Music`) land nowhere.
2. *Score* (for mAP): `weight[verdict] × tagger strength`. The weight is 1 for off_screen, 0.5 for uncertain and 0
   for on_screen and false_detection. The strength is the tagger's clip score (mean of PANNs and BEATs), the best
   over the sound's labels. Sounds the tagger never scored get 0.5.
3. *Decision* (for F1): the judge's own `remove`. No threshold is tuned.

**Extra measurements.**
- *Mapping oracle*: the same metrics if each sound landed only in those of its candidate classes that the labels
  say are heard in the clip (A or AV). It keeps verdicts, scores and detections unchanged, so it can't raise
  recall. It uses the labels, so it is an upper bound on what the coarse class map costs, not a result.
- *Clip level*: background music and voice-over are per-clip flags, not classes, so the table never sees them.
  "The judge removed a music sound" is scored against `background_music`, and "removed a speech sound" against
  `voice_over`.
- *Slices*: F1 off on voice-over, background-music, static-image and none-of-these clips, as in the repo.
- *Where the off-screen pairs go*: for each true off-screen cell, the strongest verdict among the judged sounds that
  land in its class.

**Test scored once.** Running the whole pipeline on the dev clips takes about 3 h, so it was not done. Instead,
every scoring choice above was fixed before looking at any test score, and test was scored once with
`--no-threshold-search`. That flag drops the "F1 at the best threshold on these clips", which on test would be tuning
on test. `run_dev_pipeline_colab.ipynb` can run the pipeline and the evaluation on the 150 dev clips if a change is
ever studied.

```bash
python code/evaluate.py --judge-dir outputs/test/llm_judge_tagger_video --tagger-dir outputs/test/audio_tagger \
    --labels data/vggsounder/metadata/vggsounder+background-music.csv --classes data/vggsounder/metadata/classes.csv \
    --class-map data/class_map_vggsound_audioset.json --ids data/test_ids.txt --no-threshold-search \
    --out outputs/test/eval/eval_tagger_video
```

---

## Results and analysis

All numbers are on the 1,474 test clips: 309 classes and 1,493 off-screen (clip, class) pairs. The full outputs
are in `outputs/test/eval/`.

### Main results

| | `tagger_video` | `tagger_caption_video` |
|---|---|---|
| **mAP off** | 0.114 | 0.151 |
| **F1 off** (judge's `remove`) | 0.226 (P 0.202, R 0.257) | 0.221 (P 0.185, R 0.275) |
| mapping oracle: mAP off | 0.154 | 0.202 |
| mapping oracle: F1 off | 0.326 (P 0.446, R 0.257) | 0.329 (P 0.411, R 0.275) |
| clip level, background music: F1 | 0.757 (P 0.809, R 0.711) | 0.752 (P 0.815, R 0.697) |
| clip level, voice-over: F1 | 0.683 (P 0.598, R 0.795) | 0.691 (P 0.659, R 0.726) |

F1 off by clip slice:

| | voice-over | background music | static image | none of these |
|---|---|---|---|---|
| `tagger_video` | 0.370 | 0.175 | 0.236 | 0.137 |
| `tagger_caption_video` | 0.340 | 0.192 | 0.264 | 0.143 |

### Comparison with `v2a_knows_what_it_sees`

| | Setting | Split | mAP off | F1 off | P off | R off |
|---|---|---|---|---|---|---|
| repo v0 zero-shot (PE-AV) | training-free | val (765) | 0.290 | 0.121 | 0.098 | 0.159 |
| ours, `tagger_video` | training-free | test (1,474) | 0.114 | 0.226 | 0.202 | 0.257 |
| ours, `tagger_caption_video` | training-free | test (1,474) | 0.151 | 0.221 | 0.185 | 0.275 |
| repo v1_r5_off_mixup (best mAP off) | trained | val (765) | 0.446 | 0.457 | 0.440 | 0.475 |
| predict nothing | | val | 0.005 | 0 | | |

| F1 off by slice | voice-over | background music | static image | none of these |
|---|---|---|---|---|
| repo v0 zero-shot | 0.064 | 0.136 | 0.303 | 0.102 |
| ours, `tagger_video` | 0.370 | 0.175 | 0.236 | 0.137 |
| ours, `tagger_caption_video` | 0.340 | 0.192 | 0.264 | 0.143 |
| repo v1_r5_off_mixup | 0.657 | 0.403 | 0.572 | 0.351 |

Repo numbers are from its `results/stage1/summary.md` and are on **val**, because its test split is still locked.
Its F1 uses a threshold tuned on val, which the repo notes is "a little optimistic"; ours uses no tuned threshold.
So this is a comparison of scale, not a head-to-head result.

- **F1: about twice the training-free baseline**, mostly from voice-over clips (0.37 vs 0.06). The judge reasons
  about whether a speaking person is visible; embedding similarity can't do that.
- **mAP: below the baseline.** mAP needs every cell ranked. PE-AV gives every cell a continuous score, while our
  pipeline scores only the sounds it detects and judges, so 64% of the true off-screen pairs have score 0 and tie at
  the bottom. The pipeline makes decisions rather than scoring every cell, so F1 describes it better.
- **Far below the trained model**, about half on both metrics and on every slice. That model is trained on 12,656
  clips and predicts the 309 VGGSound classes directly, with no class-map loss.

### Where the off-screen pairs are lost

For each of the 1,493 true off-screen pairs, the strongest verdict among the judged sounds that land in its class:

| | `tagger_video` | `tagger_caption_video` |
|---|---|---|
| judge: off_screen (found) | 383 (25.7%) | 410 (27.5%) |
| judge: uncertain | 162 (10.9%) | 195 (13.1%) |
| judge: on_screen | 151 (10.1%) | 174 (11.7%) |
| judge: false_detection | 144 (9.6%) | 62 (4.2%) |
| no judged sound lands in the class | 612 (41.0%) | 611 (40.9%) |
| class has no AudioSet match | 41 (2.7%) | 41 (2.7%) |
| **judge hit rate** (found ÷ pairs that reached the judge) | 45.6% (383 / 840) | 48.8% (410 / 841) |

1. **The audio tagger is the largest bottleneck (41%).** In 611 of the 612 "no judged sound" pairs, the tagger
   produced no event for any AudioSet class of that VGGSound class. The judge never saw these sounds, and nothing
   after the tagger can recover them. Both pipelines share the tagger, so this loss is identical in both.
2. **The judge gets about half of what it sees right (≈ 30% of all pairs lost here).** The two pipelines err
   differently. Without a caption, the judge often dismisses real sounds as `false_detection` (144). The caption
   cuts that to 62 but moves the sounds to `uncertain` (+33) and `on_screen` (+23) rather than `off_screen`. About
   10% become `on_screen` in both pipelines. The judge believed the source was visible, either because the video
   tags were too generous (e.g. a person on screen taken as the speaker) or because the labels themselves are
   debatable. The data can't tell these apart.
3. **The class map mostly costs precision.** A mapped sound lands in 4.4 VGGSound classes on average (e.g.
   `Speech` → male, female and child speech). The oracle roughly doubles precision (0.20 → 0.45) at the same
   recall, raising F1 from 0.23 to 0.33. That is still below the trained model's 0.46, so the class map is the
   third-largest loss, not the main one.
4. **The captioner raises mAP (0.114 → 0.151) but not F1.** It lowers precision (0.202 → 0.185) about as much
   as it raises recall. Its sounds rarely reach the table: 1,225 of the 1,238 caption-only sounds have no AudioSet
   label.
5. **Background music is handled well at the clip level** (F1 ≈ 0.75), even though the class-level metrics can't
   see it.

### Would a lower tagger threshold help?

Probably only a little. The dev data from step 3 (`outputs/dev/`) shows why:

- The loosest rule in the grid (`max >= 0.1`) raises dev recall only from 0.716 to 0.838. It sends 2.7× as many
  sounds to the judge (14.5 vs 5.4 classes per clip), most of them false alarms, and token cost grows with them.
- Many missed sounds score close to 0 (e.g. `Crowd` 0.00 / 0.03, `Laughter` 0.00 / 0.01), out of reach of any
  usable threshold.
- The most common pattern is the tagger hearing generic `Music` but not the instrument (guitar 0.06 / 0.08, piano
  0.06 / 0.13, saxophone 0.00 / 0.14; PANNs / BEATs). Tagger recall on dev clips with background music is 0.48,
  against 0.78 without.

So the tagger misses sounds mainly because PANNs and BEATs can't recognize them in the mix, not because the
threshold is too high. Changing the threshold now, after seeing test, would also be tuning on test (see below).

---

## Limitations and methodological notes

- **Test was scored once, with everything fixed beforehand.** The tagger threshold came from dev with a selection
  rule fixed in advance. The scoring (mapping, verdict weights, F1 on `remove`) was fixed before any test score was
  seen. The judge, the prompts and the thresholds must not be changed based on the test results. Any such change
  has to be decided on dev (`run_dev_pipeline_colab.ipynb`) or reported as a clearly labelled post-hoc ablation.
- **The repo comparison is across splits** (our test vs. its val), and its F1 thresholds are tuned on val.
- **The scoring is ours.** The judge outputs sounds with AudioSet labels, so the table is built through the class
  map and a hand-set verdict weighting. Other reasonable choices would give somewhat different mAP. The weights
  were set before scoring and not varied.
- **The mapping oracle uses the labels.** It is an upper bound on the class map's cost, not a result.
- **46 VGGSound classes have no AudioSet match** and can never be found (2.7% of test off-screen pairs).
- **The class-level metrics can't see background music**, which VGGSounder records only as a clip flag. The clip
  level metric covers it.
- **Labels are VGGSounder's.** Some off-screen vs on-screen calls are debatable, which puts a ceiling on every
  system.
- **Removal (Module 4) is not built**, so there is no audio-quality evaluation of the final output.

---

## Future work

- **Module 4 (SAM Audio)**: separate and subtract the sounds marked `remove`, then measure the effect on the audio.
- **A stronger audio tagger**, the largest bottleneck, especially for instruments inside music.
- **Let the judge pick VGGSound classes** from the candidates the class map gives. The mapping oracle bounds this
  gain at about +0.10 F1. It must be developed on dev.
- **Map caption-only sounds to classes**, so the captioner's extra recall reaches the metrics.
- **Run the whole pipeline on the dev clips** (`run_dev_pipeline_colab.ipynb`, about 3 h on a T4 + about $0.15),
  so the judge can be improved without touching test.

---

## Reproducing

1. Upload this folder to Drive as `MyDrive/DL4M_final/`, with the PANNs and BEATs checkpoints in `models/`.
   `models/` is git-ignored (659 MB), so get the checkpoints from their official releases:
   - `Cnn14_DecisionLevelMax.pth`: the PANNs release on Zenodo (record 3987831, file
     `Cnn14_DecisionLevelMax_mAP=0.385.pth`), renamed.
   - `BEATs_iter3_plus_AS2M_finetuned_on_AS2M_cpt2.pt`: the BEATs README in `microsoft/unilm` (`beats/`),
     checkpoint "BEATs_iter3+ (AS2M) fine-tuned on AS2M, cpt2".
2. In Colab: `download_test_split_colab.ipynb`, `tune_audio_tagger_colab.ipynb`, `run_inference_colab.ipynb`
   (T4, about 30 h in all, resumable), then `run_llm_judge_colab.ipynb`. The last one needs `ANTHROPIC_API_KEY` in
   Colab Secrets and costs about $1.50 for both pipelines.
3. Locally (Python with numpy, pandas, scikit-learn): run `code/evaluate.py` as in step 7.

To run the judge outside Colab:

```bash
pip install -U anthropic
export ANTHROPIC_API_KEY=...        # or: ant auth login
python code/llm_judge.py --in-dir outputs/test --out-dir outputs/test/llm_judge_tagger_video \
    --variant tagger_video --mode batch --wait
python code/llm_judge.py --in-dir outputs/test --out-dir /tmp/judge_check --dry-run --limit 3   # prompts only, no API call
```

`--in-dir` must contain `audio_tagger/`, `audio_captioner/` and `video_tagger/` (or pass `--tagger-dir`,
`--caption-dir` and `--video-dir`). Clips that already have a `<clip>.judge.json` are skipped.

---

## Archive (`archiv/`)

| Item | What it is |
|---|---|
| `pilot_6clips_outputs/` | Module 1a / 1b / 2 outputs of the 6 pilot clips (tagger `mean >= 0.3`); input of the pilot judge runs |
| `audio_caption_af3_prompt_v0/`, `_v1/` | AF3 captions from earlier captioner prompts |
| `video_tags_3b/` | video tags from Qwen2.5-VL-**3B**, before switching to 7B |
| `class_map_vggsound_audioset_v1.json` | class map before the step 3 fixes |
| `test audio.wav` | the first file the audio tagger was tried on |
| Drive only: `*_old_*.py`, `*_old_*.ipynb` | earlier versions of the code and notebooks |
| Drive only: `outputs/pilot/llm_judge/` | judge prompt v1 on the pilot (it removed caption-only sounds; fixed in v2) |
