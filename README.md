# V2A Knows What It Sees

DL4M final project: **finding and removing off-screen sounds in video** to give video-to-audio (V2A) models cleaner training data.

In VGGSound, about half of the clips contain a sound whose source is not in the picture. Example: a goat bleats on screen while the person behind the camera laughs. A V2A model trained on such clips learns to "hallucinate" laughter for goat videos. This project builds a tool that flags these off-screen sounds and removes them.

Full design: [docs/project_overview.md](docs/project_overview.md)

## Pipeline

| Stage | Question | Trained? |
|---|---|---|
| **Stage 1: Find** | Which sounds in this clip are off-screen? | Yes (main work) |
| **Stage 2: Remove** | Take that sound out of the audio | No (existing tools) |

**Stage 1.** Frozen PE-AV encoders produce video, audio, fused-AV, and class-name embeddings. Three trained class-query decoders then score every one of the 309 VGGSound classes:

- **A** (audible): can I hear it? Uses audio only.
- **V** (visible): can I see its source? Uses video only.
- **S** (in sync): is the visible thing the one making the sound? Uses fused AV.

Decision rule: a class is **off-screen** if A is high and either V or S is low. Clips with any uncertain class are skipped.

![Stage 1](docs/figures/stage1_overview.png)

**Stage 2.** Stem separator, then PE-A-Frame (span), then SAM Audio (separate), then verifier.

## Roadmap

- [ ] **v0**: zero-shot cosine similarity between PE-AV embeddings and class names (no training)
- [ ] **v1**: train Audio + Video decoders on VGGSounder A/V labels
- [ ] **v2**: add Sync decoder trained on self-made shifted / swapped examples
- [ ] Stage 2 removal pipeline
- [ ] Evaluation: Test-A/V, Test-Sync (hand-labeled), Test-Mix, Test-Listen

## Repository layout

```
configs/            YAML configs (data, model v0/v1/v2, decision thresholds, stage 2)
data/               raw clips, cached embeddings, splits (not tracked; see data/README.md)
annotations/        hand labels (Test-Sync)
docs/               project overview + figures
notebooks/          exploration
scripts/            entry points (splits, embedding extraction, train, stage 2)
src/v2a_offscreen/
  data/             class list, VGGSounder answer key, video-level splits, sync examples
  encoders/         frozen PE-AV wrapper
  models/           class-query decoder, Stage 1 model (A / V / S)
  training/         BCE loss, training loop
  inference/        decision rule
  stage2/           removal pipeline (frozen tools)
  eval/             metrics, Test-Mix builder
tests/              unit tests
outputs/            checkpoints, predictions, cleaned clips (not tracked)
```

## Setup

```bash
uv venv && source .venv/bin/activate
uv pip install -e ".[dev]"
pytest
```

## Key references

VGGSound · VGGSounder · PE-AV · SAM Audio · Query2Label / ML-Decoder · Synchformer · Diff-Foley. Full list in [docs/project_overview.md](docs/project_overview.md#references).
