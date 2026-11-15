# scripts

Run from the repo root, with the package installed (`uv pip install -e ".[dev]"` locally, `cluster/00_setup.sh` on Torch).

| Script | What it does | Where | Status |
|---|---|---|---|
| `download_labels.py` | VGGSounder v1.0 labels + HF media index, pinned and sha256-checked → `data/raw/vggsounder/labels/` | both (stdlib only) | done |
| `check_labels.py` | Label checks and statistics → `results/data/labels_summary.md`, `class_stats.csv` | both | done |
| `make_splits.py` | Train / val / test by YouTube video, stratified over classes → `data/splits/` (run **once**; locked) | laptop | done |
| `download_samples.py` | ~30 **train** clips → `data/samples/` + `samples.csv` | laptop | done |
| `extract_parquet.py` | HF parquet shards → `data/raw/vggsounder/clips/<clip>/{video.mp4,audio.wav}` | cluster (step 2) | ready |
| `verify_media.py` | Probe clips (length, fps, resolution, sample rate, silence) → `results/data/media_<name>.md` | both | done for samples |
| `extract_embeddings.py` | Run frozen PE-AV once, cache video / audio / text rows to `data/embeddings/` | cluster | TODO (phase 3) |
| `run_v0.py` | Zero-shot: cosine similarity between PE-AV embeddings and class names | cluster | TODO (phase 3) |
| `train.py --config configs/model/v1_av.yaml` | Train the A / V decoders (baseline, no sync) | cluster | TODO (phase 3) |
| `build_test_mix.py` | Test-Mix clips (on-screen clip + added off-screen sound) | cluster | TODO (phase 5) |
| `run_stage2.py` | Remove off-screen sounds found by Stage 1 | cluster | TODO (phase 5) |
