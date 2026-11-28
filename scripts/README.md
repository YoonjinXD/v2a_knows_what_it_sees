# scripts

Run from the repo root, with the package installed (`uv pip install -e ".[dev]"` locally, `cluster/00_setup.sh` on Torch).

| Script | What it does | Where | Status |
|---|---|---|---|
| `download_labels.py` | VGGSounder v1.0 labels + HF media index, pinned and sha256-checked → `data/raw/vggsounder/labels/` | both (stdlib only) | done |
| `check_labels.py` | Label checks and statistics → `results/data/labels_summary.md`, `class_stats.csv` | both | done |
| `make_splits.py` | Train / val / test by YouTube video, stratified over classes → `data/splits/` (run **once**; locked) | laptop | done |
| `download_samples.py` | ~30 **train** clips → `data/samples/` + `samples.csv` | laptop | done |
| `download_split.py --split val` | All usable clips of one split (never test) → `data/raw/vggsounder/clips/` | laptop | done (val, 765 clips) |
| `download_model.py` | PE-AV large weights, pinned and sha256-checked → `data/models/pe-av-large/` (8.9 GB) | laptop | ready |
| `extract_parquet.py` | HF parquet shards → `data/raw/vggsounder/clips/<clip>/{video.mp4,audio.wav}` | cluster step 2 | ready |
| `verify_media.py` | Probe clips (length, fps, resolution, sample rate, silence) → `results/data/media_<name>.md` | both | done for samples |
| `extract_embeddings.py` | Frozen PE-AV over clips → `data/embeddings/<model>/` (audio 250×H, video 300×H tokens + pooled embeddings + class-prompt text embeddings); sharded, resumable | cluster step 4 | ready |
| `check_embeddings.py` | Counts, NaN check, lengths, speed → `results/embeddings/<model>.md` | cluster step 4 | ready |
| `run_v0.py` | v0 zero-shot: PE-AV's own audio-text / video-text match probabilities per class → `results/stage1/v0/<name>/` | cluster step 5 | ready |
| `fit_calibration.py` | v0 calibrations (rank, global Platt, per-class Platt, clip z-score + Platt): fit on train, thresholds tuned on val → `results/stage1/v0_calib/<name>/` (incl. val logits for notebook 02) | cluster step 5 | ready |
| `train.py --name <run> [key=value ...]` | v1: train the A / V class-query decoders (no sync) on train minus a 10% hold-out, then fit the four calibrations on the hold-out → `results/stage1/<run>/` (learning curve, tracked val clips, `calib/`; read by notebook 03) | cluster step 6 | ready |
| `build_test_mix.py` | Test-Mix clips (on-screen clip + added off-screen sound) | cluster | TODO (phase 5) |
| `run_stage2.py` | Remove off-screen sounds found by Stage 1 | cluster | TODO (phase 5) |
