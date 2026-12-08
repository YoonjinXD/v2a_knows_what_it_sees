# scripts

Run from the repo root, with the package installed (`uv pip install -e ".[dev]"` locally, `cluster/00_setup.sh` on Torch).

| Script | What it does | Where | Status |
|---|---|---|---|
| `download_labels.py` | VGGSounder v1.0 labels + HF media index, pinned and sha256-checked → `data/raw/vggsounder/labels/` | both (stdlib only) | done |
| `check_labels.py` | Label checks and statistics → `results/data/labels_summary.md`, `class_stats.csv` | both | done |
| `make_splits.py` | Train / val / test by YouTube video, stratified over classes → `data/splits/` (run **once**; locked) | laptop | done |
| `download_samples.py` | ~30 **train** clips → `data/samples/` + `samples.csv` | laptop | done |
| `download_split.py --split val` | All usable clips of one split (never test) → `data/raw/vggsounder/clips/` | laptop | done (val, 765 clips) |
| `download_model.py [--model ast-audioset]` | PE-AV large weights (8.9 GB), or the AST AudioSet tagger (346 MB), pinned and checksummed → `data/models/<model>/` | laptop | ready |
| `extract_parquet.py` | HF parquet shards → `data/raw/vggsounder/clips/<clip>/{video.mp4,audio.wav}` | cluster step 2 | ready |
| `verify_media.py` | Probe clips (length, fps, resolution, sample rate, silence) → `results/data/media_<name>.md` | both | done for samples |
| `extract_embeddings.py` | Frozen PE-AV over clips → `data/embeddings/<model>/` (audio 250×H, video 300×H tokens + pooled embeddings + class-prompt text embeddings); sharded, resumable | cluster step 4 | ready |
| `check_embeddings.py` | Counts, NaN check, lengths, speed → `results/embeddings/<model>.md` | cluster step 4 | ready |
| `extract_ast.py` | Frozen AST (AudioSet tagger) over the clips' 16 kHz audio → `data/embeddings/ast-audioset/` (102×768 tokens: pooled clip token + 101 time steps, and 527 AudioSet logits per clip); resumable; report → `results/embeddings/ast-audioset.md` | cluster step 8 | ready |
| `run_v0.py` | v0 zero-shot: PE-AV's own audio-text / video-text match logits per class, one global threshold on the off-screen score O tuned on val, plain metrics → `results/stage1/v0/<name>/` (incl. val logits for notebook 02) | cluster step 5 | ready |
| `train.py --name <run> [key=value ...] [--check]` | v1: train the A / V class-query decoders (no sync) on train, best epoch by val mAP off → `results/stage1/<run>/` (learning curve, tracked val clips, val logits, metrics; read by notebook 03). Round-4 options: `audio_extra=ast`, `offscreen_head=true`, `loss.kind=asl`, `augment.*`. `crossfit.folds=4 crossfit.index=<i>`: train on 3 of 4 train folds and answer the held-out one (v3 inputs). `--check` only validates the config and inputs | cluster steps 6, 9 | ready |
| `train_sync.py --name <run> [key=value ...] [--check]` | v2: train the Sync decoder on shifted / swapped sync examples, on top of a frozen v1 run's A and V (`base_run`), best epoch by val sync AUC → `results/stage1/<run>/` (sync AUCs, val logits with `z_s`, metrics). `--check` only validates the config and paths | cluster step 7 | ready |
| `answer_split.py --run <run> --split train [--check]` | A trained v1 run's raw logits on a whole split (never test) → `outputs/stage1/<run>/<split>_logits.npz` and `results/stage1/v3_check/insample_<run>_<split>.json` (v3's in-sample control) | cluster step 9 | ready |
| `train_v3.py --name <run> [key=value ...] [--check]` | v3: train the off-screen decoder on the frozen v1 answers (query: class text + its own A, V; keys / values: all 618 answers), best epoch by val mAP off → `results/stage1/<run>/` (val logits with `z_off`, metrics). `answers.source=insample` for the control. `--check` only validates the config and step 9's answers | cluster step 10 | ready |
| `evaluate.py [run ...]` | Re-score runs from their saved val logits (one global threshold on O, plain metrics) and write `results/stage1/summary.md`, one table of every run | laptop | ready |
| `method_b/evaluate.py` | Every run's val logits → Pooled AP, Macro AP, Precision, Recall, F1 (off-screen; Pooled / Macro AP also for A and V) → `results/stage1/summary_ap.md`, `.csv`. Writes no run files | laptop | ready |
| `build_test_mix.py` | Test-Mix clips (on-screen clip + added off-screen sound) | cluster | TODO (phase 5) |
| `run_stage2.py` | Remove off-screen sounds found by Stage 1 | cluster | TODO (phase 5) |
