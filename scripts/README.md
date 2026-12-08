# scripts

Entry points, run from the repo root with the package installed (`uv pip install -e ".[dev]"` locally, `cluster/00_setup.sh` on Torch). Method A's scripts live in `method_a/code/`.

## data/: labels, media, splits

| Script | What it does | Where |
|---|---|---|
| `download_labels.py` | VGGSounder v1.0 labels + HF media index, pinned and sha256-checked → `data/raw/vggsounder/labels/` | both (stdlib only) |
| `check_labels.py` | Label checks and statistics → `results/data/labels_summary.md`, `class_stats.csv` | both |
| `make_exclusions.py` | Clips with silent or < 8 s media (from the cluster media check) → `data/splits/exclude.csv`, `results/data/exclusions.md` | laptop |
| `make_splits.py` | Train / val / test by YouTube video, stratified over classes → `data/splits/` (run **once**; locked) | laptop |
| `download_samples.py` | ~30 **train** clips → `data/samples/` + `samples.csv` | laptop |
| `download_split.py --split val` | All usable clips of one split (never test) → `data/raw/vggsounder/clips/` | laptop |
| `download_model.py [--model ast-audioset]` | PE-AV large weights (8.9 GB), or the AST AudioSet tagger (346 MB), pinned and checksummed → `data/models/<model>/` | laptop |
| `extract_parquet.py` | HF parquet shards → `data/raw/vggsounder/clips/<clip>/{video.mp4,audio.wav}` | cluster step 2 |
| `verify_media.py` | Probe clips (length, fps, resolution, sample rate, silence) → `results/data/media_<name>.md` | both |

## features/: frozen encoders → cached tokens

| Script | What it does | Where |
|---|---|---|
| `extract_embeddings.py` | Frozen PE-AV over clips → `data/embeddings/<model>/` (audio 250×H, video 300×H tokens + pooled embeddings + class-prompt text embeddings); sharded, resumable | cluster step 4 |
| `check_embeddings.py` | Counts, NaN check, lengths, speed → `results/embeddings/<model>.md` | cluster step 4 |
| `extract_ast.py` | Frozen AST (AudioSet tagger) over the clips' 16 kHz audio → `data/embeddings/ast-audioset/` (102×768 tokens: pooled clip token + 101 time steps, and 527 AudioSet logits per clip); resumable; report → `results/embeddings/ast-audioset.md` | cluster step 8 |
| `extract_dacvae_pe_core.py --out <dir>` | Frozen DAC-VAE audio tokens + 8 PE-Core frames per clip (Yuehan's alternative encoders); no text.npz, so v1 trains on it with `text_queries=<PE-AV text.npz>` | Colab / cluster |

## method_b/: train and score Method B

| Script | What it does | Where |
|---|---|---|
| `run_v0.py` | v0 zero-shot: PE-AV's own audio-text / video-text match logits per class, one global threshold on the off-screen score O tuned on val, plain metrics → `results/stage1/v0/<name>/` (incl. val logits for notebook 01) | cluster step 5 |
| `train_v1.py --name <run> [key=value ...] [--check]` | v1: train the A / V class-query decoders (no sync) on train, best epoch by val mAP off → `results/stage1/<run>/` (learning curve, tracked val clips, val logits, metrics; read by notebook 02). Round-4 options: `audio_extra=ast`, `offscreen_head=true`, `loss.kind=asl`, `augment.*`. `crossfit.folds=4 crossfit.index=<i>`: train on 3 of 4 train folds and answer the held-out one (v3 inputs). `--check` only validates the config and inputs | cluster steps 6, 9 |
| `train_v2.py --name <run> [key=value ...] [--check]` | v2: train the Sync decoder on shifted / swapped sync examples, on top of a frozen v1 run's A and V (`base_run`), best epoch by val sync AUC → `results/stage1/<run>/` (sync AUCs, val logits with `z_s`, metrics). `--check` only validates the config and paths | cluster step 7 |
| `answer_split.py --run <run> --split train [--check]` | A trained v1 run's raw logits on a whole split (never test) → `outputs/stage1/<run>/<split>_logits.npz` and `results/stage1/v3_check/insample_<run>_<split>.json` (v3's in-sample control) | cluster step 9 |
| `train_v3.py --name <run> [key=value ...] [--check]` | v3: train the off-screen decoder on the frozen v1 answers (query: class text + its own A, V; keys / values: all 618 answers), best epoch by val mAP off → `results/stage1/<run>/` (val logits with `z_off`, metrics). `answers.source=insample` for the control. `--check` only validates the config and step 9's answers | cluster step 10 |
| `evaluate.py [run ...]` | Re-score runs from their saved val logits (one global threshold on O) and rewrite their eval files; then write `results/stage1/summary.md` (mAP, F1, accuracy) and `summary_ap.md` / `.csv` (Pooled AP, Macro AP, Precision, Recall, F1: the talk's table) | laptop |

## figures/

| Script | What it does | Where |
|---|---|---|
| `results_table.py` | The talk's Method B table from each run's val logits → `docs/figures/results_table.{pdf,png,svg}` | laptop |
| `v3_pipeline.py` | The talk's v3 figure → `docs/figures/v3_pipeline.{pdf,png,svg}` | laptop |
| `v3_calibration_check.py` | v1 fits its own training clips more tightly than val (why v3 uses cross-fit answers) → `docs/figures/v3_calibration_check.{pdf,png}` | laptop |
