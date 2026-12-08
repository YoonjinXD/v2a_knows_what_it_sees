# Method B: trained decoders on frozen encoders

Frozen PE-AV tokens → class-query decoders that score every one of the 309 classes: v1 (A and V decoders, off-screen
score O = σ(z_A)(1 − σ(z_V))), v2 (+ a sync decoder), v3 (an off-screen decoder over the A / V answers). Designs:
[docs/v2_sync_design.md](../docs/v2_sync_design.md), [docs/v3_design.md](../docs/v3_design.md); how each was found:
[docs/development_log.md](../docs/development_log.md).

```
v2a_offscreen/    the package (pip install -e . from the repo root)
  data/           answer key, splits, media decoding, HF downloads, embedding store, sync examples (v2)
  encoders/       frozen PE-AV wrapper (+ fusion), AST
  models/         query_decoder (shared), v1, v2 (sync), v3
  training/       train_v1 / train_v2 / train_v3, common helpers, losses, augmentation, v3 answers
  eval/           metrics (AP, F1, thresholds) and run reports, also used by evaluation/
  inference/      decision rule, Predictor (run a checkpoint on any video)
  viz/            figures for the notebooks only
scripts/          entry points (below); features/ caches frozen encoder tokens
cluster/          one script per step for the GPU cluster (cluster/README.md); reports/ holds their summaries
notebooks/        01 v0 zero-shot · 02 v1 decoders · 03 inference on any video · walkthrough · dacvae_pe_core/ (Yuehan)
tests/            unit tests (pytest, from the repo root)
```

Configs are in [configs/model/](../configs/model/); every run's results in [evaluation/results/](../evaluation/results/);
checkpoints go to `outputs/stage1/<run>/` (git-ignored, created when a run trains).

## Scripts (`method_b/scripts/`)

| Script | What it does | Where |
|---|---|---|
| `features/extract_embeddings.py` | Frozen PE-AV over clips → `data/embeddings/<model>/` (audio 250×H, video 300×H tokens + pooled embeddings + class-prompt text embeddings); sharded, resumable | cluster step 4 |
| `features/check_embeddings.py` | Counts, NaN check, lengths, speed → `method_b/cluster/reports/embeddings/<model>.md` | cluster step 4 |
| `features/extract_ast.py` | Frozen AST (AudioSet tagger) over the clips' 16 kHz audio → `data/embeddings/ast-audioset/` (102×768 tokens: pooled clip token + 101 time steps, and 527 AudioSet logits per clip); resumable; report → `method_b/cluster/reports/embeddings/ast-audioset.md` | cluster step 8 |
| `features/extract_dacvae_pe_core.py --out <dir>` | Frozen DAC-VAE audio tokens + 8 PE-Core frames per clip (Yuehan's alternative encoders); no text.npz, so v1 trains on it with `text_queries=<PE-AV text.npz>` | Colab / cluster |
| `run_v0.py` | v0 zero-shot: PE-AV's own audio-text / video-text match logits per class, one global threshold on the off-screen score O tuned on val, plain metrics → `evaluation/results/v0/<name>/` (incl. val logits for notebook 01) | cluster step 5 |
| `train_v1.py --name <run> [key=value ...] [--check]` | v1: train the A / V class-query decoders (no sync) on train, best epoch by val mAP off → `evaluation/results/<run>/` (learning curve, tracked val clips, val logits, metrics; read by notebook 02). Round-4 options: `audio_extra=ast`, `offscreen_head=true`, `loss.kind=asl`, `augment.*`. `crossfit.folds=4 crossfit.index=<i>`: train on 3 of 4 train folds and answer the held-out one (v3 inputs). `--check` only validates the config and inputs | cluster steps 6, 9 |
| `train_v2.py --name <run> [key=value ...] [--check]` | v2: train the Sync decoder on shifted / swapped sync examples, on top of a frozen v1 run's A and V (`base_run`), best epoch by val sync AUC → `evaluation/results/<run>/` (sync AUCs, val logits with `z_s`, metrics). `--check` only validates the config and paths | cluster step 7 |
| `answer_split.py --run <run> --split train [--check]` | A trained v1 run's raw logits on a whole split (never test) → `outputs/stage1/<run>/<split>_logits.npz` and `evaluation/results/v3_check/insample_<run>_<split>.json` (v3's in-sample control) | cluster step 9 |
| `train_v3.py --name <run> [key=value ...] [--check]` | v3: train the off-screen decoder on the frozen v1 answers (query: class text + its own A, V; keys / values: all 618 answers), best epoch by val mAP off → `evaluation/results/<run>/` (val logits with `z_off`, metrics). `answers.source=insample` for the control. `--check` only validates the config and step 9's answers | cluster step 10 |
