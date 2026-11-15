# scripts

Entry points, run in this order:

| Script | What it does | Version |
|---|---|---|
| `make_splits.py` | Split VGGSounder by video into train / val / test; lock test away | all |
| `extract_embeddings.py` | Run frozen PE-AV once, cache video/audio/fused/text rows to `data/embeddings/` | all |
| `run_v0.py` | Zero-shot: cosine similarity between PE-AV embeddings and class names | v0 |
| `train.py --config configs/model/v1_av.yaml` | Train decoders | v1 / v2 |
| `build_test_mix.py` | Build Test-Mix clips (on-screen clip + added off-screen sound) | evaluation |
| `run_stage2.py` | Remove off-screen sounds found by Stage 1 | Stage 2 |
