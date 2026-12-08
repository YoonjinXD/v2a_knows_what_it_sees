# Method B with DAC-VAE + PE-Core (alternative encoders)

By Yuehan Huang. The same v1 recipe as the PE-AV runs (`v1_r5_off_mixup` setting: A / V class-query decoders plus
the learned off-screen head), but on other frozen encoders: does Method B need PE-AV's audio-visual pretraining?

| Stream | Encoder | Cached tokens per clip |
|---|---|---|
| Audio | DAC-VAE (`facebook/dacvae-watermarked`) | up to 250 × 128, 25 Hz |
| Video | PE-Core-L14-336 | 8 uniformly sampled frames × 1024 |

The class queries are PE-AV's text embeddings (DAC-VAE and PE-Core have no shared text space).

## On main

```bash
python method_b/scripts/features/extract_dacvae_pe_core.py --out data/embeddings/dacvae-pe-core-8frames
python method_b/scripts/train_v1.py --name v1_dacvae_off embeddings=data/embeddings/dacvae-pe-core-8frames \
    text_queries=data/embeddings/pe-av-large/text.npz offscreen_head=true
```

## The runs in the talk (Colab)

The notebooks below ran on Colab from the `DACVAE&PE-Core` branch (commit `6a788d7`), which wraps the team trainer
of commit `f51844b` with Colab helpers (`scripts/run_team_r5_experiment.py`, `build_stage1_colab_bundle.py`,
`evaluate_stage1_test.py`). Those helpers stay on that branch; on main the two commands above do the same.
Their saved outputs are the record of the results.

| Notebook | What |
|---|---|
| [01](01_dacvae_pe_core_smoke.ipynb) | one clip through both encoders; SAM Audio with hand-written prompts |
| [02](02_extract_dacvae_pe_core_colab.ipynb) | batch extraction for train, val and test |
| [05](05_train_team_query_decoder_colab.ipynb) | v1 + learned off-screen head on these tokens, with and without mixup; val and test scores |
| [06](06_inspect_clip_and_sam_audio_colab.ipynb) | one clip's A / V / off-screen scores, playback, and SAM Audio on the detected class |

## Results (off-screen, learned head, no augmentation; 10 of 30 scheduled epochs, best epoch 5 by val Macro AP)

| Split | Clips | Pooled AP | Macro AP | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| val | 765 | – | 0.219 | – | – | 0.275 |
| test | 1,474 | 0.215 | 0.182 | 0.304 | 0.249 | 0.274 |

The talk's DAC-VAE row is the test row. The PE-AV rows of the same table are on val, so compare the val row with
them: PE-AV's v1 with the same head reaches Macro AP 0.430 / 0.429 (2 seeds, `v1_r4_off*`), about twice as high.
The gap is on the audio side: at the best epoch, mAP A is 0.183 here against PE-AV's 0.604 / 0.589, while mAP V is
about the same (0.668 here).

With mixup the head reached val Macro AP 0.239 / F1 0.271 and test 0.164 / 0.270: within the single-seed noise.
