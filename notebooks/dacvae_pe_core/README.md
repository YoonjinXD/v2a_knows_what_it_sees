# DAC-VAE and PE-Core for off-screen sound detection

This branch evaluates an alternative pair of frozen encoders for Stage 1 of [V2A Knows What It Sees](../../README.md). Each clip gets an **audible** probability `p_A` and a **visible** probability `p_V` for each of the 309 VGGSounder classes. The Stage 1 baseline ranks potential off-screen sounds by `p_A × (1 - p_V)`.

## Features and labels

| Stream | Encoder | Cached tokens per clip |
| --- | --- | --- |
| Audio | DAC-VAE | Up to 250 time steps × 128 dimensions, at 25 Hz |
| Video | PE-Core-L14-336 | 8 sampled frames × 1,024 dimensions |

The extractor samples video frames uniformly by decoded frame index and saves audio and video tokens as float16. The 8-frame cache contains 12,656 eligible training clips and 765 validation clips after media exclusions. Each shard includes clip IDs and valid lengths. The trainer joins labels by full clip ID and uses the valid lengths to mask padded tokens. [Extraction notebook](02_extract_dacvae_pe_core_colab.ipynb) · [Extraction code](../../scripts/extract_dacvae_pe_core.py)

## Model design

- **QueryDecoder.** The audio and video branches use separate two-layer Transformer decoders with a hidden width of 512, 8 attention heads, and dropout of 0.1. Each branch projects the frozen PE-AV class text embeddings from `text.npz` and uses them as queries. The audio queries attend to DAC-VAE tokens and the video queries attend to PE-Core tokens. A class-specific readout produces one logit per class for each branch.
- **Linear baseline.** Each branch averages its valid tokens over time, then applies layer normalization, dropout, and a linear classifier. This measures how much class information a linear head can recover from the clip-level mean.
- **Audio convolution variant.** The audio QueryDecoder adds a residual depthwise 1D convolution over three adjacent time steps after the token projection and before cross-attention. The convolution starts at zero and learns during training. The text queries and video branch use the original design. Local tests verified training and checkpoint loading.
- **Residual MLP (04).** Two frozen, original A/V QueryDecoders supply logits to a shared `2 → 16 → 1` MLP. The MLP adds its correction in logit space to the product score.
- **Learned off-screen QueryDecoder (05).** Three independent QueryDecoders train together. The third uses class text queries and attends to both audio and video tokens. It adds a learned residual in logit space to the product score. The A/V logits in that score are detached from the off-screen loss.

Notebook 03 can train the optional audio convolution variant. Notebooks 04 and 05 both use the original QueryDecoder architecture for their A/V branches, with separately trained weights.

The original two-head training recipe uses 30 epochs, batch size 64, AdamW with learning rate `5e-4` and weight decay `0.05`, and seed 0. The loss sums binary cross-entropy for the audible and visible labels. The trainer selects checkpoints by pooled validation off-screen AP and reserves approximately 10% of training videos for calibration. [Model code](../../src/v2a_offscreen/models/stage1.py) · [Training configuration](../../configs/model/v1_av.yaml)

## Validation results

| Model on DAC-VAE + PE-Core | Selected epoch | mAP A | mAP V | Off-screen AP |
| --- | ---: | ---: | ---: | ---: |
| QueryDecoder | 4 | 0.160 | 0.642 | 0.155 |
| Linear baseline | 30 | 0.046 | 0.685 | 0.075 |
| QueryDecoder with audio convolution | 4 | 0.153 | 0.652 | 0.136 |

The QueryDecoder led the linear baseline by 11.4 percentage points on audible mAP at the selected checkpoints. The linear baseline scored 4.3 points higher on visible mAP and 8.0 points lower on off-screen AP. The QueryDecoder reached its highest audible mAP of 0.176 at epoch 8, when its off-screen AP was 0.145. The two heads differ in both how they aggregate time steps and their classifier capacity. The audio convolution trial isolates the effect of adding local temporal context to the QueryDecoder.

A/V mAP averages per-class AP. The off-screen AP in this table pools clip–class pairs and uses the product score above. The team's newer `mAP off` averages per-class off-screen AP. The PE-AV linear reference achieved 0.519 mAP A and 0.657 mAP V with a different feature cache, including 300 video tokens per clip. [PE-AV linear results](https://github.com/YoonjinXD/v2a_knows_what_it_sees/blob/c7b8095/results/stage1/v1_linear/eval.json)

The audio convolution run finished with lower off-screen AP than the original QueryDecoder. Its training loss fell from 0.0416 at epoch 4 to 0.0023 at epoch 30, while validation loss rose from 0.0439 to 0.0961. Its Drive run directory is `dacvae-pe-core-8frames-decoder-full-audio-conv3-seed0-ep30-bs64-20261204-201704-173728`.

### Learned off-screen scores

Each learned scorer is compared with the product rule using its own run's A/V predictions. Each score uses a global threshold selected by F1 on the reported validation clips.

| Experiment | Validation clips | Score | Pooled off-screen AP | Macro off-screen AP | Precision | Recall | F1 | Threshold |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 04 · Residual MLP | 384 | Product rule | 0.1560 | 0.1105 | 0.3003 | 0.2280 | 0.2592 | 0.2254 |
| 04 · Residual MLP | 384 | Learned score | 0.1763 | 0.2619 | 0.3008 | 0.1995 | 0.2399 | 0.1430 |
| 05 · Third QueryDecoder with Mixup | 765 | Product rule | — | 0.0818 | — | — | 0.2087 | 0.2617 |
| 05 · Third QueryDecoder with Mixup | 765 | Learned score | — | 0.2393 | — | — | 0.2706 | 0.1743 |
| 05 · Third QueryDecoder without augmentation | 765 | Product rule | — | 0.0885 | — | — | 0.1979 | 0.2251 |
| 05 · Third QueryDecoder without augmentation | 765 | Learned score | — | 0.2187 | — | — | 0.2746 | 0.2576 |

Notebook 04 fits the MLP on 381 validation clips and compares both score rules on the other 384 clips from disjoint YouTube videos. The MLP improves pooled and macro AP. Precision stays near 0.30, while lower recall reduces F1. [Notebook 04](04_fit_offscreen_mlp_colab.ipynb)

Notebook 05 uses all 12,656 eligible training clips and evaluates the selected epoch 6 checkpoint on all 765 validation clips. This run used T4 with FP32 and Mixup (`alpha=0.4`). The third head improves macro AP by 0.1575 and F1 by 0.0619 over the product rule from the same checkpoint. The table shows the metrics available from the saved notebook output. [Notebook 05](05_train_team_query_decoder_colab.ipynb)

The two experiments use different A/V checkpoints and validation sets. The [test results below](#final-held-out-test-evaluation) evaluate both runs on the same held-out clips using their saved validation thresholds.

## Run in Colab

1. Use [notebook 02](02_extract_dacvae_pe_core_colab.ipynb) to create the cache, or reuse the existing `MyDrive/v2a_embeddings/dacvae-pe-core-8frames` directory.
2. Upload the current `outputs/colab/v2a_stage1_colab.zip` to `/content/` and open the notebook for your experiment. For a QueryDecoder run, put the team's `text.npz` in `MyDrive/v2a_embeddings/`.
3. For GPU runs, start with `MODE = "smoke"`, then use `MODE = "full"` for validation results. For the MLP, set `RUN_NAME` to the full run whose saved validation logits you want to use.

To rebuild the source ZIP from the repository root, run `python3 scripts/build_stage1_colab_bundle.py`. The archive contains source, config files, and split lists. Model weights, embeddings, and generated results stay in their runtime or Drive locations.

| Notebook | Experiment | Runtime |
| --- | --- | --- |
| [01](01_dacvae_pe_core_smoke.ipynb) | Single-clip encoder smoke test and manual SAM Audio prompts | GPU |
| [02](02_extract_dacvae_pe_core_colab.ipynb) | Batch embedding extraction for train, validation, and test | GPU |
| [03](03_train_dacvae_pe_core_colab.ipynb) | Original QueryDecoder, linear baseline, or audio temporal convolution | GPU |
| [04](04_fit_offscreen_mlp_colab.ipynb) | Residual MLP on saved logits | CPU |
| [05](05_train_team_query_decoder_colab.ipynb) | Team's three-head QueryDecoder with Mixup | GPU (FP32 on T4, BF16 autocast on supported GPUs) |
| [06](06_inspect_clip_and_sam_audio_colab.ipynb) | Clip-level score plots, playback, and optional SAM Audio | CPU for plots and playback, GPU for separation |

In notebook 03, set `MODEL_KIND = "decoder"` and `AUDIO_TEMPORAL_CONV = False` for the original QueryDecoder. Set `MODEL_KIND = "linear"` and keep `AUDIO_TEMPORAL_CONV = False` for the linear baseline. Use `MODEL_KIND = "decoder"` with `AUDIO_TEMPORAL_CONV = True` for the audio convolution variant.

GPU runs are saved under `MyDrive/v2a_decoder_runs/`. Each run stores `requested_config.yaml`, `checkpoints/best.pt`, `metrics/summary.md`, `metrics/metrics.jsonl`, and `metrics/per_class.csv`.

Notebook 05 uses the pinned `v1_r5_off_mixup` team trainer with the DAC-VAE and eight-frame PE-Core cache. It uses the team's training split, BCE, Mixup (`alpha=0.4`), and validation macro off-screen AP for checkpoint selection. Its validation comparison reads `metrics/eval.json` and compares the learned head and the product rule on the same checkpoint. The trainer saves the three validation logit arrays in `metrics/val_logits.npz`. [Team run configuration](https://github.com/YoonjinXD/v2a_knows_what_it_sees/blob/f51844b/results/stage1/v1_r5_off_mixup/run.json)

To compare against a run without augmentation, set `USE_MIXUP = False` in notebook 05. This keeps the three heads, split, seed, optimization settings, and checkpoint selection metric fixed. `MAX_EPOCHS = 10` stops after ten epochs while retaining the 30-epoch learning-rate schedule. The existing Mixup run selected epoch 6, within that window. The run folder includes `off-no-aug`. Evaluate that run on test and enter its folder name under **Compare Mixup with no augmentation** to read both reports side by side.

## Residual MLP experiment

The shared `2 → 16 → 1` MLP reads the saved A/V logits for each clip–class pair and adds a correction in logit space to `p_A × (1 - p_V)`. It can train on CPU using the original QueryDecoder run's validation logits. The encoders, A/V decoder weights, and A/V outputs are frozen. The evaluator splits validation by YouTube video, fits the MLP on one half, and compares both score rules and picks their thresholds on the other half.

```bash
PYTHONPATH=src python scripts/fit_offscreen_mlp.py --run-dir "$RUN_DIR"
```

The command saves `metrics/offscreen_mlp/head.pt` and `metrics/offscreen_mlp/validation_eval.json` under the run. To evaluate a fixed MLP on test, pass `--offscreen-mlp "$RUN_DIR/metrics/offscreen_mlp/head.pt"` to the test command below. The resulting `metrics/test_eval_mlp.json` compares the MLP and product rule on the same held-out validation videos and the same test clips.

## Final held-out test evaluation

The test sections in notebooks 03–05 run inference from saved checkpoints on the same 1,474 eligible clips in `MyDrive/v2a_embeddings/dacvae-pe-core-8frames-test`, using thresholds selected on validation. Notebook 03 saves each original baseline's `metrics/test_eval.json`, notebook 04 saves `metrics/test_eval_mlp.json`, and notebook 05 saves `metrics/test_eval_query.json`. The learned-score reports also include their corresponding product-rule baseline.

### Original A/V baselines

Each model uses the product rule and a threshold selected on the full validation split. Pooled AP, macro AP, precision, recall, and F1 refer to off-screen detection.

| Model | Checkpoint epoch | mAP A | mAP V | Pooled AP | Macro AP | Precision | Recall | F1 | Validation threshold |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original QueryDecoder | 4 | 0.1249 | 0.6001 | 0.1538 | 0.0574 | 0.2251 | 0.2090 | 0.2167 | 0.2045 |
| Mean-pooled Linear | 30 | 0.0401 | 0.6297 | 0.0706 | 0.0230 | 0.1365 | 0.1748 | 0.1533 | 0.1662 |
| Audio Conv QueryDecoder | 4 | 0.1284 | 0.5981 | 0.1450 | 0.0695 | 0.2376 | 0.1634 | 0.1937 | 0.2732 |

The original QueryDecoder leads on pooled off-screen AP and F1. Audio convolution has the highest macro off-screen AP of these three baselines, with higher precision and lower recall than the original QueryDecoder. The linear model has the highest visible mAP. [Notebook 03](03_train_dacvae_pe_core_colab.ipynb)

### Learned off-screen scores

Each product-rule row uses the A/V predictions from that experiment's checkpoint. The MLP experiment uses thresholds selected on its 384 comparison validation clips, so its product-rule F1 differs from the original QueryDecoder row above. All metrics in this table are for off-screen detection.

| Experiment | Checkpoint epoch | Score | Pooled AP | Macro AP | Precision | Recall | F1 | Validation threshold |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 04 · Residual MLP | 4 | Product rule | 0.1538 | 0.0574 | 0.2513 | 0.1949 | 0.2195 | 0.2254 |
| 04 · Residual MLP | 4 | Learned score | 0.1705 | 0.1419 | 0.2586 | 0.1715 | 0.2062 | 0.1430 |
| 05 · Third QueryDecoder with Mixup | 6 | Product rule | 0.1423 | 0.0743 | 0.2313 | 0.1782 | 0.2013 | 0.2617 |
| 05 · Third QueryDecoder with Mixup | 6 | Learned score | 0.2056 | 0.1636 | 0.2741 | 0.2666 | 0.2703 | 0.1743 |
| 05 · Third QueryDecoder without augmentation | 5 | Product rule | 0.1528 | 0.0791 | 0.1766 | 0.2351 | 0.2017 | 0.2251 |
| 05 · Third QueryDecoder without augmentation | 5 | Learned score | 0.2153 | 0.1820 | 0.3037 | 0.2492 | 0.2737 | 0.2576 |

The residual MLP improves both AP measures over its product rule. At its validation threshold, recall drops by 2.34 percentage points and F1 drops by 1.33 points. The third QueryDecoder with Mixup improves both AP measures, precision, and recall over its product rule. Its F1 rises by 6.90 points to 0.2703. The A/V checkpoints and the use of Mixup differ between the two experiments. [Notebook 04](04_fit_offscreen_mlp_colab.ipynb) · [Notebook 05](05_train_team_query_decoder_colab.ipynb)

In the single-seed Mixup comparison, the no-augmentation run selected epoch 5 and the Mixup run selected epoch 6. Mixup led on validation macro AP (0.2393 versus 0.2187). On test, the no-augmentation head reached higher macro AP (0.1820 versus 0.1636) and precision (0.3037 versus 0.2741), with lower recall (0.2492 versus 0.2666). Test F1 differed by 0.0034 in favor of the no-augmentation run. [Notebook 05](05_train_team_query_decoder_colab.ipynb)

To reproduce the standalone evaluation from the repository root on the cluster, select the checkpoint on validation before running the following commands. The extraction environment needs the same DAC-VAE and PE-Core dependencies used in notebook 02.

```bash
REFERENCE_CACHE="$HOME/v2a_embeddings/dacvae-pe-core-8frames"
TEST_CACHE="$HOME/v2a_embeddings/dacvae-pe-core-8frames-test"
RUN_DIR="/path/to/the/selected/full/run"

PYTHONPATH=src python scripts/extract_dacvae_pe_core.py --split test \
  --reference-cache "$REFERENCE_CACHE" --out "$TEST_CACHE"

PYTHONPATH=src python scripts/evaluate_stage1_test.py --run-dir "$RUN_DIR" \
  --reference-cache "$REFERENCE_CACHE" --test-cache "$TEST_CACHE"
```

The evaluator uses the saved validation logits to select one off-screen threshold by F1 and applies that threshold to test. It saves mAP A, mAP V, pooled off-screen AP, macro mAP off, precision, recall, and F1 for both splits to `metrics/test_eval.json`. Test media and embeddings stay on the cluster.

## SAM Audio

[Notebook 06](06_inspect_clip_and_sam_audio_colab.ipynb) plots a selected validation clip's audible, visible and learned off-screen scores with their saved thresholds. It plays the original video and audio, then can pass an above-threshold class as a text prompt to SAM Audio. The optional GPU section saves the mixture, target and residual WAVs under the selected notebook 05 run, together with the prompt and threshold.

The last section of notebook 06 plots multiple held-out test clips on CPU from `metrics/test_logits_query.npz`, exported by the test cell in notebook 05. Both plot sections use bar length for the predicted score, teal for ground-truth positives, and dashed lines for validation thresholds. The tables include annotated classes below the top predictions so missed sounds remain visible. Set `TEST_CLIP_IDS` to choose test clips by ID.

The cells below those plots play the same test clips and can send the highest-scoring class above the threshold from each clip to SAM Audio. Set `ENABLE_SAM_AUDIO = True` in the shared GPU setup and `RUN_TEST_SAM_AUDIO = True` in the final cell. `TEST_SAM_CLASSES` optionally maps a displayed clip ID to a specific above-threshold class. The test demo saves mixture, target, residual and prompt metadata under `sam_audio_test/` in the selected run.

The saved validation demo selected `bird chirping, tweeting` for `WEHe6W_D4lo_000041` and generated mixture, target and residual WAVs in the run's `sam_audio/` folder. This example illustrates the handoff from detection to separation.

[Notebook 01](01_dacvae_pe_core_smoke.ipynb) tests manually supplied SAM Audio prompts. Stage 1 validation scores measure detection. Separation quality can be assessed through listening and mixtures with a known clean reference.
