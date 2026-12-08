# v3 pre-check: train vs val BCE of the frozen v1 decoders

From `run.json` (`train_eval`: best epoch on all training clips, no augmentation) and `metrics.jsonl` (val BCE, same epoch).

| run | best epoch | head | train BCE | val BCE | val / train |
|---|---|---|---|---|---|
| v1_r5_off_mixup | 8 | A | 0.0118 | 0.0177 | 1.50 |
| v1_r5_off_mixup | 8 | V | 0.0081 | 0.0110 | 1.36 |
| v1_r5_off_mixup | 8 | off | 0.0069 | 0.0102 | 1.47 |
| v1_r5_off_mixup_s1 | 11 | A | 0.0096 | 0.0175 | 1.82 |
| v1_r5_off_mixup_s1 | 11 | V | 0.0068 | 0.0113 | 1.65 |
| v1_r5_off_mixup_s1 | 11 | off | 0.0058 | 0.0104 | 1.79 |
