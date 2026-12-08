#!/bin/bash
# Every step, in order, for the runs of the talk's Method B table (two seeds per row; evaluation/README.md).
# Needs ~80 GB of disk and one GPU; the PE-AV extraction (~8 h on one A100) takes most of the time, each training
# run 5-40 min. Every step skips work that is already done, so the script can be run again after a stop.
#   bash method_b/pipeline/reproduce.sh
set -euo pipefail
cd "$(dirname "$0")"
bash 01_download_data.sh
bash 02_prepare_data.sh
bash 03_download_models.sh
bash 04_extract_pe_av.sh full
bash 05_v0.sh
# v1: the plain A / V decoders, and the best setting (learned off-screen head + mixup)
bash 06_train_v1.sh v1_base_r2
bash 06_train_v1.sh v1_base_r2_s1 train.seed=1
bash 06_train_v1.sh v1_r5_off_mixup    offscreen_head=true augment.mixup=0.4
bash 06_train_v1.sh v1_r5_off_mixup_s1 offscreen_head=true augment.mixup=0.4 train.seed=1
# v2: the sync decoder on PE-AV's fusion (one seed)
bash 07_train_v2.sh v2_fusion base_run=v1_base_r2_s1
# v3: answers (cross-fit folds; in-sample for the ablation rows), then the off-screen decoder
bash 09_v3_answers.sh folds
bash 09_v3_answers.sh insample v1_r5_off_mixup
bash 09_v3_answers.sh insample v1_base_r2
bash 10_train_v3.sh v3_plain       answers.source=insample answers.insample_run=v1_base_r2
bash 10_train_v3.sh v3_plain_s1    answers.source=insample answers.insample_run=v1_base_r2 train.seed=1
bash 10_train_v3.sh v3_insample    answers.source=insample
bash 10_train_v3.sh v3_insample_s1 answers.source=insample train.seed=1
bash 10_train_v3.sh v3
bash 10_train_v3.sh v3_s1 train.seed=1
bash 10_train_v3.sh v3_mix    augment.mixup=0.4
bash 10_train_v3.sh v3_mix_s1 augment.mixup=0.4 train.seed=1
bash 11_evaluate.sh
