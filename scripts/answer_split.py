"""Save a trained v1 run's answers (raw logits z_a, z_v, z_off) on a whole split: v3's in-sample control.

    python scripts/answer_split.py --run v1_r5_off_mixup --split train          # -> outputs/stage1/<run>/train_logits.npz
    python scripts/answer_split.py --run v1_r5_off_mixup --split train --check  # only check the checkpoint

Also writes results/stage1/v3_check/insample_<run>_<split>.json (clip count, BCE per head; for train it should match
the run's run.json train_eval). Needs the run's checkpoint and the embeddings (cluster step 9). Never the test split.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from v2a_offscreen.training.answers import OUTPUTS, answer_split


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, help="a v1 run with outputs/stage1/<run>/best.pt")
    parser.add_argument("--split", choices=["train", "val"], required=True)
    parser.add_argument("--data_config", default="configs/data/vggsound.yaml")
    parser.add_argument("--check", action="store_true", help="check that the checkpoint exists, then stop")
    args = parser.parse_args()
    ckpt = OUTPUTS / args.run / "best.pt"
    if not ckpt.exists():
        raise SystemExit(f"cannot answer: no checkpoint {ckpt}")
    if args.check:
        print(f"ok: {args.run} on {args.split}")
        return
    answer_split(args.run, args.split, yaml.safe_load(Path(args.data_config).read_text()),
                 log=lambda s: print(s, flush=True))


if __name__ == "__main__":
    main()
