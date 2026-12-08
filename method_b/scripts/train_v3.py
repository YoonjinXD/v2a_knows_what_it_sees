"""Train v3: the off-screen decoder on top of the frozen v1 A / V answers (docs/v3_design.md).

    python method_b/scripts/train_v3.py --name v3  # configs/model/v3.yaml (cross-fit answers)
    python method_b/scripts/train_v3.py --name v3_s1 train.seed=1
    python method_b/scripts/train_v3.py --name v3_insample answers.source=insample
    python method_b/scripts/train_v3.py --name v3 --check  # only check config, answers and name

Needs pipeline step 9's answers (outputs/stage1/<run>/heldout_logits.npz or train_logits.npz). See
method_b/v2a_offscreen/training/train_v3.py for what is written where.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from v2a_offscreen.training.config import apply_overrides
from v2a_offscreen.training.train_v3 import check_config, train_v3


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/model/v3.yaml")
    parser.add_argument("--data_config", default="configs/data/vggsound.yaml")
    parser.add_argument("--name", required=True)
    parser.add_argument("--limit", type=int, default=0, help="only the first N clips per split (smoke test)")
    parser.add_argument("--check", action="store_true", help="check the config and its inputs, then stop")
    parser.add_argument("--overwrite", action="store_true", help="replace evaluation/results/<name> if it exists")
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()
    cfg = apply_overrides(yaml.safe_load(Path(args.config).read_text()), args.overrides)
    problems = check_config(cfg)
    if Path("evaluation/results", args.name).exists() and not args.overwrite:
        problems.append(f"evaluation/results/{args.name} exists; pick another name (or --overwrite)")
    if problems:
        raise SystemExit("cannot train:\n  " + "\n  ".join(problems))
    if args.check:
        print(f"ok: {args.name}")
        return
    data_cfg = yaml.safe_load(Path(args.data_config).read_text())
    best = train_v3(cfg, data_cfg, args.name, limit=args.limit, log=lambda s: print(s, flush=True))
    print(f"best epoch {best['epoch']}: mAP off {best['map_off']:.3f} (product rule on the same answers "
          f"{best['map_off_product']:.3f}); off-screen F1 {best['f1_off']:.3f} at t_O {best['t_o']:.3g}")


if __name__ == "__main__":
    main()
