"""Train the Stage 1 baseline (v1: A + V decoders) on cached PE-AV embeddings.

    python method_b/scripts/train_v1.py --name v1_base
    python method_b/scripts/train_v1.py --name v1_lr1e-4 train.lr=1e-4 model.layers=4  # dotted overrides
    python method_b/scripts/train_v1.py --name v1_linear model.kind=linear
    python method_b/scripts/train_v1.py --name v1_r4_ast audio_extra=ast --check  # only check config, inputs and name

See method_b/v2a_offscreen/training/train_v1.py for what is written where.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from v2a_offscreen.training.config import apply_overrides
from v2a_offscreen.training.train_v1 import check_config, train


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/model/v1_av.yaml")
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
    best = train(cfg, data_cfg, args.name, limit=args.limit, log=lambda s: print(s, flush=True))
    print(f"best epoch {best['epoch']}: mAP A {best['map_a']:.3f}, V {best['map_v']:.3f}, off {best['map_off']:.3f}; "
          f"off-screen F1 {best['f1_off']:.3f} at t_O {best['t_o']:.3g}")


if __name__ == "__main__":
    main()
