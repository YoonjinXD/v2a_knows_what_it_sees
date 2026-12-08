"""Train v2's Sync decoder (phase 4) on sync examples, on top of a frozen v1 run.

    python method_b/scripts/train_v2.py --name v2_fusion                        # configs/model/v2_sync.yaml as is
    python method_b/scripts/train_v2.py --name v2_learned input=learned         # the learned-fusion control
    python method_b/scripts/train_v2.py --name v2_x base_run=v1_e10_r2 --check

See method_b/v2a_offscreen/training/train_v2.py for what is written where, docs/v2_sync_design.md for the design.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from v2a_offscreen.training.config import apply_overrides
from v2a_offscreen.training.train_v2 import check_config, train_sync


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/model/v2_sync.yaml")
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
        print(f"ok: {args.name} (input {cfg['input']}, base run {cfg['base_run']})")
        return
    data_cfg = yaml.safe_load(Path(args.data_config).read_text())
    best = train_sync(cfg, data_cfg, args.name, limit=args.limit, log=lambda s: print(s, flush=True))
    print(f"best epoch {best['epoch']}: sync AUC {best['sync_auc']:.3f} (shifted {best['sync_auc[shifted]']:.3f}, "
          f"swapped {best['sync_auc[swapped]']:.3f}); val mAP off {best['map_off']:.3f}, F1 off {best['f1_off']:.3f}")


if __name__ == "__main__":
    main()
