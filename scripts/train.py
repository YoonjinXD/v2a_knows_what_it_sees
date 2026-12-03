"""Train the Stage 1 baseline (v1: A + V decoders) on cached PE-AV embeddings.

    python scripts/train.py --name v1_base
    python scripts/train.py --name v1_lr1e-4 train.lr=1e-4 model.layers=4      # dotted overrides
    python scripts/train.py --name v1_linear model.kind=linear

See src/v2a_offscreen/training/train.py for what is written where.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from v2a_offscreen.training.train import train


def apply_overrides(cfg: dict, overrides: list[str]) -> dict:
    for item in overrides:
        key, _, value = item.partition("=")
        if not _:
            raise SystemExit(f"override {item!r} must look like key.sub=value")
        node = cfg
        *parents, leaf = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        if leaf not in node:
            raise SystemExit(f"unknown config key {key!r}")
        node[leaf] = yaml.safe_load(value)
    return cfg


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/model/v1_av.yaml")
    parser.add_argument("--data_config", default="configs/data/vggsound.yaml")
    parser.add_argument("--name", required=True)
    parser.add_argument("--limit", type=int, default=0, help="only the first N clips per split (smoke test)")
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()
    cfg = apply_overrides(yaml.safe_load(Path(args.config).read_text()), args.overrides)
    data_cfg = yaml.safe_load(Path(args.data_config).read_text())
    best = train(cfg, data_cfg, args.name, limit=args.limit, log=lambda s: print(s, flush=True))
    print(f"best epoch {best['epoch']}: mAP A {best['map_a']:.3f}, V {best['map_v']:.3f}, off {best['map_off']:.3f}; "
          f"off-screen F1 {best['f1_off']:.3f} at t_O {best['t_o']:.3g}")


if __name__ == "__main__":
    main()
