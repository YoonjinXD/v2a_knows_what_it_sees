"""Command-line config overrides shared by method_b/scripts/train_v1.py (v1) and method_b/scripts/train_v2.py (v2)."""
from __future__ import annotations

import yaml


def apply_overrides(cfg: dict, overrides: list[str]) -> dict:
    """Apply dotted `key.sub=value` overrides (values parsed as YAML) to a nested config, in place. Only keys that
    already exist can be set, so a typo fails instead of being ignored."""
    for item in overrides:
        key, sep, value = item.partition("=")
        if not sep:
            raise SystemExit(f"override {item!r} must look like key.sub=value")
        node = cfg
        *parents, leaf = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        if leaf not in node:
            raise SystemExit(f"unknown config key {key!r}")
        node[leaf] = yaml.safe_load(value)
    return cfg
