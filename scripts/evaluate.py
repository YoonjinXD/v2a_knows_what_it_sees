"""Re-score Stage 1 runs from their saved val logits (laptop, seconds; no embeddings or GPU needed).

    python scripts/evaluate.py                       # every run in results/stage1/ with a val_logits.npz
    python scripts/evaluate.py v1_base v0/pe-av-large

For each run it tunes the global thresholds on val again and rewrites eval.json, per_class.csv and summary.md
(eval/metrics.py has the definitions); for v2 runs also with S (z_s) and the sync AUCs from sync_val.npz, for v1 runs
with the learned off-screen head with its z_off. Then it writes results/stage1/summary.md, one table with every run. Use it after changing a metric; the training and v0 cluster steps write the same files themselves.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from v2a_offscreen.eval.metrics import evaluate, stage1_metrics, sync_effect, sync_scores
from v2a_offscreen.eval.report import (
    ACC_KEYS,
    MAIN_KEYS,
    AnswerKey,
    load_logits,
    load_off_logits,
    load_sync_logits,
    metrics_table,
    split_ids,
    v0_sanity,
    write_eval,
    write_v0_summary,
)
from v2a_offscreen.training.train import write_summary
from v2a_offscreen.training.train_sync import predict_nothing, write_sync_summary

ROOT = Path("results/stage1")


def runs(names: list[str]) -> list[Path]:
    if names:
        return [ROOT / n for n in names]
    return sorted(p.parent for p in ROOT.glob("**/val_logits.npz"))


def rescore(d: Path, key: AnswerKey, val_ids: set[str]) -> dict:
    clips, z_a, z_v = load_logits(d / "val_logits.npz")
    if set(clips) != val_ids:
        raise SystemExit(f"{d}: its {len(clips)} logits are not the {len(val_ids)} val clips of the current split")
    z_s = load_sync_logits(d / "val_logits.npz")
    if z_s is not None:  # a v2 run: its own S on top of its base run's A and V
        run = json.loads((d / "run.json").read_text())
        history = [json.loads(x) for x in (d / "metrics.jsonl").read_text().splitlines() if x.strip()]
        targets = key.targets(clips)
        t_o_v1 = evaluate(z_a, z_v, targets)["t_o"]
        t_o_v2 = evaluate(z_a, z_v, targets, z_s=z_s)["t_o"]
        extra = {"epoch": run["best_epoch"], "base_run": run["base_run"], "t_o_v1": t_o_v1,
                 **sync_effect(z_a, z_v, z_s, targets, t_o_v1, t_o_v2)}
        sv = np.load(d / "sync_val.npz")
        mask = sv["mask"]
        extra.update(sync_scores(sv["z_s"].astype(np.float64)[mask], np.repeat(sv["kinds"], mask.sum(1))))
        m = write_eval(d, z_a, z_v, clips, key, extra=extra, z_s=z_s)
        write_sync_summary(d, run, history, m, predict_nothing(targets, key.slices(clips)))
    elif (d / "run.json").exists():  # a v1 training run, or v3 (same files; its z_a, z_v are the answers it read)
        run = json.loads((d / "run.json").read_text())
        history = [json.loads(x) for x in (d / "metrics.jsonl").read_text().splitlines() if x.strip()]
        extra = {"epoch": run["best_epoch"], **({"answers": run["answers"]} if "answers" in run else {})}
        m = write_eval(d, z_a, z_v, clips, key, extra=extra, z_off=load_off_logits(d / "val_logits.npz"))
        write_summary(d, run, history, m)
    else:  # v0
        m = write_eval(d, z_a, z_v, clips, key, extra={"template": "mean", **v0_sanity(z_a, z_v, clips, key)})
        write_v0_summary(d, m, d.name)
    return m


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="*", help="run dirs under results/stage1 (default: all)")
    parser.add_argument("--config", default="configs/data/vggsound.yaml")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    key = AnswerKey(cfg)
    val_ids = set(split_ids(cfg, "val"))
    for d in runs(args.runs):
        m = rescore(d, key, val_ids)
        print(f"{d.relative_to(ROOT)!s:20s} mAP A {m['map_a']:.3f} V {m['map_v']:.3f} off {m['map_off']:.3f} | "
              f"F1 off {m['f1_off']:.3f}")

    # every run with an eval.json, also those whose val logits are not here to re-score (written by the same code
    # on the cluster)
    rows = {str(p.parent.relative_to(ROOT)): json.loads(p.read_text()) for p in sorted(ROOT.glob("**/eval.json"))}
    # reference: a "model" that calls nothing audible, visible or off-screen (constant logits, infinite thresholds)
    val = sorted(val_ids)
    t = key.targets(val)
    rows["(predict nothing)"] = stage1_metrics(np.zeros(t.shape[:2]), np.zeros(t.shape[:2]), t, np.inf, np.inf, np.inf)
    lines = [
        "# Stage 1 runs on val",
        "",
        "Every run with saved val logits, scored the same way (`scripts/evaluate.py`, definitions in "
        "`src/v2a_offscreen/eval/metrics.py`). Off-screen = O = σ(z_A)·(1−σ(z_V)) ≥ t_O, one threshold for all "
        "309 classes, tuned on val for best off-screen F1 (runs with the learned off-screen head, round 4: "
        "O = σ(z_off)). F1 A / V use their own diagnostic thresholds t_A, t_V "
        "(best A / V F1). mAP needs no threshold. The last row is a "
        "reference that predicts nothing (its mAP is the share of positives, i.e. chance).",
        "",
        "## Ranking (no threshold)",
        "",
        *metrics_table(rows, ["map_a", "map_v", "map_off"]),
        "",
        "## At the tuned thresholds",
        "",
        *metrics_table(rows, [k for k in MAIN_KEYS if not k.startswith("map")] + ["t_o", "t_a", "t_v"]),
        "",
        "## Accuracy",
        "",
        "Pair accuracy is close to 1 for any model: fewer than 1% of the (clip, class) pairs are positive, so "
        "calling everything negative (last row) already scores ~0.99. Compare against the last row, not against 0.",
        "",
        *metrics_table(rows, ACC_KEYS),
        "",
    ]
    (ROOT / "summary.md").write_text("\n".join(lines))
    print(f"wrote {ROOT / 'summary.md'}")


if __name__ == "__main__":
    main()
