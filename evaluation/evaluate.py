"""Re-score Stage 1 runs from their saved val logits (laptop, seconds; no embeddings or GPU needed).

    python evaluation/evaluate.py                       # every run in evaluation/results/ with a val_logits.npz
    python evaluation/evaluate.py v1_base v0/pe-av-large

For each run it tunes the global thresholds on val again and rewrites eval.json, per_class.csv and summary.md
(eval/metrics.py has the definitions); for v2 runs also with S (z_s) and the sync AUCs from sync_val.npz, for v1 runs
with the learned off-screen head with its z_off. Then it writes evaluation/results/summary.md, one table with every run,
and summary_ap.md / .csv (Pooled AP, Macro AP, Precision, Recall, F1: the talk's table). Use it after changing a
metric; the training and v0 cluster steps write the same files themselves.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from v2a_offscreen.eval.metrics import evaluate, stage1_metrics, sync_effect, sync_scores, truths
from v2a_offscreen.eval.report import (
    ACC_KEYS,
    MAIN_KEYS,
    AnswerKey,
    load_logits,
    load_off_logits,
    load_sync_logits,
    metrics_table,
    run_ap_scores,
    split_ids,
    v0_sanity,
    write_eval,
    write_v0_summary,
)
from v2a_offscreen.training.train_v1 import write_summary
from v2a_offscreen.training.train_v2 import predict_nothing, write_sync_summary

ROOT = Path("evaluation/results")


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


def kind(name: str) -> str:
    if name.startswith("v0"):
        return "v0"
    if name.startswith("v1_r5_fold"):
        return "v1 (cross-fit fold for v3)"
    return name.split("_")[0]


def write_ap_summary(key: AnswerKey, val: set[str]) -> None:
    """evaluation/results/summary_ap.md and .csv: Pooled AP, Macro AP, Precision, Recall, F1 of every run (the talk's
    table), from the saved val logits; writes no run files."""
    rows = {}
    for f in sorted(ROOT.glob("**/val_logits.npz")):
        d = f.parent
        if set(load_logits(f)[0]) != val:
            raise SystemExit(f"{d}: its logits are not the current val clips")
        rows[str(d.relative_to(ROOT))] = run_ap_scores(d, key)
    # reference: calls nothing; a constant score's AP is the share of positives (pooled) or per class (macro)
    clips = sorted(val)
    y = truths(key.targets(clips))
    nothing = {"precision_off": 0.0, "recall_off": 0.0, "f1_off": 0.0, "t_o": np.inf}
    for h in ("off", "a", "v"):
        nothing[f"pooled_ap_{h}"] = float(y[h].mean())
        nothing[f"macro_ap_{h}"] = float(np.mean([y[h][:, c].mean() for c in range(y[h].shape[1]) if y[h][:, c].any()]))
    rows["(predict nothing)"] = nothing

    df = pd.DataFrame.from_dict(rows, orient="index")
    df.insert(0, "kind", [kind(n) if n != "(predict nothing)" else "reference" for n in df.index])
    df.index.name = "run"
    df.round(4).to_csv(ROOT / "summary_ap.csv")

    def table(cols: list[str], names: list[str]) -> list[str]:
        lines = ["| run | kind | " + " | ".join(names) + " |", "|---|---|" + "---|" * len(cols)]
        for run, r in df.iterrows():
            lines.append(f"| {run} | {r['kind']} | " + " | ".join(f"{r[c]:.3f}" for c in cols) + " |")
        return lines

    md = [
        "# Stage 1 runs on val: Pooled AP, Macro AP, Precision, Recall, F1",
        "",
        ("`evaluation/evaluate.py`, from each run's saved val logits (765 clips × 309 classes). Off-screen "
        "score O as in `summary.md` (product rule, with S for v2, σ(z_off) for runs with the learned head and for "
        "v3). **Pooled AP**: AP over all (clip, class) pairs together, so frequent classes weigh more. **Macro AP**: "
        "AP per class, mean over "
        "classes with a positive (= mAP off of `summary.md`). **Precision / Recall / F1**: over all pairs at the one "
        "threshold t_O tuned on val for best F1. The last row predicts nothing (its AP is the share of positives)."),
        "",
        "## Off-screen",
        "",
        *table(["pooled_ap_off", "macro_ap_off", "precision_off", "recall_off", "f1_off"],
               ["Pooled AP", "Macro AP", "Precision", "Recall", "F1"]),
        "",
        "## Audible and visible (threshold-free)",
        "",
        "v2 and v3 runs carry the A and V of the v1 runs they build on (v3: the mean of the 4 cross-fit folds).",
        "",
        *table(["pooled_ap_a", "macro_ap_a", "pooled_ap_v", "macro_ap_v"],
               ["Pooled AP A", "Macro AP A", "Pooled AP V", "Macro AP V"]),
        "",
    ]
    (ROOT / "summary_ap.md").write_text("\n".join(md))
    print(df[["kind", "pooled_ap_off", "macro_ap_off", "precision_off", "recall_off", "f1_off"]].round(3).to_string())
    print(f"wrote {ROOT / 'summary_ap.md'} and {ROOT / 'summary_ap.csv'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="*", help="run dirs under evaluation/results (default: all)")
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
        "Every run with saved val logits, scored the same way (`evaluation/evaluate.py`, definitions in "
        "`method_b/v2a_offscreen/eval/metrics.py`). Off-screen = O = σ(z_A)·(1−σ(z_V)) ≥ t_O, one threshold for all "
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
    write_ap_summary(key, val_ids)


if __name__ == "__main__":
    main()
