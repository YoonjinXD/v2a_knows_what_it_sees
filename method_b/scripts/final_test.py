"""The final evaluation on the locked test split: run it once, after every choice has been made on val.

    python method_b/scripts/final_test.py --split val            # the check: must reproduce the saved val scores
    python method_b/scripts/final_test.py --split test --final   # the one-time test evaluation

Nothing is tuned here. The models and every threshold are the ones picked on val:

  baseline                  v0, zero-shot PE-AV (evaluation/results/v0/pe-av-large); its t_A, t_V, t_O
  off-screen classifier     v3 and v3_s1: the A / V answers are the mean of the 4 cross-fit v1 runs
                            (v1_r5_fold0..3, as v3's val answers were), and v3 reads them; each run's t_A, t_V, t_O

Thresholds come from each run's val eval.json. Pooled AP and Macro AP need no threshold; precision / recall / F1 are
at the val thresholds. Needs the PE-AV embeddings of the split (pipeline step 4) and the checkpoints
outputs/stage1/<run>/best.pt of the 4 fold runs and the 2 v3 runs (steps 9-10).

Writes evaluation/results/final_<split>/: summary.md, results.json, logits.npz (clip ids, the baseline's and the
classifier's logits). For --split val the summary also lists, per number, the difference from the saved val scores;
it should be ~0 (the answers are recomputed from the checkpoints, so tiny float differences are fine).
The test output is written once: a second run stops unless --overwrite is given.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import yaml

from v2a_offscreen.eval.metrics import evaluate, offscreen_score, per_class_ap, truths
from v2a_offscreen.eval.report import AnswerKey, split_ids

OUTPUTS, RESULTS = Path("outputs/stage1"), Path("evaluation/results")
BASELINE = "v0/pe-av-large"
CROSSFIT = ["v1_r5_fold0", "v1_r5_fold1", "v1_r5_fold2", "v1_r5_fold3"]
V3_RUNS = ["v3", "v3_s1"]
NAMES = {BASELINE: "Baseline (zero-shot PE-AV)", "v3": "Off-screen classifier, seed 0",
         "v3_s1": "Off-screen classifier, seed 1"}
COLUMNS = [("pooled_ap_off", "Pooled AP"), ("macro_ap_off", "Macro AP"), ("precision_off", "P"),
           ("recall_off", "R"), ("f1_off", "F1"), ("macro_ap_a", "Macro AP A"), ("macro_ap_v", "Macro AP V")]
SLICES = ["background_music", "static_image", "voice_over", "no_flags"]


def val_thresholds(run: str) -> tuple[float, float, float]:
    m = json.loads((RESULTS / run / "eval.json").read_text())
    return m["t_a"], m["t_v"], m["t_o"]


def scores(z_a, z_v, targets, slices, thresholds, z_off=None) -> dict[str, float]:
    """Every number of the table at fixed thresholds: AP (no threshold) and P / R / F1 at `thresholds`."""
    from sklearn.metrics import average_precision_score

    y = truths(targets)
    o = offscreen_score(z_a, z_v, z_off=z_off)
    m = evaluate(z_a, z_v, targets, slices, thresholds=thresholds, z_off=z_off)
    out = {"pooled_ap_off": float(average_precision_score(y["off"].ravel(), o.ravel())),
           "macro_ap_off": float(np.nanmean(per_class_ap(y["off"], o)))}
    for h, z in (("a", z_a), ("v", z_v)):
        out[f"pooled_ap_{h}"] = float(average_precision_score(y[h].ravel(), np.ravel(z)))
        out[f"macro_ap_{h}"] = float(np.nanmean(per_class_ap(y[h], z)))
    keep = ("t_a", "t_v", "t_o", "precision_off", "recall_off", "f1_off", "f1_a", "f1_v", "audible_pairs",
            "visible_pairs", "offscreen_pairs", "predicted_offscreen_pairs")
    out.update({k: m[k] for k in keep})
    out.update({k: v for k, v in m.items() if k.startswith("f1_off[")})
    return out


def saved_val(run: str) -> dict[str, float]:
    """The run's saved val scores, computed the same way from its val_logits.npz (for the --split val check)."""
    from v2a_offscreen.eval.report import load_logits, load_off_logits

    f = RESULTS / run / "val_logits.npz"
    clips, z_a, z_v = load_logits(f)
    return {"clips": clips, "z_a": z_a, "z_v": z_v, "z_off": load_off_logits(f)}


def baseline_logits(store, clips: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """v0's logits, as method_b/scripts/run_v0.py computes them (template = mean of the prompt templates)."""
    from v2a_offscreen.encoders.pe_av import match_logits

    text, p = store.text(), store.meta["logit_params"]
    return (match_logits(store.get("audio_emb", clips), text["text_audio"].mean(0), p["audio_text_scale"],
                         p["audio_text_bias"]),
            match_logits(store.get("video_emb", clips), text["text_video"].mean(0), p["video_text_scale"],
                         p["video_text_bias"]))


def classifier_logits(store, clips: list[str], log=print) -> dict[str, np.ndarray]:
    """The 4 fold runs' mean A / V answers and each v3 run's off-screen logits."""
    import torch

    from v2a_offscreen.models.v1 import load_stage1
    from v2a_offscreen.models.v3 import load_v3
    from v2a_offscreen.training.common import load_lengths, load_tokens, pick_device
    from v2a_offscreen.training.train_v1 import predict_logits
    from v2a_offscreen.training.train_v3 import predict_off

    device = pick_device()
    amp = device.type == "cuda"
    za, zv = [], []
    for run in CROSSFIT:
        model, ckpt = load_stage1(OUTPUTS / run / "best.pt", device)
        pool = ckpt["config"]["pool"]
        data = {"audio": load_tokens(store, clips, "audio_tokens", pool["audio"]),
                "video": load_tokens(store, clips, "video_tokens", pool["video"])}
        data["audio_len"], data["video_len"] = load_lengths(store, clips, pool, data["audio"].shape[1],
                                                            data["video"].shape[1])
        z = predict_logits(model, data, device, amp=amp)
        za.append(z["a"])
        zv.append(z["v"])
        log(f"{run} (epoch {ckpt['epoch']}) answered {len(clips)} clips on {device}")
    out = {"z_a": np.mean(za, 0).astype(np.float32), "z_v": np.mean(zv, 0).astype(np.float32)}
    for run in V3_RUNS:
        model, ckpt = load_v3(OUTPUTS / run / "best.pt", device)
        out[f"z_off_{run}"] = predict_off(model, torch.from_numpy(out["z_a"]), torch.from_numpy(out["z_v"]), device,
                                          amp=amp)
        log(f"{run} (epoch {ckpt['epoch']}) scored {len(clips)} clips")
    return out


def missing_inputs(embeddings: Path) -> list[str]:
    need = [OUTPUTS / r / "best.pt" for r in CROSSFIT + V3_RUNS]
    need += [RESULTS / r / "eval.json" for r in [BASELINE, *V3_RUNS]]
    need += [embeddings / "meta.yaml"]
    return [str(p) for p in need if not p.exists()]


def fmt(x: float) -> str:
    return f"{x:.3f}"


def write_summary(out: Path, split: str, n_clips: int, rows: dict[str, dict], check: dict[str, dict] | None,
                  info: dict) -> None:
    lines = [f"# Final evaluation on the {split} split", "",
             f"{n_clips} clips, {info['date']}, git {info['git']}. Models and thresholds (t_A, t_V, t_O) were all "
             "picked on val; nothing is tuned on these clips. Off-screen = audible and not visible.", "",
             "| | " + " | ".join(c for _, c in COLUMNS) + " |", "|---|" + "---|" * len(COLUMNS)]
    for name, m in rows.items():
        lines.append(f"| {name} | " + " | ".join(fmt(m[k]) for k, _ in COLUMNS) + " |")
    lines += ["", "Pooled AP / Macro AP: off-screen score ranked over all (clip, class) pairs / per class. "
              "P, R, F1: off-screen calls at the val threshold t_O. Macro AP A / V: the audible / visible logits.", "",
              "Off-screen F1 per clip slice:", "", "| | " + " | ".join(SLICES) + " |", "|---|" + "---|" * len(SLICES)]
    for name, m in rows.items():
        lines.append(f"| {name} | " + " | ".join(fmt(m.get(f"f1_off[{s}]", float("nan"))) for s in SLICES) + " |")
    lines += ["", "Pairs: " + ", ".join(f"{k.replace('_pairs', '')} {next(iter(rows.values()))[k]}"
                                        for k in ("audible_pairs", "visible_pairs", "offscreen_pairs")), ""]
    if check:
        lines += ["## Check against the saved val scores", "",
                  "Largest absolute difference over the table's numbers (should be ~0):", ""]
        lines += [f"- {name}: {fmt(d['max_abs_diff'])} ({d['worst']})" for name, d in check.items()]
        lines.append("")
    (out / "summary.md").write_text("\n".join(lines))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", choices=["val", "test"], required=True)
    p.add_argument("--final", action="store_true", help="required for the locked test split")
    p.add_argument("--overwrite", action="store_true", help="replace an existing final_test output")
    p.add_argument("--config", default="configs/data/vggsound.yaml")
    p.add_argument("--embeddings", default="data/embeddings/pe-av-large")
    a = p.parse_args()
    if a.split == "test" and not a.final:
        raise SystemExit("the test split is locked: pass --final only for the one-time final evaluation")
    out = RESULTS / f"final_{a.split}"
    if a.split == "test" and (out / "results.json").exists() and not a.overwrite:
        raise SystemExit(f"{out} exists: the test split was already evaluated (pass --overwrite to redo it)")
    problems = missing_inputs(Path(a.embeddings))
    if problems:
        raise SystemExit("cannot evaluate, missing:\n  " + "\n  ".join(problems))

    from v2a_offscreen.data.embeddings import EmbeddingStore
    from v2a_offscreen.training.common import git_commit, to_plain

    t0 = time.time()
    cfg = yaml.safe_load(Path(a.config).read_text())
    store = EmbeddingStore(a.embeddings)
    split = split_ids(cfg, a.split)
    clips = [c for c in split if c in store]
    if len(clips) != len(split):
        raise SystemExit(f"{len(split) - len(clips)} of {len(split)} {a.split} clips are not in {a.embeddings}")
    key = AnswerKey(cfg)
    targets, slices = key.targets(clips), key.slices(clips)
    print(f"{a.split}: {len(clips)} clips", flush=True)

    b_a, b_v = baseline_logits(store, clips)
    z = classifier_logits(store, clips)
    rows = {NAMES[BASELINE]: scores(b_a, b_v, targets, slices, val_thresholds(BASELINE))}
    for run in V3_RUNS:
        rows[NAMES[run]] = scores(z["z_a"], z["z_v"], targets, slices, val_thresholds(run), z_off=z[f"z_off_{run}"])
    seeds = [rows[NAMES[r]] for r in V3_RUNS]
    rows["Off-screen classifier, mean of 2 seeds"] = {k: float(np.mean([s[k] for s in seeds])) for k in seeds[0]}

    check = None
    if a.split == "val":  # recompute the same numbers from the saved val logits: the two must agree
        check = {}
        for run in [BASELINE, *V3_RUNS]:
            s = saved_val(run)
            if s["clips"] != clips:
                raise SystemExit(f"{run}'s saved val logits cover other clips than the val split")
            ref = scores(s["z_a"], s["z_v"], targets, slices, val_thresholds(run), z_off=s["z_off"])
            diffs = {k: abs(rows[NAMES[run]][k] - ref[k]) for k, _ in COLUMNS}
            worst = max(diffs, key=diffs.get)
            check[NAMES[run]] = {"max_abs_diff": diffs[worst], "worst": worst, "saved": ref}

    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "logits.npz", clips=np.array(clips), z_a_baseline=b_a.astype(np.float32),
                        z_v_baseline=b_v.astype(np.float32), **z)
    info = {"split": a.split, "clips": len(clips), "date": time.strftime("%Y-%m-%d %H:%M"), "git": git_commit(),
            "baseline": BASELINE, "answers": CROSSFIT, "v3_runs": V3_RUNS,
            "thresholds": {r: dict(zip(("t_a", "t_v", "t_o"), val_thresholds(r))) for r in [BASELINE, *V3_RUNS]},
            "minutes": round((time.time() - t0) / 60, 2)}
    (out / "results.json").write_text(json.dumps(to_plain({**info, "rows": rows, "check": check}), indent=1))
    write_summary(out, a.split, len(clips), rows, check, info)
    print((out / "summary.md").read_text(), flush=True)


if __name__ == "__main__":
    main()
