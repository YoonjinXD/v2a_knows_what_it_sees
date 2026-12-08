"""Shared helpers for Stage 1 evaluation runs (v0 and v1): answer key, slices, the files every run writes, tables."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from v2a_offscreen.data.vggsounder import META_COLUMNS, build_av_targets, load_classes, load_labels
from v2a_offscreen.eval.metrics import (
    evaluate,
    offscreen_score,
    per_class_ap,
    predictions,
    sigmoid,
    truths,
)


class AnswerKey:
    """VGGSounder targets (N, C, 2), meta-flag slices and original VGGSound labels for a list of clips."""

    def __init__(self, cfg: dict):
        labels_dir = Path(cfg["labels_dir"])
        self.classes = load_classes(labels_dir / cfg["classes_csv"])
        self.df = load_labels(labels_dir / cfg["labels_csv"])
        self._by_clip = dict(tuple(self.df.groupby("video_id")))
        hf = pd.read_csv(labels_dir / "hf_metadata.csv")
        self.original = dict(zip(hf["file_name"].str.split("/").str[1], hf["text"]))

    def targets(self, clips: list[str]) -> np.ndarray:
        return np.stack([build_av_targets(self._by_clip[c], self.classes) for c in clips])

    def slices(self, clips: list[str]) -> dict[str, np.ndarray]:
        flags = {k: np.array([bool(self._by_clip[c][k].iloc[0]) for c in clips]) for k in META_COLUMNS}
        flags["no_flags"] = ~np.any(np.stack(list(flags.values())), axis=0)
        return flags

    def original_label_index(self, clips: list[str]) -> np.ndarray:
        index = {name: i for i, name in enumerate(self.classes)}
        return np.array([index.get(self.original.get(c, ""), -1) for c in clips])


def split_ids(cfg: dict, split: str) -> list[str]:
    """Clip ids of a split, minus the clips excluded for media problems (data/splits/exclude.csv)."""
    ids = Path(cfg["split_dir"], f"{split}.txt").read_text().split()
    exclude = Path(cfg.get("exclude", ""))
    if cfg.get("exclude") and exclude.exists():
        drop = set(pd.read_csv(exclude)["video_id"])
        ids = [c for c in ids if c not in drop]
    return ids


def per_class_table(classes: list[str], z_a: np.ndarray, z_v: np.ndarray, targets: np.ndarray, t_a: float,
                    t_v: float, t_o: float, z_s: np.ndarray | None = None,
                    z_off: np.ndarray | None = None) -> pd.DataFrame:
    """Per class on these clips: AP of each head (no threshold) and off-screen F1 at the global threshold t_o
    (with z_s: v2's off-screen score, which includes S; with z_off: the learned off-screen head's)."""
    y = truths(targets)
    p = predictions(z_a, z_v, t_a, t_v, t_o, z_s, z_off)
    tp = (p["off"] & y["off"]).sum(0)
    f1_off = np.where(y["off"].any(0), 2 * tp / np.maximum(p["off"].sum(0) + y["off"].sum(0), 1), np.nan)
    return pd.DataFrame(
        {
            "class": classes,
            "ap_a": per_class_ap(y["a"], z_a),
            "ap_v": per_class_ap(y["v"], z_v),
            "ap_off": per_class_ap(y["off"], offscreen_score(z_a, z_v, z_s, z_off)),
            "f1_off": f1_off,
            "n_audible": y["a"].sum(0),
            "n_visible": y["v"].sum(0),
            "n_offscreen": y["off"].sum(0),
            "n_called_offscreen": p["off"].sum(0),
        }
    ).round(4)


def write_eval(out_dir: str | Path, z_a: np.ndarray, z_v: np.ndarray, clips: list[str], key: AnswerKey,
               extra: dict | None = None, z_s: np.ndarray | None = None, z_off: np.ndarray | None = None) -> dict:
    """Tune the global thresholds (t_o, and t_a / t_v for the diagnostics) on these (val) clips, score them, and
    write to out_dir:
        val_logits.npz   clip ids + raw logits z_a, z_v (and v2's z_s, or the off-screen head's z_off) (float32,
                         ~2 MB): the notebooks redo every val figure from these, so a new plot or metric never needs
                         the embeddings
        eval.json        thresholds and every metric (eval/metrics.py)
        per_class.csv    per-class AP and off-screen F1
    With z_off, O comes from the head (offscreen: "head"), and map_off_product / f1_off_product say what the product
    rule σ(z_A)(1 − σ(z_V)) gets from the same run's A and V. Returns the metrics."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    targets = key.targets(clips)
    m = evaluate(z_a, z_v, targets, key.slices(clips), z_s=z_s, z_off=z_off)
    if z_off is not None:
        product = evaluate(z_a, z_v, targets)
        m.update(offscreen="head", map_off_product=product["map_off"], f1_off_product=product["f1_off"],
                 t_o_product=product["t_o"])
    m.update(extra or {})
    arrays = {"z_a": z_a.astype(np.float32), "z_v": z_v.astype(np.float32)}
    if z_s is not None:
        arrays["z_s"] = z_s.astype(np.float32)
    if z_off is not None:
        arrays["z_off"] = z_off.astype(np.float32)
    np.savez_compressed(out / "val_logits.npz", clips=np.array(clips), **arrays)
    (out / "eval.json").write_text(json.dumps(m, indent=1))
    per_class_table(key.classes, z_a, z_v, targets, m["t_a"], m["t_v"], m["t_o"], z_s, z_off).to_csv(
        out / "per_class.csv", index=False)
    return m


def ap_scores(clips: list[str], z_a: np.ndarray, z_v: np.ndarray, key: AnswerKey, z_s: np.ndarray | None = None,
              z_off: np.ndarray | None = None) -> dict[str, float]:
    """Pooled AP (all (clip, class) pairs at once) and Macro AP (mean of per-class AP) for off-screen, A and V, and
    off-screen precision / recall / F1 at the threshold t_O tuned on these clips (evaluation/evaluate.py)."""
    from sklearn.metrics import average_precision_score

    t = key.targets(clips)
    y = truths(t)
    o = offscreen_score(z_a, z_v, z_s, z_off)
    m = evaluate(z_a, z_v, t, z_s=z_s, z_off=z_off)
    out = {"pooled_ap_off": float(average_precision_score(y["off"].ravel(), o.ravel())),
           "macro_ap_off": float(np.nanmean(per_class_ap(y["off"], o))),
           "precision_off": m["precision_off"], "recall_off": m["recall_off"], "f1_off": m["f1_off"], "t_o": m["t_o"]}
    for h, z in (("a", z_a), ("v", z_v)):
        out[f"pooled_ap_{h}"] = float(average_precision_score(y[h].ravel(), np.ravel(z)))
        out[f"macro_ap_{h}"] = float(np.nanmean(per_class_ap(y[h], z)))
    return out


def run_ap_scores(run_dir: str | Path, key: AnswerKey) -> dict[str, float]:
    """ap_scores of a run from its val_logits.npz (with v2's z_s or the learned head's / v3's z_off if present)."""
    f = Path(run_dir) / "val_logits.npz"
    clips, z_a, z_v = load_logits(f)
    return ap_scores(clips, z_a, z_v, key, load_sync_logits(f), load_off_logits(f))


def load_logits(path: str | Path) -> tuple[list[str], np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as f:
        return [str(c) for c in f["clips"]], f["z_a"].astype(np.float64), f["z_v"].astype(np.float64)


def load_sync_logits(path: str | Path) -> np.ndarray | None:
    """v2's z_s from a val_logits.npz, or None for v0 / v1 runs."""
    return _optional_logits(path, "z_s")


def load_off_logits(path: str | Path) -> np.ndarray | None:
    """The learned off-screen head's z_off from a val_logits.npz, or None for runs without the head."""
    return _optional_logits(path, "z_off")


def _optional_logits(path: str | Path, name: str) -> np.ndarray | None:
    with np.load(path, allow_pickle=False) as f:
        return f[name].astype(np.float64) if name in f.files else None


def metrics_table(rows: dict[str, dict[str, float]], keys: list[str], names: dict[str, str] | None = None
                  ) -> list[str]:
    """Markdown table: one row per run/variant, one column per metric key."""
    names = names or METRIC_NAMES
    lines = ["| | " + " | ".join(names.get(k, k) for k in keys) + " |", "|---|" + "---|" * len(keys)]
    for name, m in rows.items():
        cells = [f"{m[k]:.3f}" if isinstance(m.get(k), float) else str(m.get(k, "–")) for k in keys]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return lines


def thresholds_line(m: dict) -> str:
    score = "σ(z_off) (the learned off-screen head)" if m.get("offscreen") == "head" else "σ(z_A)·(1−σ(z_V))"
    line = (f"Off-screen threshold (all classes; best off-screen F1 on val): O = {score} ≥ "
            f"{m['t_o']:.3g}. Diagnostic head thresholds (best A / V F1): A ≥ {m['t_a']:.2f} (p ≥ "
            f"{sigmoid(m['t_a']):.3g}), V ≥ {m['t_v']:.2f} (p ≥ {sigmoid(m['t_v']):.3g}).")
    if "map_off_product" in m:
        line += (f" The product rule σ(z_A)·(1−σ(z_V)) on this run's own A and V would get mAP off "
                 f"{m['map_off_product']:.3f}, F1 off {m['f1_off_product']:.3f}.")
    return line


METRIC_NAMES = {
    "map_a": "mAP A", "map_v": "mAP V", "map_off": "mAP off",
    "acc_a": "acc A", "acc_v": "acc V", "acc_off": "acc off",
    "f1_a": "F1 A", "f1_v": "F1 V", "f1_off": "F1 off", "precision_off": "P off", "recall_off": "R off",
    "t_a": "t_A", "t_v": "t_V", "t_o": "t_O",
}
MAIN_KEYS = ["map_a", "map_v", "map_off", "f1_a", "f1_v", "f1_off", "precision_off", "recall_off"]
ACC_KEYS = ["acc_a", "acc_v", "acc_off"]
SLICES = {"voice_over": "voice-over", "background_music": "background music", "static_image": "static image",
          "no_flags": "none of these"}
SLICE_KEYS = [f"f1_off[{k}]" for k in SLICES]
SLICE_NAMES = {f"f1_off[{k}]": f"F1 off: {v}" for k, v in SLICES.items()}


def v0_sanity(z_a: np.ndarray, z_v: np.ndarray, clips: list[str], key: AnswerKey) -> dict[str, float]:
    """Top-1 accuracy on the original single VGGSound label: the PE-AV paper reports ~47% (A→T) and 48% (V→T)."""
    orig = key.original_label_index(clips)
    ok = orig >= 0
    return {"top1_original_label_a": float((z_a.argmax(1)[ok] == orig[ok]).mean()),
            "top1_original_label_v": float((z_v.argmax(1)[ok] == orig[ok]).mean())}


def write_v0_summary(out_dir: str | Path, m: dict, encoder: str, split: str = "val") -> None:
    lines = [
        f"# v0 zero-shot: {encoder} on {split} ({m['clips']:,} clips)",
        "",
        "No training. A and V are PE-AV's own audio-text and video-text logits for each class prompt (mean of the "
        "prompt templates, the same queries v1 uses): `z = emb · text · scale + bias`.",
        "",
        "## Metrics",
        "",
        *metrics_table({"v0 zero-shot": m}, MAIN_KEYS),
        "",
        *metrics_table({"v0 zero-shot": m}, ACC_KEYS),
        "",
        thresholds_line(m) + " Tuned on val, so the thresholded numbers are a little optimistic. v0's raw "
        "probabilities are tiny (bias ≈ −10), so its thresholds (and t_O) sit far below 0.5.",
        "",
        "Off-screen F1 by clip slice:",
        "",
        *metrics_table({"v0 zero-shot": m}, SLICE_KEYS, SLICE_NAMES),
        "",
        "## Sanity check",
        "",
        f"Top-1 on the original single VGGSound label: A {m['top1_original_label_a']:.1%}, V "
        f"{m['top1_original_label_v']:.1%}. The PE-AV paper reports 47.1% (A→T) and 48.0% (V→T) on VGGSound with its "
        "own prompts; values far below that mean the encoder or preprocessing is broken.",
        "",
        f"Pairs: {m['audible_pairs']:,} audible, of which {m['offscreen_pairs']:,} off-screen. Per class: "
        "`per_class.csv`. Val logits: `val_logits.npz`. Figures: `method_b/notebooks/pe-av/01_v0_zero_shot.ipynb`.",
        "",
    ]
    Path(out_dir, "summary.md").write_text("\n".join(lines))
