"""Stage 1 metrics: plain multi-label classification scores (used on val during development, on test only once).

Inputs are logits z_a, z_v of shape (N, C), one per (clip, class), and the VGGSounder answer key targets
(N, C, 2) holding (A, V). A pair is
    off-screen  if A=1 and V=0   (modality code "A")
    on-screen   if A=1 and V=1   (modality code "AV")

The off-screen decision uses ONE threshold on the off-screen score, the same for all 309 classes:
    O = sigmoid(z_a) * (1 - sigmoid(z_v)),   off-screen = O >= t_o
t_o is picked on val by best off-screen F1 over every cut point (`tune_threshold`). The heads also get one
threshold each, t_a on z_a and t_v on z_v (best A / V F1); they only feed the diagnostic A and V scores and
split the pairs that are not off-screen into on-screen and absent (inference/decision.py).

v2 (phase 4) adds the sync logit z_s: a sound counts as seen only if it is visible AND in sync, so
    O = sigmoid(z_a) * (1 - sigmoid(z_v) * sigmoid(z_s))
with the same single threshold. Every function below takes an optional z_s; without it, O is v1's.

A v1 run with the learned off-screen head (round 4, models/stage1.py) scores off-screen directly:
    O = sigmoid(z_off)
Every function below also takes an optional z_off; with it, O comes from the head and z_a / z_v only feed the
A and V diagnostics.

Reported (`stage1_metrics`):
  map_a / map_v / map_off   mean over classes of the per-class AP (classes with at least one positive).
                            Needs no threshold. Off-screen score: O (the same score t_o cuts).
  acc_* / precision_* / recall_* / f1_*
                            over all (clip, class) pairs, for off (O >= t_o) and, as diagnostics, a (z_a >= t_a)
                            and v (z_v >= t_v).
  f1_off[slice]             off-screen F1 on clip slices (voice-over, background music, static image, none of
                            these).

`sync_scores` scores S itself on sync examples (data/sync.py): ROC AUC of matching against each kind of negative.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score

HEADS = ("a", "v", "off")


def sigmoid(z: np.ndarray) -> np.ndarray:
    return np.exp(-np.logaddexp(0.0, -np.asarray(z, dtype=np.float64)))


def bce(z: np.ndarray, y: np.ndarray) -> float:
    """Mean binary cross-entropy of logits z against 0/1 targets y."""
    z = np.asarray(z, dtype=np.float64)
    return float(np.mean(np.logaddexp(0.0, z) - y * z))


def per_class_ap(y: np.ndarray, s: np.ndarray) -> np.ndarray:
    """(N, C) binary targets and scores -> (C,) AP, NaN for classes without positives."""
    out = np.full(y.shape[1], np.nan)
    for c in range(y.shape[1]):
        if y[:, c].any():
            out[c] = average_precision_score(y[:, c], s[:, c])
    return out


def threshold_curve(z: np.ndarray, y: np.ndarray) -> dict[str, np.ndarray]:
    """Precision, recall and F1 of `z >= t` for every cut point t between two distinct scores (logits or O; the
    exhaustive grid search). Returns arrays over the cut points, sorted from the highest threshold to the lowest."""
    z, y = np.ravel(z).astype(np.float64), np.ravel(y) > 0.5
    order = np.argsort(-z, kind="stable")
    zs, ys = z[order], y[order]
    keep = np.r_[zs[:-1] > zs[1:], True]  # cut only between distinct values
    tp = np.cumsum(ys)[keep]
    called = np.arange(1, len(zs) + 1)[keep]
    nxt = np.r_[zs[1:], zs[-1] - 1.0][keep]
    t = (zs[keep] + nxt) / 2  # halfway to the next lower logit
    pos = max(int(y.sum()), 1)
    precision, recall = tp / called, tp / pos
    return {"threshold": t, "precision": precision, "recall": recall, "f1": 2 * tp / (called + pos)}


def tune_threshold(z: np.ndarray, y: np.ndarray) -> float:
    """The single threshold on z (a logit or O) with the best F1 over all (clip, class) pairs."""
    c = threshold_curve(z, y)
    return float(c["threshold"][int(np.argmax(c["f1"]))])


def binary_scores(pred: np.ndarray, true: np.ndarray) -> dict[str, float]:
    """Accuracy, precision, recall and F1 of 0/1 predictions over all pairs."""
    pred, true = np.ravel(pred).astype(bool), np.ravel(true).astype(bool)
    tp = int((pred & true).sum())
    precision = tp / max(int(pred.sum()), 1)
    recall = tp / max(int(true.sum()), 1)
    return {"acc": float((pred == true).mean()) if len(pred) else float("nan"), "precision": precision,
            "recall": recall, "f1": 2 * precision * recall / max(precision + recall, 1e-12)}


def predictions(z_a: np.ndarray, z_v: np.ndarray, t_a: float, t_v: float, t_o: float,
                z_s: np.ndarray | None = None, z_off: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """0/1 calls per (clip, class): audible (z_a >= t_a), visible (z_v >= t_v) and off-screen (O >= t_o)."""
    return {"a": np.asarray(z_a) >= t_a, "v": np.asarray(z_v) >= t_v,
            "off": offscreen_score(z_a, z_v, z_s, z_off) >= t_o}


def truths(targets: np.ndarray) -> dict[str, np.ndarray]:
    a, v = targets[..., 0] > 0.5, targets[..., 1] > 0.5
    return {"a": a, "v": v, "off": a & ~v}


def offscreen_score(z_a: np.ndarray, z_v: np.ndarray, z_s: np.ndarray | None = None,
                    z_off: np.ndarray | None = None) -> np.ndarray:
    """O = P(audible) * P(not seen), the score both mAP off and the off-screen threshold t_o use. Seen = visible
    (v1), or visible and in sync (v2, with z_s). With the learned off-screen head's logit z_off: O = sigmoid(z_off)."""
    if z_off is not None:
        return sigmoid(z_off)
    seen = sigmoid(z_v) if z_s is None else sigmoid(z_v) * sigmoid(z_s)
    return sigmoid(z_a) * (1 - seen)


def stage1_metrics(
    z_a: np.ndarray,
    z_v: np.ndarray,
    targets: np.ndarray,
    t_a: float,
    t_v: float,
    t_o: float,
    slices: dict[str, np.ndarray] | None = None,
    z_s: np.ndarray | None = None,
    z_off: np.ndarray | None = None,
) -> dict[str, float]:
    """Every metric of the module docstring at the given thresholds (t_a, t_v: logits; t_o: on O)."""
    y = truths(targets)
    p = predictions(z_a, z_v, t_a, t_v, t_o, z_s, z_off)
    m: dict[str, float] = {
        "t_a": float(t_a), "t_v": float(t_v), "t_o": float(t_o),
        "map_a": float(np.nanmean(per_class_ap(y["a"], z_a))),
        "map_v": float(np.nanmean(per_class_ap(y["v"], z_v))),
        "map_off": float(np.nanmean(per_class_ap(y["off"], offscreen_score(z_a, z_v, z_s, z_off)))),
    }
    for h in HEADS:
        m.update({f"{k}_{h}": v for k, v in binary_scores(p[h], y[h]).items()})
    m.update(clips=len(targets), audible_pairs=int(y["a"].sum()), visible_pairs=int(y["v"].sum()),
             offscreen_pairs=int(y["off"].sum()), predicted_offscreen_pairs=int(p["off"].sum()))
    for name, mask in (slices or {}).items():
        if mask.any():
            m[f"f1_off[{name}]"] = binary_scores(p["off"][mask], y["off"][mask])["f1"]
    return m


def evaluate(
    z_a: np.ndarray,
    z_v: np.ndarray,
    targets: np.ndarray,
    slices: dict[str, np.ndarray] | None = None,
    thresholds: tuple[float, float, float] | None = None,
    z_s: np.ndarray | None = None,
    z_off: np.ndarray | None = None,
) -> dict[str, float]:
    """stage1_metrics at `thresholds` (t_a, t_v, t_o), or at the thresholds tuned on these same clips (val) if
    None."""
    if thresholds is None:
        y = truths(targets)
        thresholds = (tune_threshold(z_a, y["a"]), tune_threshold(z_v, y["v"]),
                      tune_threshold(offscreen_score(z_a, z_v, z_s, z_off), y["off"]))
    return stage1_metrics(z_a, z_v, targets, *thresholds, slices=slices, z_s=z_s, z_off=z_off)


def _auc(pos: np.ndarray, neg: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    return float(roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg]))


def sync_scores(z: np.ndarray, kinds: list[str] | np.ndarray, negatives=("shifted", "swapped"),
                extra=("swapped_same_video",)) -> dict[str, float]:
    """S on sync examples, one (example, class) pair per entry: logits z and each pair's example kind
    ("matching" = in sync; everything else is not). ROC AUC of matching against each kind of negative
    (sync_auc[<kind>]), against all of them (sync_auc_all), and `sync_auc`, the mean over `negatives`: the
    selection metric, so the easy swapped examples cannot hide a failure on the shifted ones."""
    z, kinds = np.asarray(z, dtype=np.float64), np.asarray(kinds)
    pos = z[kinds == "matching"]
    m = {f"sync_auc[{k}]": _auc(pos, z[kinds == k]) for k in (*negatives, *extra)}
    m["sync_auc_all"] = _auc(pos, z[kinds != "matching"])
    m["sync_auc"] = float(np.nanmean([m[f"sync_auc[{k}]"] for k in negatives]))
    m.update({f"sync_pairs[{k}]": int((kinds == k).sum()) for k in ("matching", *negatives, *extra)})
    return m


def sync_effect(z_a: np.ndarray, z_v: np.ndarray, z_s: np.ndarray, targets: np.ndarray, t_o_v1: float,
                t_o_v2: float) -> dict[str, float]:
    """What S changes on real (VGGSounder) pairs, v2 at its threshold against v1 at its own:
    - hiV off: true off-screen pairs that v1's V calls visible (sigmoid(z_v) >= 0.5), the case only S can fix;
      the share called off-screen by v1 and by v2.
    - on: true on-screen (AV) pairs, which S can only hurt; the share wrongly called off-screen by v1 and by v2.
    - S on its own (no threshold): ROC AUC of S between on-screen pairs and hiV off-screen pairs (and all
      off-screen pairs), and the mean P(in sync) on each."""
    y = truths(targets)
    on, off = y["a"] & y["v"], y["off"]
    hiv = off & (sigmoid(z_v) >= 0.5)
    o1 = offscreen_score(z_a, z_v) >= t_o_v1
    o2 = offscreen_score(z_a, z_v, z_s) >= t_o_v2
    ps = sigmoid(z_s)

    def share(x, m):
        return float(x[m].mean()) if m.any() else float("nan")

    return {
        "hiV_off_pairs": int(hiv.sum()), "hiV_off_called_v1": share(o1, hiv), "hiV_off_called_v2": share(o2, hiv),
        "on_pairs": int(on.sum()), "on_called_v1": share(o1, on), "on_called_v2": share(o2, on),
        "s_auc_real[hiV]": _auc(ps[on], ps[hiv]), "s_auc_real[off]": _auc(ps[on], ps[off]),
        "s_mean[on]": share(ps, on), "s_mean[off]": share(ps, off),
    }
