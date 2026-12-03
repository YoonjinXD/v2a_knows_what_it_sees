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

Reported (`stage1_metrics`):
  map_a / map_v / map_off   mean over classes of the per-class AP (classes with at least one positive).
                            Needs no threshold. Off-screen score: O (the same score t_o cuts).
  acc_* / precision_* / recall_* / f1_*
                            over all (clip, class) pairs, for off (O >= t_o) and, as diagnostics, a (z_a >= t_a)
                            and v (z_v >= t_v).
  clip_acc_off              share of clips whose predicted off-screen classes are exactly the true ones (a
                            clip with no off-screen sound counts as right if nothing is predicted).
  f1_off[slice], clip_acc_off[slice]
                            the same on clip slices (voice-over, background music, static image, none of these).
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


def predictions(z_a: np.ndarray, z_v: np.ndarray, t_a: float, t_v: float, t_o: float) -> dict[str, np.ndarray]:
    """0/1 calls per (clip, class): audible (z_a >= t_a), visible (z_v >= t_v) and off-screen (O >= t_o)."""
    return {"a": np.asarray(z_a) >= t_a, "v": np.asarray(z_v) >= t_v, "off": offscreen_score(z_a, z_v) >= t_o}


def truths(targets: np.ndarray) -> dict[str, np.ndarray]:
    a, v = targets[..., 0] > 0.5, targets[..., 1] > 0.5
    return {"a": a, "v": v, "off": a & ~v}


def offscreen_score(z_a: np.ndarray, z_v: np.ndarray) -> np.ndarray:
    """O = P(audible) * P(not visible), the score both mAP off and the off-screen threshold t_o use."""
    return sigmoid(z_a) * (1 - sigmoid(z_v))


def stage1_metrics(
    z_a: np.ndarray,
    z_v: np.ndarray,
    targets: np.ndarray,
    t_a: float,
    t_v: float,
    t_o: float,
    slices: dict[str, np.ndarray] | None = None,
) -> dict[str, float]:
    """Every metric of the module docstring at the given thresholds (t_a, t_v: logits; t_o: on O)."""
    y = truths(targets)
    p = predictions(z_a, z_v, t_a, t_v, t_o)
    m: dict[str, float] = {
        "t_a": float(t_a), "t_v": float(t_v), "t_o": float(t_o),
        "map_a": float(np.nanmean(per_class_ap(y["a"], z_a))),
        "map_v": float(np.nanmean(per_class_ap(y["v"], z_v))),
        "map_off": float(np.nanmean(per_class_ap(y["off"], offscreen_score(z_a, z_v)))),
    }
    for h in HEADS:
        m.update({f"{k}_{h}": v for k, v in binary_scores(p[h], y[h]).items()})
    m["clip_acc_off"] = float((p["off"] == y["off"]).all(1).mean())
    m.update(clips=len(targets), audible_pairs=int(y["a"].sum()), visible_pairs=int(y["v"].sum()),
             offscreen_pairs=int(y["off"].sum()), predicted_offscreen_pairs=int(p["off"].sum()))
    for name, mask in (slices or {}).items():
        if mask.any():
            m[f"f1_off[{name}]"] = binary_scores(p["off"][mask], y["off"][mask])["f1"]
            m[f"clip_acc_off[{name}]"] = float((p["off"][mask] == y["off"][mask]).all(1).mean())
    return m


def evaluate(
    z_a: np.ndarray,
    z_v: np.ndarray,
    targets: np.ndarray,
    slices: dict[str, np.ndarray] | None = None,
    thresholds: tuple[float, float, float] | None = None,
) -> dict[str, float]:
    """stage1_metrics at `thresholds` (t_a, t_v, t_o), or at the thresholds tuned on these same clips (val) if
    None."""
    if thresholds is None:
        y = truths(targets)
        thresholds = (tune_threshold(z_a, y["a"]), tune_threshold(z_v, y["v"]),
                      tune_threshold(offscreen_score(z_a, z_v), y["off"]))
    return stage1_metrics(z_a, z_v, targets, *thresholds, slices=slices)
