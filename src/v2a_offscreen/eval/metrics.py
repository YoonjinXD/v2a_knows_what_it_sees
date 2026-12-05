"""Stage 1 metrics (Section 8, Test-A/V). Used on val during development; on test only at the very end.

Inputs are per (clip, class) pairs: probabilities prob_a / prob_v of shape (N, C) and the VGGSounder answer
key targets (N, C, 2) holding (A, V). A pair is
    off-screen  if A=1 and V=0   (modality code "A")
    on-screen   if A=1 and V=1   (modality code "AV")

Reported:
  map_a / map_v              macro AP over classes with at least one positive (how well each head ranks)
  offscreen_ap               all pairs, positives = off-screen, score = A * (1 - V)   <- the task metric
  offscreen_ap_given_audible pairs with A=1 only, positives = off-screen, score = 1 - V (the V head's job)
  clip_offscreen_ap          clips, positive = has any off-screen sound, score = max over classes of A*(1-V)
  the same offscreen_ap on clip slices (voice-over, background music, static image, none of these)
  best_f1                    the decision rule's best operating point on these pairs (thresholds reported)
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

from v2a_offscreen.inference.decision import ABSENT_CODE, OFF_CODE, ON_CODE, UNCERTAIN_CODE, Thresholds, decide_array


def per_class_ap(y: np.ndarray, s: np.ndarray) -> np.ndarray:
    """(N, C) binary targets and scores -> (C,) AP, NaN for classes without positives."""
    out = np.full(y.shape[1], np.nan)
    for c in range(y.shape[1]):
        if y[:, c].any():
            out[c] = average_precision_score(y[:, c], s[:, c])
    return out


def _ap(y: np.ndarray, s: np.ndarray) -> float:
    y, s = y.ravel(), s.ravel()
    return float(average_precision_score(y, s)) if 0 < y.sum() < len(y) else float("nan")


def _auc(y: np.ndarray, s: np.ndarray) -> float:
    y, s = y.ravel(), s.ravel()
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else float("nan")


def offscreen_targets(targets: np.ndarray) -> np.ndarray:
    audible, visible = np.moveaxis(targets.astype(bool), -1, 0)
    return audible & ~visible


def validation_threshold(scores: np.ndarray, targets: np.ndarray) -> float:
    truth = offscreen_targets(targets).ravel()
    if not truth.any() or truth.all():
        raise ValueError("Threshold selection requires both positive and negative validation pairs.")
    precision, recall, thresholds = precision_recall_curve(truth, scores.ravel())
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    return float(thresholds[np.flatnonzero(f1 == f1.max())[-1]])


def summarize_offscreen(
    p_a: np.ndarray,
    p_v: np.ndarray,
    targets: np.ndarray,
    threshold: float,
    *,
    score: np.ndarray | None = None,
) -> dict:
    score = p_a * (1 - p_v) if score is None else score
    truth = offscreen_targets(targets)
    predicted = score >= threshold
    tp = int((predicted & truth).sum())
    positives, calls = int(truth.sum()), int(predicted.sum())
    return {
        "clips": len(targets),
        "offscreen_pairs": positives,
        "map_a": float(np.nanmean(per_class_ap(targets[..., 0], p_a))),
        "map_v": float(np.nanmean(per_class_ap(targets[..., 1], p_v))),
        "offscreen_ap": float(average_precision_score(truth.ravel(), score.ravel())),
        "map_off": float(np.nanmean(per_class_ap(truth, score))),
        "precision_off": tp / max(calls, 1),
        "recall_off": tp / max(positives, 1),
        "f1_off": 2 * tp / max(calls + positives, 1),
    }


def stage1_metrics(
    prob_a: np.ndarray,
    prob_v: np.ndarray,
    targets: np.ndarray,
    slices: dict[str, np.ndarray] | None = None,
    grid_a: np.ndarray | None = None,
    grid_v: np.ndarray | None = None,
) -> dict[str, float]:
    """grid_a / grid_v: thresholds searched for best_f1 (default 0.05 ... 0.95, which suits probabilities)."""
    a_true, v_true = targets[..., 0] > 0.5, targets[..., 1] > 0.5
    off = a_true & ~v_true
    off_score = prob_a * (1 - prob_v)
    m = {
        "map_a": float(np.nanmean(per_class_ap(a_true, prob_a))),
        "map_v": float(np.nanmean(per_class_ap(v_true, prob_v))),
        "micro_ap_a": _ap(a_true, prob_a),
        "micro_ap_v": _ap(v_true, prob_v),
        "offscreen_ap": _ap(off, off_score),
        "offscreen_auc": _auc(off, off_score),
        "offscreen_ap_given_audible": _ap(off[a_true], 1 - prob_v[a_true]),
        "offscreen_auc_given_audible": _auc(off[a_true], 1 - prob_v[a_true]),
        "clip_offscreen_ap": _ap(off.any(1), off_score.max(1)),
        "offscreen_pairs": int(off.sum()),
        "audible_pairs": int(a_true.sum()),
        "clips": int(len(targets)),
    }
    for name, mask in (slices or {}).items():
        if mask.any():
            m[f"offscreen_ap[{name}]"] = _ap(off[mask], off_score[mask])
    best = best_operating_point(prob_a, prob_v, targets, grid_a, grid_v)
    m.update({f"best_f1_{k}": v for k, v in best.items()})
    return m


def decision_outcome(prob_a: np.ndarray, prob_v: np.ndarray, targets: np.ndarray, t: Thresholds) -> dict[str, float]:
    """Apply the decision rule to every pair and score its off-screen calls against the answer key."""
    codes = decide_array(prob_a, prob_v, None, t)
    off_true = (targets[..., 0] > 0.5) & (targets[..., 1] < 0.5)
    called = codes == OFF_CODE
    tp = int((called & off_true).sum())
    precision = tp / max(int(called.sum()), 1)
    recall = tp / max(int(off_true.sum()), 1)
    return {
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / max(precision + recall, 1e-12),
        "clip_skip_rate": float((codes == UNCERTAIN_CODE).any(1).mean()),
        "on_screen_calls": int((codes == ON_CODE).sum()),
        "absent_calls": int((codes == ABSENT_CODE).sum()),
    }


def offscreen_sweep(
    prob_a: np.ndarray, prob_v: np.ndarray, targets: np.ndarray, grid_a: np.ndarray, grid_v: np.ndarray
) -> dict[str, np.ndarray]:
    """Off-screen calls for every pair of hard thresholds (no uncertain band), all at once.

    A pair is called off-screen when A >= grid_a[i] and V < grid_v[j], which is what the decision rule does
    with audible_high = audible_low = grid_a[i] and visible_high = visible_low = grid_v[j]. Returns
    (len(grid_a), len(grid_v)) arrays: called, tp, precision, recall, f1 (same conventions as decision_outcome).
    """
    grid_a, grid_v = np.sort(np.asarray(grid_a, float)), np.sort(np.asarray(grid_v, float))
    off_true = ((targets[..., 0] > 0.5) & (targets[..., 1] < 0.5)).ravel()
    # ia = number of A thresholds the pair clears; iv = number of V thresholds at or below its V.
    ia = np.searchsorted(grid_a, np.ravel(prob_a), side="right")
    iv = np.searchsorted(grid_v, np.ravel(prob_v), side="right")
    na, nv = len(grid_a) + 1, len(grid_v) + 1
    counts = np.bincount(ia * nv + iv, minlength=na * nv).reshape(na, nv)
    hits = np.bincount(ia * nv + iv, weights=off_true, minlength=na * nv).reshape(na, nv)

    def cum(x: np.ndarray) -> np.ndarray:
        # pairs with ia >= i + 1 (A >= grid_a[i]) and iv <= j (V < grid_v[j])
        above = np.cumsum(x[::-1], axis=0)[::-1][1:]
        return np.cumsum(above, axis=1)[:, :-1]

    called, tp = cum(counts), cum(hits)
    precision = tp / np.maximum(called, 1)
    recall = tp / max(int(off_true.sum()), 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return {"grid_a": grid_a, "grid_v": grid_v, "called": called, "tp": tp, "precision": precision,
            "recall": recall, "f1": f1}


def best_operating_point(
    prob_a: np.ndarray,
    prob_v: np.ndarray,
    targets: np.ndarray,
    grid: np.ndarray | None = None,
    grid_v: np.ndarray | None = None,
) -> dict[str, float]:
    """Best F1 of off-screen calls over hard thresholds (no uncertain band), with the thresholds used.

    grid: A thresholds (and V thresholds unless grid_v is given). Ties go to the lowest A, then V threshold."""
    grid = np.linspace(0.05, 0.95, 19) if grid is None else grid
    s = offscreen_sweep(prob_a, prob_v, targets, grid, grid if grid_v is None else grid_v)
    i, j = np.unravel_index(int(np.argmax(s["f1"])), s["f1"].shape)
    return {"f1": float(s["f1"][i, j]), "precision": float(s["precision"][i, j]),
            "recall": float(s["recall"][i, j]), "audible_threshold": float(s["grid_a"][i]),
            "visible_threshold": float(s["grid_v"][j])}
