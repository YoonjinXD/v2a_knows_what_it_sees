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
from sklearn.metrics import average_precision_score, roc_auc_score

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


def stage1_metrics(
    prob_a: np.ndarray,
    prob_v: np.ndarray,
    targets: np.ndarray,
    slices: dict[str, np.ndarray] | None = None,
) -> dict[str, float]:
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
    m.update({f"best_f1_{k}": v for k, v in best_operating_point(prob_a, prob_v, targets).items()})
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


def best_operating_point(
    prob_a: np.ndarray, prob_v: np.ndarray, targets: np.ndarray, grid: np.ndarray | None = None
) -> dict[str, float]:
    """Best F1 of off-screen calls over hard thresholds (no uncertain band), with the thresholds used."""
    grid = np.linspace(0.05, 0.95, 19) if grid is None else grid
    best = {"f1": -1.0}
    for a in grid:
        for v in grid:
            r = decision_outcome(prob_a, prob_v, targets, Thresholds(a, a, v, v))
            if r["f1"] > best["f1"]:
                best = {"f1": r["f1"], "precision": r["precision"], "recall": r["recall"],
                        "audible_threshold": float(a), "visible_threshold": float(v)}
    return best
