"""Off-screen mAP and F1, exactly as Stage 1 reports them. Needs numpy and scikit-learn.

    from stage1_metrics_standalone import offscreen_score, offscreen_label, measure_map_off, measure_f1_off

    score = offscreen_score(z_a, z_v)            # (N clips, C classes); or sigmoid(z_off) for a learned head
    label = offscreen_label(a_label, v_label)    # (N, C) bool: heard (A=1) and not seen (V=0)
    measure_map_off(score, label)                # -> 0.446
    measure_f1_off(score, label)                 # -> {"f1": 0.457, "precision": 0.440, "recall": 0.475, ...}

On test, pass the threshold tuned on val: measure_f1_off(test_score, test_label, threshold=val_result["threshold"]).
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score


def offscreen_score(z_a: np.ndarray, z_v: np.ndarray) -> np.ndarray:
    """O = sigmoid(z_a) * (1 - sigmoid(z_v)): "heard" times "not seen", per (clip, class)."""
    sigmoid = lambda z: np.exp(-np.logaddexp(0.0, -np.asarray(z, dtype=np.float64)))  # no overflow
    return sigmoid(z_a) * (1 - sigmoid(z_v))


def offscreen_label(a_label: np.ndarray, v_label: np.ndarray) -> np.ndarray:
    """A (clip, class) pair is off-screen when it is audible (A=1) and not visible (V=0)."""
    return (np.asarray(a_label) > 0.5) & (np.asarray(v_label) < 0.5)


def measure_map_off(score: np.ndarray, label: np.ndarray) -> float:
    """mAP off: for each class, rank the clips by score and take the average precision; then average over the
    classes that have at least one off-screen clip. No threshold."""
    label = np.asarray(label, dtype=bool)
    aps = [average_precision_score(label[:, c], score[:, c]) for c in range(label.shape[1]) if label[:, c].any()]
    return float(np.mean(aps))


def measure_f1_off(score: np.ndarray, label: np.ndarray, threshold: float | None = None) -> dict:
    """F1 off: call a pair off-screen when score >= threshold, ONE threshold for all classes, and count over all
    (clip, class) pairs at once. threshold=None picks the one with the best F1 on these pairs (done on val)."""
    s, y = np.ravel(score).astype(np.float64), np.ravel(label).astype(bool)
    if threshold is None:  # try every cut between two distinct scores, keep the best F1
        order = np.argsort(-s, kind="stable")
        ss, yy = s[order], y[order]
        cut = np.r_[ss[:-1] > ss[1:], True]
        f1 = 2 * np.cumsum(yy)[cut] / (np.arange(1, len(ss) + 1)[cut] + max(int(y.sum()), 1))
        i = int(np.argmax(f1))
        threshold = float((ss[cut][i] + np.r_[ss[1:], ss[-1] - 1.0][cut][i]) / 2)  # halfway to the next score
    called = s >= threshold
    correct = int((called & y).sum())
    precision = correct / max(int(called.sum()), 1)
    recall = correct / max(int(y.sum()), 1)
    return {"f1": 2 * precision * recall / max(precision + recall, 1e-12), "precision": precision, "recall": recall,
            "threshold": threshold, "correct": correct, "false_alarm": int(called.sum()) - correct,
            "missed": int(y.sum()) - correct}
