"""How Stage 1 is scored: mAP and F1 for audible (A), visible (V) and off-screen, in one self-contained file.

Needs only numpy, pandas and scikit-learn. It computes exactly what the repo reports
(src/v2a_offscreen/eval/metrics.py; tests/test_metrics_standalone.py checks they agree).

    python stage1_metrics_standalone.py val_logits.npz \
        --labels vggsounder+background-music.csv --classes classes.csv

Inputs
------
- Logits per (clip, class), arrays of shape (N clips, 309 classes):
    z_a    audible: "can class k be heard?"
    z_v    visible: "can class k be seen?"
    z_off  optional, from a model with a learned off-screen head
- The answer key (VGGSounder v1.0): one row per (clip, label) with a `modality` of A, AV or V.
    A   heard, not seen -> A=1, V=0   (this is an OFF-SCREEN sound)
    AV  heard and seen  -> A=1, V=1
    V   seen, silent    -> A=0, V=1
    a class not listed for the clip -> A=0, V=0

The off-screen score
--------------------
    O = sigmoid(z_a) * (1 - sigmoid(z_v))      "heard" and "not seen"
    O = sigmoid(z_off)                         if the model has a learned off-screen head
A (clip, class) pair is off-screen in the answer key when A=1 and V=0.

mAP (no threshold)
------------------
For each class, rank all clips by the score (z_a for A, z_v for V, O for off-screen) and compute average precision
(sklearn's average_precision_score) against that class's 0/1 labels. Classes with no positive clip are skipped.
mAP = the mean over the remaining classes. (On val, 176 of the 309 classes have an off-screen clip.)

F1, precision, recall (one threshold)
-------------------------------------
A pair is called off-screen when O >= t_o. There is ONE threshold for all 309 classes, with no per-class
calibration. t_o is the cut with the best F1, searched over every cut point between two distinct scores on val. Then,
counted over ALL (clip, class) pairs at once (not averaged per clip or per class):
    precision = correct / (correct + false alarms)
    recall    = correct / (correct + missed)
    F1        = 2 * precision * recall / (precision + recall)
A and V get the same treatment with their own thresholds t_a on z_a and t_v on z_v (diagnostics).

Because the thresholds are tuned on val and then scored on val, val F1 is a little optimistic. On test, the val
thresholds are applied unchanged. Pair accuracy is ~0.99 for any model (under 1% of pairs are positive), so it is not
used to compare models.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score


def sigmoid(z: np.ndarray) -> np.ndarray:
    return np.exp(-np.logaddexp(0.0, -np.asarray(z, dtype=np.float64)))  # stable for large |z|


def offscreen_score(z_a: np.ndarray, z_v: np.ndarray, z_off: np.ndarray | None = None) -> np.ndarray:
    """O per (clip, class): sigmoid(z_off) with a learned head, else sigmoid(z_a) * (1 - sigmoid(z_v))."""
    if z_off is not None:
        return sigmoid(z_off)
    return sigmoid(z_a) * (1 - sigmoid(z_v))


def mean_ap(y: np.ndarray, score: np.ndarray) -> float:
    """(N, C) 0/1 labels and scores -> mean over classes (with at least one positive) of the per-class AP."""
    aps = [average_precision_score(y[:, c], score[:, c]) for c in range(y.shape[1]) if y[:, c].any()]
    return float(np.mean(aps))


def best_f1_threshold(score: np.ndarray, y: np.ndarray) -> float:
    """The one threshold t on `score` (over all pairs) that gives the best F1 for `score >= t`.

    Sort all pairs from the highest score down. Cutting after the i-th distinct value calls everything above the
    cut positive, so its F1 follows from cumulative counts. The threshold is placed halfway to the next lower score."""
    s, y = np.ravel(score).astype(np.float64), np.ravel(y).astype(bool)
    order = np.argsort(-s, kind="stable")
    s, y = s[order], y[order]
    cut = np.r_[s[:-1] > s[1:], True]                    # only between distinct values
    correct = np.cumsum(y)[cut]                          # true positives above each cut
    called = np.arange(1, len(s) + 1)[cut]               # pairs called positive above each cut
    f1 = 2 * correct / (called + max(int(y.sum()), 1))   # = 2 P R / (P + R)
    below = np.r_[s[1:], s[-1] - 1.0][cut]
    i = int(np.argmax(f1))
    return float((s[cut][i] + below[i]) / 2)


def pair_scores(called: np.ndarray, true: np.ndarray) -> dict[str, float]:
    """Precision, recall, F1 and accuracy of 0/1 calls, counted over all (clip, class) pairs."""
    called, true = np.ravel(called).astype(bool), np.ravel(true).astype(bool)
    correct = int((called & true).sum())
    precision = correct / max(int(called.sum()), 1)
    recall = correct / max(int(true.sum()), 1)
    return {"precision": precision, "recall": recall,
            "f1": 2 * precision * recall / max(precision + recall, 1e-12), "acc": float((called == true).mean()),
            "correct": correct, "false_alarm": int((called & ~true).sum()), "missed": int((~called & true).sum())}


def stage1_metrics(z_a: np.ndarray, z_v: np.ndarray, targets: np.ndarray, z_off: np.ndarray | None = None,
                   thresholds: tuple[float, float, float] | None = None) -> dict[str, float]:
    """Every Stage 1 number. targets: (N, C, 2) holding (A, V) in {0, 1}. thresholds: (t_a, t_v, t_o), or None to
    tune each on these clips (what is done on val)."""
    heard, seen = targets[..., 0] > 0.5, targets[..., 1] > 0.5
    off = heard & ~seen
    o = offscreen_score(z_a, z_v, z_off)
    if thresholds is None:
        thresholds = (best_f1_threshold(z_a, heard), best_f1_threshold(z_v, seen), best_f1_threshold(o, off))
    t_a, t_v, t_o = thresholds
    m = {"t_a": t_a, "t_v": t_v, "t_o": t_o,
         "map_a": mean_ap(heard, z_a), "map_v": mean_ap(seen, z_v), "map_off": mean_ap(off, o)}
    for name, called, true in (("a", z_a >= t_a, heard), ("v", z_v >= t_v, seen), ("off", o >= t_o, off)):
        m.update({f"{k}_{name}": v for k, v in pair_scores(called, true).items()})
    return m


def answer_key(labels_csv: str, classes_csv: str, clips: list[str]) -> tuple[np.ndarray, list[str]]:
    """VGGSounder's label CSV (video_id, label, modality, ...) and classes.csv (index, mid, display_name) ->
    targets (N, 309, 2) holding (A, V) for the given clips, and the class names in model order."""
    classes = pd.read_csv(classes_csv).sort_values("index")["display_name"].tolist()
    index = {c: i for i, c in enumerate(classes)}
    row = {c: i for i, c in enumerate(clips)}
    targets = np.zeros((len(clips), len(classes), 2), dtype=np.float32)
    labels = pd.read_csv(labels_csv)
    for clip, label, modality in zip(labels["video_id"], labels["label"], labels["modality"]):
        if clip in row:
            targets[row[clip], index[label], 0] = float("A" in modality)
            targets[row[clip], index[label], 1] = float("V" in modality)
    return targets, classes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("logits", help="an .npz with clips, z_a, z_v (and z_off for a learned head)")
    parser.add_argument("--labels", required=True, help="vggsounder+background-music.csv")
    parser.add_argument("--classes", required=True, help="classes.csv")
    args = parser.parse_args()
    with np.load(args.logits) as f:
        clips = [str(c) for c in f["clips"]]
        z_a, z_v = f["z_a"].astype(np.float64), f["z_v"].astype(np.float64)
        z_off = f["z_off"].astype(np.float64) if "z_off" in f.files else None
    targets, _ = answer_key(args.labels, args.classes, clips)
    m = stage1_metrics(z_a, z_v, targets, z_off)
    print(f"{len(clips)} clips x {targets.shape[1]} classes · off-screen score: "
          f"{'sigmoid(z_off)' if z_off is not None else 'sigmoid(z_a) * (1 - sigmoid(z_v))'}")
    print(f"mAP   A {m['map_a']:.3f} · V {m['map_v']:.3f} · off {m['map_off']:.3f}")
    for h, t in (("off", "t_o"), ("a", "t_a"), ("v", "t_v")):
        print(f"{h:>3s} at {t} = {m[t]:.4g}: precision {m['precision_' + h]:.3f} · recall {m['recall_' + h]:.3f} · "
              f"F1 {m['f1_' + h]:.3f}  (correct {m['correct_' + h]}, false alarms {m['false_alarm_' + h]}, "
              f"missed {m['missed_' + h]})")


if __name__ == "__main__":
    main()
