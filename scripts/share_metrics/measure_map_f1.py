"""
Two ways to grade a model that says "yes" or "no" for many things at once: mAP and F1.

THE SETTING
-----------
We have N video clips and C sound classes ("dog barking", "man speaking", ...).
For every (clip, class) pair, the model gives a SCORE between 0 and 1:
how sure it is that the answer is "yes" for that pair.
We also have the true answer, the LABEL: True ("yes") or False ("no").

Both come as tables with one row per clip and one column per class:

    scores = [[0.9, 0.1],      labels = [[True,  False],     # clip 0
              [0.4, 0.8],                [False, True ],     # clip 1
              [0.7, 0.2]]                [True,  False]]     # clip 2
               ^class 0 ^class 1

TWO QUESTIONS, TWO METRICS
--------------------------
1. mAP: "Does the model put the right clips first?"
   It looks only at the ORDER of the scores, so no cut-off is needed.

2. F1: "When we turn scores into yes/no answers, how many are right?"
   That needs a cut-off, the THRESHOLD: a score at or above it means "yes".

Both go from 0 (worst) to 1 (perfect).

HOW TO USE
----------
    from measure_map_f1 import measure_map, measure_f1

    measure_map(scores, labels)                  # a number, e.g. 0.446
    measure_f1(scores, labels)                   # finds the best threshold, then grades
    measure_f1(scores, labels, threshold=0.24)   # grades with a threshold you give

Needs: numpy and scikit-learn (pip install numpy scikit-learn).
"""
import numpy as np
from sklearn.metrics import average_precision_score


def measure_map(scores, labels):
    """
    mAP = "mean Average Precision".

    Step 1, for ONE class: sort the clips from the highest score to the lowest.
            A good model puts the clips whose label is "yes" at the top.
            Average Precision (AP) turns that order into one number:
            1.0 when every "yes" clip comes before every "no" clip,
            lower when "no" clips get mixed in above them.

    Step 2: do that for every class, then take the average. That is mAP.
            A class with no "yes" clip at all is skipped (there is nothing to find).
    """
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=bool)

    ap_per_class = []
    number_of_classes = labels.shape[1]
    for c in range(number_of_classes):
        class_labels = labels[:, c]      # this class's yes/no for every clip
        class_scores = scores[:, c]      # this class's score for every clip
        if not class_labels.any():       # no "yes" clip for this class: skip it
            continue
        ap = average_precision_score(class_labels, class_scores)
        ap_per_class.append(ap)

    return float(np.mean(ap_per_class))


def measure_f1(scores, labels, threshold=None):
    """
    F1 = one number that balances two questions:

        precision: of everything the model called "yes", how much was really "yes"?
                   = correct / (correct + false alarms)
        recall:    of everything that is really "yes", how much did the model find?
                   = correct / (correct + missed)
        F1         = 2 * precision * recall / (precision + recall)

    Every (clip, class) pair is one answer, and they are all counted together.
    The SAME threshold is used for every class.

    threshold: the cut-off. If you don't give one, the function tries every
    possible cut-off and keeps the one with the best F1 (see find_best_threshold).
    We pick it this way on the validation set; on the test set we reuse that
    same number instead of searching again.

    Returns a dictionary with f1, precision, recall, the threshold used, and
    the three counts: correct, false_alarm and missed.
    """
    scores = np.asarray(scores, dtype=float).ravel()   # ravel = flatten: one long list of all pairs
    labels = np.asarray(labels, dtype=bool).ravel()

    if threshold is None:
        threshold = find_best_threshold(scores, labels)

    said_yes = scores >= threshold                        # the model's yes/no answer for each pair

    correct = int(np.sum(said_yes & labels))              # said "yes", and it is "yes"
    false_alarm = int(np.sum(said_yes & ~labels))         # said "yes", but it is "no"
    missed = int(np.sum(~said_yes & labels))              # said "no", but it is "yes"

    precision = correct / max(correct + false_alarm, 1)   # max(..., 1) avoids dividing by zero
    recall = correct / max(correct + missed, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)

    return {"f1": f1, "precision": precision, "recall": recall, "threshold": threshold,
            "correct": correct, "false_alarm": false_alarm, "missed": missed}


def find_best_threshold(scores, labels):
    """
    Try every useful threshold and return the one with the highest F1.

    The idea: sort all pairs from the highest score to the lowest. Putting the
    threshold just below the k-th score means "say yes to the top k pairs".
    So we walk down the list one score at a time and keep running counts:
        how many pairs we said "yes" to so far, and how many of them were right.
    From those two counts, F1 at each step is quick to compute.

    The threshold returned sits halfway between the chosen score and the next
    lower one, so that the same pairs are "yes" whichever side you round to.
    """
    scores = np.asarray(scores, dtype=float).ravel()
    labels = np.asarray(labels, dtype=bool).ravel()
    total_yes = max(int(labels.sum()), 1)

    order = np.argsort(-scores, kind="stable")   # positions of the pairs, highest score first
    scores, labels = scores[order], labels[order]

    # Only cut between two DIFFERENT scores (pairs with the same score must get the same answer).
    is_last_of_its_score = np.append(scores[:-1] > scores[1:], True)

    said_yes_so_far = np.arange(1, len(scores) + 1)[is_last_of_its_score]
    correct_so_far = np.cumsum(labels)[is_last_of_its_score]
    f1_at_each_cut = 2 * correct_so_far / (said_yes_so_far + total_yes)   # same as 2PR / (P + R)

    best = int(np.argmax(f1_at_each_cut))
    score_at_cut = scores[is_last_of_its_score][best]
    next_lower_score = np.append(scores[1:], scores[-1] - 1.0)[is_last_of_its_score][best]
    return float((score_at_cut + next_lower_score) / 2)


if __name__ == "__main__":
    # A tiny example you can run: python measure_map_f1.py
    scores = [[0.9, 0.1],
              [0.4, 0.8],
              [0.7, 0.2]]
    labels = [[True, False],
              [False, True],
              [True, False]]
    print("mAP:", measure_map(scores, labels))   # 1.0: in each class, the "yes" clips come first
    print("F1: ", measure_f1(scores, labels))    # 1.0: one threshold separates all yes from no
    # A stricter threshold misses the "yes" pair that scored 0.7: precision 1.0, recall 0.67, F1 0.8.
    print("F1 at threshold 0.75:", measure_f1(scores, labels, threshold=0.75))
