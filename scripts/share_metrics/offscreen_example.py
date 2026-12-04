"""
How our project uses mAP and F1 to grade OFF-SCREEN sound detection.

WHAT "OFF-SCREEN" MEANS
-----------------------
A sound is off-screen when you can HEAR it but cannot SEE what makes it.
Example: a narrator talking over wildfire footage. You hear a woman speaking,
but no woman is in the picture.

THE ANSWER KEY
--------------
For each (clip, class) pair, the labels tell us two things:
    heard: can this sound be heard in the clip?   (True / False)
    seen:  can its source be seen in the clip?    (True / False)
The pair is off-screen when heard is True AND seen is False.

THE MODEL'S SCORE
-----------------
Our model gives two numbers per pair: how sure it is that the sound is heard,
and how sure it is that its source is seen (both between 0 and 1). Then:

    off-screen score = (sure it is heard) x (sure it is NOT seen)
                     = p_heard * (1 - p_seen)

A newer version of the model ("learned off-screen head") gives the
off-screen score directly; then just use that score as it is.

GRADING
-------
Feed the off-screen scores and the off-screen labels to measure_map and
measure_f1 from measure_map_f1.py. Nothing else changes.

Run this file to see it on a tiny made-up example: python offscreen_example.py
"""
import numpy as np
from measure_map_f1 import measure_f1, measure_map


def offscreen_label(heard, seen):
    """True where the sound is heard but its source is not seen."""
    heard = np.asarray(heard, dtype=bool)
    seen = np.asarray(seen, dtype=bool)
    return heard & ~seen


def offscreen_score(p_heard, p_seen):
    """The model's off-screen score: sure it is heard, times sure it is not seen."""
    p_heard = np.asarray(p_heard, dtype=float)
    p_seen = np.asarray(p_seen, dtype=float)
    return p_heard * (1 - p_seen)


if __name__ == "__main__":
    # 3 clips x 3 classes: "woman speaking", "fire crackling", "dog barking"
    #
    # The answer key
    heard = [[True,  True,  False],     # clip 0: narrator (heard, not seen) + fire (heard and seen)
             [False, False, True ],     # clip 1: a dog barking on screen
             [True,  False, True ]]     # clip 2: a woman talking behind the camera + a dog on screen
    seen = [[False, True,  False],
            [False, False, True ],
            [False, False, True ]]

    # The model's probabilities (made up for this example)
    p_heard = [[0.90, 0.60, 0.05],
               [0.10, 0.05, 0.95],
               [0.40, 0.10, 0.90]]
    p_seen = [[0.05, 0.80, 0.02],
              [0.01, 0.02, 0.90],
              [0.10, 0.01, 0.85]]

    label = offscreen_label(heard, seen)        # off-screen pairs: clip 0 and clip 2, "woman speaking"
    score = offscreen_score(p_heard, p_seen)

    print("off-screen labels:\n", label)
    print("off-screen scores:\n", score.round(3))
    print()
    print("mAP off:", round(measure_map(score, label), 3))
    result = measure_f1(score, label)
    print(f"F1 off: {result['f1']:.3f}  (precision {result['precision']:.3f}, recall {result['recall']:.3f}, "
          f"threshold {result['threshold']:.3f})")
    print(f"        correct {result['correct']}, false alarms {result['false_alarm']}, missed {result['missed']}")
