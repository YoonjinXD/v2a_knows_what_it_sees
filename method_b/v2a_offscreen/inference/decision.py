"""Decision rule (Section 6, simplified): one threshold on the off-screen score, the same for every class.

    O = sigmoid(z_a) * (1 - sigmoid(z_v))            (phase 4: (1 - sigmoid(z_v) * sigmoid(z_s)), see below)
    off-screen  if O >= t_o
    on-screen   if not off-screen and z_a >= t_a
    absent      otherwise

t_o is tuned on val by best off-screen F1 (eval/metrics.py: tune_threshold). t_a (best A F1) only splits the
pairs that are not off-screen into on-screen and absent. Inputs are logits. There is no "uncertain" band: every
pair gets a call.

With the sync head (phase 4), a sound counts as "seen" only if it is visible AND in sync, so the score becomes
O = sigmoid(z_a) * (1 - sigmoid(z_v) * sigmoid(z_s)), still with one threshold. A v1 run with the learned
off-screen head (round 4) uses O = sigmoid(z_off) instead.
"""
from __future__ import annotations

import numpy as np

from v2a_offscreen.eval.metrics import offscreen_score

ON, OFF, ABSENT = "on_screen", "off_screen", "absent"
ON_CODE, OFF_CODE, ABSENT_CODE = 0, 1, 2
NAMES = {ON_CODE: ON, OFF_CODE: OFF, ABSENT_CODE: ABSENT}


def score(z_a, z_v, z_s=None, z_off=None) -> np.ndarray:
    """The off-screen score O for logits of the same shape (or scalars): eval/metrics.py's offscreen_score."""
    return offscreen_score(np.asarray(z_a, dtype=np.float64), np.asarray(z_v, dtype=np.float64), z_s, z_off)


def decide(z_a, z_v, t_o: float, t_a: float, z_s=None, z_off=None) -> np.ndarray:
    """Decision codes (ON_CODE / OFF_CODE / ABSENT_CODE) for logit arrays of the same shape (or scalars)."""
    z_a = np.asarray(z_a, dtype=np.float64)
    codes = np.where(z_a >= t_a, ON_CODE, ABSENT_CODE).astype(np.int8)
    codes[np.asarray(score(z_a, z_v, z_s, z_off) >= t_o)] = OFF_CODE
    return codes


def offscreen_classes(z_a, z_v, class_names: list[str], t_o: float, z_off=None) -> list[str]:
    """The classes one clip's (C,) logits call off-screen."""
    off = score(z_a, z_v, z_off=z_off) >= t_o
    return [n for n, c in zip(class_names, off) if c]
