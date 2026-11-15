"""Self-made sync answers (Section 5): matching (S=1), shifted (S=0), swapped (S=0).

Operates on audio feature rows (T, D) from the audio encoder, 25 rows per second.
Continuous classes (wind, music, ...) use swapped examples only.
"""
import random

import numpy as np

MATCHING, SHIFTED, SWAPPED = "matching", "shifted", "swapped"


def shift_audio(audio_rows: np.ndarray, shift_rows: int) -> np.ndarray:
    """Circularly slide audio in time so picture and sound no longer line up."""
    return np.roll(audio_rows, shift_rows, axis=0)


def make_sync_example(
    audio_rows: np.ndarray,
    other_same_class_audio: np.ndarray | None,
    rows_per_second: int,
    shift_seconds: tuple[float, float],
    probs: tuple[float, float, float],
    is_continuous: bool,
    rng: random.Random,
) -> tuple[np.ndarray, float, str]:
    """Return (audio_rows, sync_target, example_type)."""
    p_match, p_shift, p_swap = probs
    if is_continuous:  # time-shifting teaches nothing for continuous sounds
        p_shift = 0.0
    if other_same_class_audio is None:
        p_swap = 0.0
    kind = rng.choices([MATCHING, SHIFTED, SWAPPED], weights=[p_match, p_shift, p_swap])[0]

    if kind == SHIFTED:
        seconds = rng.uniform(*shift_seconds) * rng.choice([-1, 1])
        return shift_audio(audio_rows, int(round(seconds * rows_per_second))), 0.0, kind
    if kind == SWAPPED:
        return other_same_class_audio, 0.0, kind
    return audio_rows, 1.0, kind
