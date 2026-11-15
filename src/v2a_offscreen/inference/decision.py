"""Decision rule (Section 6).

Off-screen if A is high and (V is low or S is low).
Middle values -> "uncertain"; by default the whole clip is skipped rather than guessed.
"""
from dataclasses import dataclass

ON, OFF, ABSENT, UNCERTAIN = "on_screen", "off_screen", "absent", "uncertain"


@dataclass
class Thresholds:
    audible_high: float = 0.7
    audible_low: float = 0.3
    visible_high: float = 0.7
    visible_low: float = 0.3
    sync_high: float = 0.7
    sync_low: float = 0.3


def decide(a: float, v: float, s: float | None, t: Thresholds = Thresholds()) -> str:
    """Classify one (class, clip) pair. Pass s=None for v1 (no sync head)."""
    if a < t.audible_low:
        return ABSENT
    if a < t.audible_high:
        return UNCERTAIN
    if v < t.visible_low or (s is not None and s < t.sync_low):
        return OFF
    if v >= t.visible_high and (s is None or s >= t.sync_high):
        return ON
    return UNCERTAIN


def decide_clip(
    probs: list[tuple[float, float, float | None]],
    class_names: list[str],
    t: Thresholds = Thresholds(),
    skip_if_any_uncertain: bool = True,
) -> dict:
    """probs: one (A, V, S) per class. Returns {'skip': bool, 'off_screen': [...], 'uncertain': [...]}."""
    decisions = [decide(a, v, s, t) for a, v, s in probs]
    off = [n for n, d in zip(class_names, decisions) if d == OFF]
    unsure = [n for n, d in zip(class_names, decisions) if d == UNCERTAIN]
    return {"skip": skip_if_any_uncertain and bool(unsure), "off_screen": off, "uncertain": unsure}
