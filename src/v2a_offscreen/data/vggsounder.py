"""Build the A / V answer key from VGGSounder labels (Section 5).

For each clip: a class marked audible -> A=1, marked visible -> V=1.
Classes not marked for the clip get A=0, V=0.
"""
import numpy as np


def build_av_targets(
    clip_labels: list[tuple[str, bool, bool]], class_names: list[str]
) -> np.ndarray:
    """clip_labels: [(class_name, audible, visible), ...] -> array (num_classes, 2) for (A, V)."""
    index = {name: i for i, name in enumerate(class_names)}
    targets = np.zeros((len(class_names), 2), dtype=np.float32)
    for name, audible, visible in clip_labels:
        i = index[name]
        targets[i, 0] = float(audible)
        targets[i, 1] = float(visible)
    return targets
