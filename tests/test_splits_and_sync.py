import random
from collections import Counter

import numpy as np
import pandas as pd

from v2a_offscreen.data.splits import stratified_group_split
from v2a_offscreen.data.sync_examples import SHIFTED, make_sync_example
from v2a_offscreen.data.vggsounder import build_av_targets


def _toy(n_clips=600, n_classes=30, seed=0):
    rng = random.Random(seed)
    clip_labels, group_of = {}, {}
    for i in range(n_clips):
        clip = f"c{i:04d}"
        # Zipf-like class frequencies so some classes are rare
        k = rng.choice([1, 1, 2, 3])
        clip_labels[clip] = {f"class{min(int(rng.paretovariate(1.2)), n_classes - 1)}" for _ in range(k)}
        group_of[clip] = f"yt{i // 2 if i % 7 else i}"  # some videos hold two clips
    return clip_labels, group_of


def test_group_split_no_video_in_two_splits_and_sizes():
    clip_labels, group_of = _toy()
    fr = {"train": 0.85, "val": 0.05, "test": 0.10}
    s = stratified_group_split(clip_labels, group_of, fr, seed=0)
    groups = {k: {group_of[c] for c in v} for k, v in s.items()}
    assert not (groups["train"] & groups["test"]) and not (groups["val"] & groups["test"])
    assert not (groups["train"] & groups["val"])
    assert sorted(c for v in s.values() for c in v) == sorted(clip_labels)
    for k, f in fr.items():
        assert abs(len(s[k]) / len(clip_labels) - f) < 0.03


def test_group_split_reaches_rare_classes_and_is_deterministic():
    clip_labels, group_of = _toy()
    fr = {"train": 0.85, "val": 0.05, "test": 0.10}
    s = stratified_group_split(clip_labels, group_of, fr, seed=0)
    assert s == stratified_group_split(clip_labels, group_of, fr, seed=0)
    totals = Counter(l for ls in clip_labels.values() for l in ls)
    in_test = Counter(l for c in s["test"] for l in clip_labels[c])
    for label, n in totals.items():
        if n >= 10:
            assert in_test[label] >= 1, label


def test_av_targets_from_modality_codes():
    rows = pd.DataFrame({"label": ["goat bleating", "people laughing", "dog barking"], "modality": ["AV", "A", "V"]})
    t = build_av_targets(rows, ["dog barking", "goat bleating", "people laughing", "playing guitar"])
    assert t.tolist() == [[0, 1], [1, 1], [1, 0], [0, 0]]


def test_continuous_class_never_shifted():
    rows = np.random.randn(250, 8).astype(np.float32)
    rng = random.Random(0)
    for _ in range(200):
        _, _, kind = make_sync_example(rows, rows, 25, (2.0, 5.0), (0.5, 0.25, 0.25), True, rng)
        assert kind != SHIFTED
