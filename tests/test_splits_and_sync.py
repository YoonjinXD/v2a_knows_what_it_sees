import random

import numpy as np

from v2a_offscreen.data.splits import split_by_video
from v2a_offscreen.data.sync_examples import SHIFTED, make_sync_example


def test_no_video_in_two_splits():
    clips = [f"c{i}" for i in range(100)]
    video_of = {c: f"v{i // 3}" for i, c in enumerate(clips)}
    s = split_by_video(clips, video_of, test_size=20, val_fraction=0.1)
    vids = {k: {video_of[c] for c in v} for k, v in s.items()}
    assert not (vids["train"] & vids["test"]) and not (vids["val"] & vids["test"])
    assert sum(len(v) for v in s.values()) == len(clips)


def test_continuous_class_never_shifted():
    rows = np.random.randn(250, 8).astype(np.float32)
    rng = random.Random(0)
    for _ in range(200):
        _, _, kind = make_sync_example(rows, rows, 25, (2.0, 5.0), (0.5, 0.25, 0.25), True, rng)
        assert kind != SHIFTED
