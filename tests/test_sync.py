"""Sync examples (data/sync.py): windows, kinds, labels and masks, the fixed val set, the stationarity score."""
import numpy as np
import torch

from v2a_offscreen.data.sync import (
    AUDIO_RATE,
    GRID,
    MATCHING,
    SAME_VIDEO,
    SHIFTED,
    SWAPPED,
    SyncPool,
    SyncSampler,
    audio_stationarity,
    frames_of,
    mean_audio_token,
)

C = 8


def _pool(n=60, seed=0, can_shift=None, full_length=False):
    """Half the clips come in pairs from one YouTube video (starts 0 s and 30 s), the rest alone. Every clip has
    one AV class and one A-only class; video pairs share their AV class."""
    rng = np.random.default_rng(seed)
    clips = [f"vid{i // 2:08d}_{(i % 2) * 30:06d}" if i < n // 2 else f"solo{i:07d}_000000" for i in range(n)]
    t = np.zeros((n, C, 2), np.float32)
    for i in range(n):
        av = (i // 2) % C if i < n // 2 else rng.integers(C)
        t[i, av] = [1, 1]
        t[i, (av + 1 + rng.integers(C - 1)) % C] = [1, 0]
    if full_length:
        a_len, v_len = np.full(n, 250), np.full(n, 300)
    else:
        a_len, v_len = rng.integers(200, 251, n), rng.integers(240, 301, n)
    return SyncPool(clips, t, a_len, v_len, np.ones(n, bool) if can_shift is None else can_shift)


def test_windows_stay_inside_the_real_media_on_the_grid():
    pool = _pool()
    s = SyncSampler(pool)
    rng = np.random.default_rng(0)
    assert s.window == 150 and list(s.shifts) == list(range(25, 51, 5))
    for _ in range(5):
        for e in s.epoch(rng):
            assert e.video_start % GRID == 0 and e.audio_start % GRID == 0
            assert 0 <= e.audio_start and e.audio_start + s.window <= pool.audio_len[e.audio_clip]
            assert 0 <= e.video_start and frames_of(e.video_start + s.window) <= pool.video_len[e.video_clip]
            if e.kind in (MATCHING, SHIFTED):  # the clip's own audio must be real under its video too
                assert e.video_start + s.window <= pool.audio_len[e.video_clip]


def test_kinds_labels_and_masks():
    pool = _pool()
    s = SyncSampler(pool)
    rng = np.random.default_rng(1)
    examples = [e for _ in range(20) for e in s.epoch(rng)]
    kinds = {k: [e for e in examples if e.kind == k] for k in (MATCHING, SHIFTED, SWAPPED, SAME_VIDEO)}
    assert all(kinds.values()), {k: len(v) for k, v in kinds.items()}
    share = {k: len(v) / len(examples) for k, v in kinds.items()}
    assert abs(share[MATCHING] - 0.5) < 0.05 and abs(share[SHIFTED] - 0.25) < 0.05
    target, mask = s.labels(examples)
    for e, y, m in zip(examples, target, mask):
        np.testing.assert_array_equal(m, pool.audible[e.audio_clip] & pool.visible[e.video_clip])
        assert m.any()  # every example asks at least one question
        assert set(np.unique(y)) == ({1.0} if e.kind == MATCHING else {0.0})
        if e.kind == MATCHING:
            assert e.audio_clip == e.video_clip and e.audio_start == e.video_start
            np.testing.assert_array_equal(m, pool.av[e.video_clip])
        elif e.kind == SHIFTED:
            assert e.audio_clip == e.video_clip and abs(e.audio_start - e.video_start) in set(s.shifts)
        else:
            assert e.audio_clip != e.video_clip and (pool.av[e.audio_clip] & pool.av[e.video_clip]).any()
            same = pool.youtube[e.audio_clip] == pool.youtube[e.video_clip]
            assert same == (e.kind == SAME_VIDEO)


def test_same_video_swaps_are_never_in_sync():
    pool = _pool()
    s = SyncSampler(pool, same_video_swap=1.0)
    rng = np.random.default_rng(2)
    found = 0
    for i in s.mates:
        for _ in range(10):
            e = s.same_video(i, rng)
            if e is None:
                continue
            found += 1
            gap = (pool.start[e.audio_clip] * AUDIO_RATE + e.audio_start) - (pool.start[i] * AUDIO_RATE + e.video_start)
            assert abs(gap) >= s.shift_min
    assert found > 0


def test_no_shifts_where_a_shift_cannot_be_seen():
    can_shift = np.zeros(60, bool)
    can_shift[::3] = True
    pool = _pool(can_shift=can_shift)
    s = SyncSampler(pool)
    rng = np.random.default_rng(3)
    examples = [e for _ in range(10) for e in s.epoch(rng)]
    assert all(can_shift[e.video_clip] for e in examples if e.kind == SHIFTED)
    negatives = np.mean([e.kind != MATCHING for e in examples])
    assert abs(negatives - 0.5) < 0.05  # a refused shift becomes a swap, not a positive


def test_fixed_set_is_deterministic():
    s = SyncSampler(_pool(full_length=True))
    a, b = s.fixed_set(seed=0), s.fixed_set(seed=0)
    assert a == b and a != s.fixed_set(seed=1)
    assert sum(e.kind == MATCHING for e in a) == len(s.video_clips)
    assert {e.kind for e in a} == {MATCHING, SHIFTED, SWAPPED, SAME_VIDEO}


def test_gather_cuts_aligned_windows():
    pool = _pool(full_length=True)
    s = SyncSampler(pool)
    n = len(pool.clips)
    # token value = clip * 1000 + time index, so a window shows where it came from
    audio = torch.arange(250, dtype=torch.float32)[None, :, None] + 1000 * torch.arange(n)[:, None, None]
    video = torch.arange(300, dtype=torch.float32)[None, :, None] + 1000 * torch.arange(n)[:, None, None]
    ex = s.epoch(np.random.default_rng(4))[:16]
    a, v = s.gather(ex, audio, video)
    assert a.shape == (16, 150, 1) and v.shape == (16, 180, 1)
    for e, aa, vv in zip(ex, a, v):
        assert aa[0, 0] == 1000 * e.audio_clip + e.audio_start
        assert vv[0, 0] == 1000 * e.video_clip + frames_of(e.video_start)
        assert vv[-1, 0] - vv[0, 0] == 179


def test_stationarity_separates_steady_from_changing_audio():
    rng = np.random.default_rng(5)
    h = 32
    steady = np.tile(rng.standard_normal((1, 1, h)), (20, 250, 1)) + 0.1 * rng.standard_normal((20, 250, h))
    changing = np.repeat(rng.standard_normal((20, 10, h)), AUDIO_RATE, axis=1)  # a new sound every second
    audio = np.concatenate([steady, changing]).astype(np.float32)
    score = audio_stationarity(torch.from_numpy(audio).half(), mean_audio_token(audio))
    assert score[:20].min() > 0.9 and score[20:].max() < 0.5
