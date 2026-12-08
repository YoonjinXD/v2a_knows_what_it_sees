"""Sync examples for the S column (Section 5, "How we make the sync answers ourselves"; docs/v2_sync_design.md, 4).

Every example is a window of the same length (6 s by default) cut from the cached tokens:

    matching             video of clip i, audio of clip i at the same time          S = 1
    shifted              video of clip i, audio of clip i moved 1-2 s               S = 0
    swapped              video of clip i, audio of a clip from another YouTube video
                         that shares an AV class with i                             S = 0
    swapped_same_video   video of clip i, audio of another clip of the same YouTube
                         video sharing an AV class, at least 1 s apart in real time S = 0

Windows start on a 0.2 s grid: 5 audio tokens (25 per second) = 6 video frames (30 per second), so the two
streams stay exactly aligned and every window has the same length (nothing about length or padding can give the
answer away). S is only asked where both halves of the question exist: class k audible in the audio's source clip
and visible in the video's source clip (VGGSounder A/AV and V/AV marks); every other pair is masked out.

Shifted examples are skipped where a shift cannot be seen: static-image clips (VGGSounder flag) and clips whose
audio is stationary (`audio_stationarity` above a train quantile fixed before training).
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import torch

AUDIO_RATE, VIDEO_FPS = 25, 30        # cached audio tokens per second, cached video frames per second
GRID = 5                              # window starts and shifts move in steps of 5 audio tokens = 0.2 s = 6 frames
MATCHING, SHIFTED, SWAPPED, SAME_VIDEO = "matching", "shifted", "swapped", "swapped_same_video"
KINDS = (MATCHING, SHIFTED, SWAPPED, SAME_VIDEO)


def frames_of(tokens: int) -> int:
    """Audio tokens -> the video frames that cover the same time (exact on the 0.2 s grid)."""
    return tokens * VIDEO_FPS // AUDIO_RATE


def clip_start_seconds(clip: str) -> int | None:
    """VGGSound clip ids are <11-character YouTube id>_<start second in that video, 6 digits>."""
    try:
        return int(clip.rsplit("_", 1)[1])
    except (IndexError, ValueError):
        return None


def _as_float(x) -> np.ndarray:
    return x.float().numpy() if torch.is_tensor(x) else np.asarray(x, dtype=np.float32)


def mean_audio_token(audio, seconds: int = 8, chunk: int = 512) -> np.ndarray:
    """The mean audio token over clips and their first `seconds` s (every kept clip has at least 8 s)."""
    n = seconds * AUDIO_RATE
    total, count = 0.0, 0
    for i in range(0, len(audio), chunk):
        x = _as_float(audio[i : i + chunk, :n])
        total = total + x.astype(np.float64).sum((0, 1))
        count += x.shape[0] * x.shape[1]
    return (total / max(count, 1)).astype(np.float32)


def audio_stationarity(audio, mean: np.ndarray, seconds: int = 8, chunk: int = 512) -> np.ndarray:
    """How much a clip's audio stays the same over time, from its audio tokens alone: cosine similarity between
    its 1 s means (centred on `mean`) 1 and 2 s apart, averaged over the first `seconds` s. Near 1 = stationary
    (wind, engine hum): moving it by 1-2 s changes nothing that could be seen, so a shifted example would be noise.
    """
    n = seconds * AUDIO_RATE
    out = np.empty(len(audio))
    for i in range(0, len(audio), chunk):
        x = _as_float(audio[i : i + chunk, :n])
        blocks = x.reshape(len(x), seconds, AUDIO_RATE, -1).mean(2) - mean
        blocks /= np.linalg.norm(blocks, axis=-1, keepdims=True) + 1e-8
        sims = [(blocks[:, :-lag] * blocks[:, lag:]).sum(-1) for lag in (1, 2)]
        out[i : i + chunk] = np.concatenate(sims, axis=1).mean(1)
    return out


@dataclass(frozen=True)
class SyncExample:
    kind: str
    video_clip: int     # row of the clip whose video is used
    video_start: int    # window start, in audio tokens (on the grid)
    audio_clip: int     # row of the clip whose audio is used
    audio_start: int


class SyncPool:
    """One split's clips (rows in the same order as its token tensors), ready for drawing sync examples."""

    def __init__(self, clips: list[str], targets: np.ndarray, audio_len, video_len, can_shift: np.ndarray):
        """targets (N, C, 2) VGGSounder (A, V); audio_len / video_len (N,) real tokens / frames;
        can_shift (N,) bool: shifted examples allowed (not static, not stationary)."""
        self.clips = list(clips)
        self.audible = np.asarray(targets[..., 0] > 0.5)
        self.visible = np.asarray(targets[..., 1] > 0.5)
        self.av = self.audible & self.visible
        self.audio_len = np.asarray(audio_len, dtype=np.int64)
        self.video_len = np.asarray(video_len, dtype=np.int64)
        self.can_shift = np.asarray(can_shift, dtype=bool)
        self.youtube = np.array([c[:11] for c in self.clips])
        starts = [clip_start_seconds(c) for c in self.clips]
        self.start = np.array([-1 if s is None else s for s in starts])

    @property
    def num_classes(self) -> int:
        return self.av.shape[1]


class SyncSampler:
    """Draws sync examples from a SyncPool (all windows `window_seconds` long)."""

    def __init__(self, pool: SyncPool, window_seconds: float = 6.0, shift_seconds=(1.0, 2.0),
                 mix: dict | None = None, same_video_swap: float = 0.5):
        self.pool = pool
        self.window = round(window_seconds * AUDIO_RATE)
        if self.window % GRID:
            raise ValueError(f"window_seconds must be a multiple of {GRID / AUDIO_RATE} s")
        lo, hi = (int(np.ceil(s * AUDIO_RATE / GRID)) * GRID for s in shift_seconds)
        self.shifts = np.arange(lo, hi + 1, GRID)
        self.shift_min = lo
        mix = mix or {MATCHING: 0.5, SHIFTED: 0.25, SWAPPED: 0.25}
        self.kinds = [MATCHING, SHIFTED, SWAPPED]
        p = np.array([float(mix.get(k, 0.0)) for k in self.kinds])
        self.p = p / p.sum()
        self.same_video_swap = float(same_video_swap)

        w = self.window
        # last valid window start (grid) for the video of a clip with its own audio, and for its audio alone
        self.video_room = np.minimum(pool.audio_len - w, pool.video_len * AUDIO_RATE // VIDEO_FPS - w) // GRID * GRID
        self.audio_room = (pool.audio_len - w) // GRID * GRID
        usable = (self.video_room >= 0) & (self.audio_room >= 0)
        self.video_clips = np.flatnonzero(usable & pool.av.any(1))   # clips an example can be built around
        self.by_class = [np.flatnonzero(usable & pool.av[:, k]) for k in range(pool.num_classes)]
        groups = defaultdict(list)
        for i in np.flatnonzero(usable):
            groups[pool.youtube[i]].append(i)
        self.mates = {}  # clip -> other clips of its YouTube video that share an AV class
        for i in self.video_clips:
            mates = [j for j in groups[pool.youtube[i]] if j != i and (pool.av[i] & pool.av[j]).any()]
            if mates:
                self.mates[int(i)] = np.array(mates)

    # ------------------------------------------------------------------ one example of each kind

    def _start(self, room: int, rng) -> int:
        return int(rng.integers(0, room // GRID + 1)) * GRID

    def matching(self, i: int, rng) -> SyncExample:
        s = self._start(self.video_room[i], rng)
        return SyncExample(MATCHING, i, s, i, s)

    def shifted(self, i: int, rng) -> SyncExample | None:
        if not self.pool.can_shift[i]:
            return None
        options = [(d, sign) for d in self.shifts for sign in (-1, 1)]
        for k in rng.permutation(len(options)):
            d = int(options[k][0] * options[k][1])
            lo, hi = max(0, -d), min(int(self.video_room[i]), int(self.audio_room[i]) - d)
            if lo <= hi:
                s = lo + self._start(hi - lo, rng)
                return SyncExample(SHIFTED, i, s, i, s + d)
        return None

    def swapped(self, i: int, rng) -> SyncExample | None:
        """Audio of a clip from another YouTube video that shares an AV class with clip i."""
        for k in rng.permutation(np.flatnonzero(self.pool.av[i])):
            partners = self.by_class[k][self.pool.youtube[self.by_class[k]] != self.pool.youtube[i]]
            if len(partners):
                j = int(rng.choice(partners))
                return SyncExample(SWAPPED, i, self._start(self.video_room[i], rng), j,
                                   self._start(self.audio_room[j], rng))
        return None

    def same_video(self, i: int, rng, tries: int = 20) -> SyncExample | None:
        """Audio of another clip of the same YouTube video (same scene, another moment), sharing an AV class and
        at least the smallest shift away in real time, so it is never secretly in sync."""
        mates = self.mates.get(int(i))
        if mates is None:
            return None
        p = self.pool
        for _ in range(tries):
            j = int(rng.choice(mates))
            if p.start[i] < 0 or p.start[j] < 0:
                continue  # unknown position in the video: cannot rule out an overlap
            sv, sa = self._start(self.video_room[i], rng), self._start(self.audio_room[j], rng)
            gap = (p.start[j] * AUDIO_RATE + sa) - (p.start[i] * AUDIO_RATE + sv)
            if abs(gap) >= self.shift_min:
                return SyncExample(SAME_VIDEO, i, sv, j, sa)
        return None

    def draw(self, i: int, rng) -> SyncExample:
        """One training example around clip i: kind by the mix; a negative that cannot be built falls back to the
        other negative kind, then to matching."""
        kind = self.kinds[int(rng.choice(len(self.kinds), p=self.p))]
        if kind == SHIFTED:
            return self.shifted(i, rng) or self._swap(i, rng) or self.matching(i, rng)
        if kind == SWAPPED:
            return self._swap(i, rng) or self.shifted(i, rng) or self.matching(i, rng)
        return self.matching(i, rng)

    def _swap(self, i: int, rng) -> SyncExample | None:
        if int(i) in self.mates and rng.random() < self.same_video_swap:
            ex = self.same_video(i, rng)
            if ex is not None:
                return ex
        return self.swapped(i, rng)

    def epoch(self, rng) -> list[SyncExample]:
        """One example around every usable clip with an AV class, in random order."""
        return [self.draw(int(i), rng) for i in rng.permutation(self.video_clips)]

    def fixed_set(self, seed: int = 0) -> list[SyncExample]:
        """The val sync set: for every usable clip with an AV class one example of each kind that can be built
        (matching, shifted, swapped, swapped_same_video), drawn once with a fixed seed."""
        rng = np.random.default_rng(seed)
        out = []
        for i in self.video_clips:
            i = int(i)
            out.append(self.matching(i, rng))
            out += [ex for ex in (self.shifted(i, rng), self.swapped(i, rng), self.same_video(i, rng)) if ex]
        return out

    # ------------------------------------------------------------------ tensors

    def labels(self, examples: list[SyncExample]) -> tuple[np.ndarray, np.ndarray]:
        """S targets and loss masks, each (B, C): mask = class audible in the audio's clip and visible in the
        video's clip; target 1 for matching examples, 0 for every other kind."""
        p = self.pool
        mask = np.stack([p.audible[e.audio_clip] & p.visible[e.video_clip] for e in examples])
        target = np.zeros(mask.shape, np.float32)
        target[[e.kind == MATCHING for e in examples]] = 1.0
        return target, mask

    def gather(self, examples: list[SyncExample], audio: torch.Tensor, video: torch.Tensor):
        """Cut the windows out of a split's token tensors (N, Ta, H) / (N, Tv, H): audio (B, W, H), video
        (B, frames_of(W), H), in the tensors' dtype."""
        w, fw = self.window, frames_of(self.window)
        a = torch.stack([audio[e.audio_clip, e.audio_start : e.audio_start + w] for e in examples])
        v = torch.stack([video[e.video_clip, frames_of(e.video_start) : frames_of(e.video_start) + fw]
                         for e in examples])
        return a, v
