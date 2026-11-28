"""Train / val / test split by YouTube video, stratified over classes (Sections 8, 10).

A YouTube video can hold several clips, so whole videos are assigned to one split. Within that
constraint, iterative stratification (Sechidis et al., 2011, adapted to groups) keeps every
class's share in each split close to the split's fraction, so rare classes still reach the
test set. The test split is made once, before training, and stays locked until the end.
"""
from __future__ import annotations

import random
from collections import Counter


def stratified_group_split(
    clip_labels: dict[str, set[str]],
    group_of: dict[str, str],
    fractions: dict[str, float],
    seed: int = 0,
) -> dict[str, list[str]]:
    """clip_labels: clip id -> set of class names; group_of: clip id -> group (YouTube id).

    Returns split name -> sorted clip ids. Every group lands in exactly one split.
    """
    if abs(sum(fractions.values()) - 1.0) > 1e-6:
        raise ValueError(f"fractions must sum to 1, got {fractions}")
    rng = random.Random(seed)
    splits = list(fractions)

    groups: dict[str, list[str]] = {}
    for clip in sorted(clip_labels):
        groups.setdefault(group_of[clip], []).append(clip)
    group_counts = {g: Counter(l for c in clips for l in clip_labels[c]) for g, clips in groups.items()}

    total = Counter()
    for counts in group_counts.values():
        total.update(counts)
    n_clips = len(clip_labels)
    want_label = {s: {l: fractions[s] * n for l, n in total.items()} for s in splits}
    want_size = {s: fractions[s] * n_clips for s in splits}

    # Index groups by label so we can pick "groups containing the rarest remaining label".
    by_label: dict[str, list[str]] = {}
    for g in sorted(groups):
        for l in group_counts[g]:
            by_label.setdefault(l, []).append(g)
    for gs in by_label.values():
        rng.shuffle(gs)
    remaining = Counter(total)
    assigned: dict[str, str] = {}

    def place(g: str, focus: str) -> None:
        labels = group_counts[g]
        # The split that most needs the focus label, then the one most below its target size.
        best = max(splits, key=lambda s: (want_label[s][focus], want_size[s], rng.random()))
        assigned[g] = best
        for l, n in labels.items():
            want_label[best][l] -= n
            remaining[l] -= n
        want_size[best] -= len(groups[g])

    while True:
        live = [l for l, n in remaining.items() if n > 0]
        if not live:
            break
        rarest = min(live, key=lambda l: (remaining[l], l))
        for g in by_label[rarest]:
            if g not in assigned:
                place(g, rarest)

    for g in sorted(groups):  # groups without labels, if any
        if g not in assigned:
            best = max(splits, key=lambda s: (want_size[s], rng.random()))
            assigned[g] = best
            want_size[best] -= len(groups[g])

    out: dict[str, list[str]] = {s: [] for s in splits}
    for g, s in assigned.items():
        out[s].extend(groups[g])
    return {s: sorted(clips) for s, clips in out.items()}


def holdout_split(
    clip_labels: dict[str, set[str]],
    fraction: float,
    seed: int = 0,
) -> tuple[list[str], list[str]]:
    """Set aside whole YouTube videos of a split (stratified over classes, like the splits themselves).

    v1 uses it to keep part of train out of training, so that its calibrations are fit on clips the decoders
    never saw. Returns (kept, held_out), both sorted; fraction 0 holds nothing out."""
    from v2a_offscreen.data.vggsounder import youtube_id

    if fraction <= 0:
        return sorted(clip_labels), []
    group_of = {c: youtube_id(c) for c in clip_labels}
    parts = stratified_group_split(clip_labels, group_of, {"kept": 1.0 - fraction, "held_out": fraction}, seed=seed)
    return parts["kept"], parts["held_out"]
