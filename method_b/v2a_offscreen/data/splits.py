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
    group_counts = {g: Counter(lab for c in clips for lab in clip_labels[c]) for g, clips in groups.items()}

    total = Counter()
    for counts in group_counts.values():
        total.update(counts)
    n_clips = len(clip_labels)
    want_label = {s: {lab: fractions[s] * n for lab, n in total.items()} for s in splits}
    want_size = {s: fractions[s] * n_clips for s in splits}

    # Index groups by label so we can pick "groups containing the rarest remaining label".
    by_label: dict[str, list[str]] = {}
    for g in sorted(groups):
        for lab in group_counts[g]:
            by_label.setdefault(lab, []).append(g)
    for gs in by_label.values():
        rng.shuffle(gs)
    remaining = Counter(total)
    assigned: dict[str, str] = {}

    def place(g: str, focus: str) -> None:
        labels = group_counts[g]
        # The split that most needs the focus label, then the one most below its target size.
        best = max(splits, key=lambda s: (want_label[s][focus], want_size[s], rng.random()))
        assigned[g] = best
        for lab, n in labels.items():
            want_label[best][lab] -= n
            remaining[lab] -= n
        want_size[best] -= len(groups[g])

    while True:
        live = [lab for lab, n in remaining.items() if n > 0]
        if not live:
            break
        rarest = min(live, key=lambda lab: (remaining[lab], lab))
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


def crossfit_folds(clip_labels: dict[str, set[str]], k: int, seed: int = 0) -> dict[str, int]:
    """k folds of about equal size for cross-fitting (v3, docs/v3_design.md): a v1 run trains on k − 1 folds and
    answers the one it never saw. As in the main split, whole YouTube videos (the first 11 characters of a clip id)
    stay in one fold and classes are spread evenly. Deterministic for the same clips and seed, so the k runs agree.
    Returns clip id -> fold index (0 .. k − 1)."""
    if k < 2:
        raise ValueError(f"cross-fitting needs at least 2 folds, got {k}")
    names = [f"fold{i}" for i in range(k)]
    # Labels go in as sorted lists, not sets: a set's iteration order changes from process to process (Python's
    # hash randomisation), which reorders the split's shuffles, so k separate jobs would each get other folds.
    labels = {c: sorted(ls) for c, ls in clip_labels.items()}
    parts = stratified_group_split(labels, {c: c[:11] for c in labels}, {n: 1.0 / k for n in names}, seed=seed)
    return {c: i for i, n in enumerate(names) for c in parts[n]}
