"""scripts/share_metrics/ (the files shared with others) must give the repo's numbers."""
import sys
from pathlib import Path

import numpy as np
import pytest

from v2a_offscreen.eval.metrics import (
    binary_scores,
    evaluate,
    per_class_ap,
    sigmoid,
    tune_threshold,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "share_metrics"))
from measure_map_f1 import measure_f1, measure_map
from offscreen_example import offscreen_label, offscreen_score


@pytest.mark.parametrize("head", [False, True])
def test_shared_offscreen_metrics_match_repo(head):
    rng = np.random.default_rng(0)
    targets = np.zeros((60, 12, 2), np.float32)
    targets[..., 0] = rng.random((60, 12)) < 0.2
    targets[..., 1] = rng.random((60, 12)) < 0.2
    z_a = rng.normal(size=(60, 12)) + 2 * targets[..., 0]
    z_v = rng.normal(size=(60, 12)) + 2 * targets[..., 1]
    z_off = rng.normal(size=(60, 12)) if head else None
    repo = evaluate(z_a, z_v, targets, z_off=z_off)

    score = sigmoid(z_off) if head else offscreen_score(sigmoid(z_a), sigmoid(z_v))
    label = offscreen_label(targets[..., 0] > 0.5, targets[..., 1] > 0.5)
    f1 = measure_f1(score, label)
    assert measure_map(score, label) == pytest.approx(repo["map_off"], abs=1e-12)
    for k in ("f1", "precision", "recall"):
        assert f1[k] == pytest.approx(repo[f"{k}_off"], abs=1e-12)
    assert f1["threshold"] == pytest.approx(repo["t_o"], abs=1e-12)
    assert f1["correct"] + f1["missed"] == repo["offscreen_pairs"]
    assert measure_f1(score, label, threshold=f1["threshold"]) == f1


def test_plain_map_and_f1_match_repo_on_one_head():
    rng = np.random.default_rng(1)
    y = rng.random((40, 7)) < 0.3
    z = rng.normal(size=(40, 7)) + 1.5 * y
    assert measure_map(z, y) == pytest.approx(float(np.nanmean(per_class_ap(y, z))), abs=1e-12)
    t = tune_threshold(z, y)
    assert measure_f1(z, y)["threshold"] == pytest.approx(t, abs=1e-12)
    assert measure_f1(z, y)["f1"] == pytest.approx(binary_scores(z >= t, y)["f1"], abs=1e-12)
