"""scripts/stage1_metrics_standalone.py (the functions shared with others) must give the repo's numbers."""
import sys
from pathlib import Path

import numpy as np
import pytest

from v2a_offscreen.eval.metrics import evaluate, sigmoid

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import stage1_metrics_standalone as sm


@pytest.mark.parametrize("head", [False, True])
def test_standalone_matches_repo_metrics(head):
    rng = np.random.default_rng(0)
    targets = np.zeros((60, 12, 2), np.float32)
    targets[..., 0] = rng.random((60, 12)) < 0.2
    targets[..., 1] = rng.random((60, 12)) < 0.2
    z_a = rng.normal(size=(60, 12)) + 2 * targets[..., 0]
    z_v = rng.normal(size=(60, 12)) + 2 * targets[..., 1]
    z_off = rng.normal(size=(60, 12)) if head else None
    repo = evaluate(z_a, z_v, targets, z_off=z_off)

    score = sigmoid(z_off) if head else sm.offscreen_score(z_a, z_v)
    label = sm.offscreen_label(targets[..., 0], targets[..., 1])
    f1 = sm.measure_f1_off(score, label)
    assert sm.measure_map_off(score, label) == pytest.approx(repo["map_off"], abs=1e-12)
    for k in ("f1", "precision", "recall"):
        assert f1[k] == pytest.approx(repo[f"{k}_off"], abs=1e-12)
    assert f1["threshold"] == pytest.approx(repo["t_o"], abs=1e-12)
    assert f1["correct"] + f1["missed"] == repo["offscreen_pairs"]
    assert sm.measure_f1_off(score, label, threshold=f1["threshold"]) == f1
