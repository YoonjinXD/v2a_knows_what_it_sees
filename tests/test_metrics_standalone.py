"""scripts/stage1_metrics_standalone.py (the file shared with others) must give the repo's numbers."""
import sys
from pathlib import Path

import numpy as np
import pytest

from v2a_offscreen.eval.metrics import evaluate

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import stage1_metrics_standalone as sm

KEYS = ["t_a", "t_v", "t_o", "map_a", "map_v", "map_off", "precision_off", "recall_off", "f1_off", "acc_off",
        "f1_a", "f1_v"]


@pytest.mark.parametrize("head", [False, True])
def test_standalone_matches_repo_metrics(head):
    rng = np.random.default_rng(0)
    targets = np.zeros((60, 12, 2), np.float32)
    targets[..., 0] = rng.random((60, 12)) < 0.2
    targets[..., 1] = rng.random((60, 12)) < 0.2
    z_a = rng.normal(size=(60, 12)) + 2 * targets[..., 0]
    z_v = rng.normal(size=(60, 12)) + 2 * targets[..., 1]
    z_off = rng.normal(size=(60, 12)) if head else None
    ours, repo = sm.stage1_metrics(z_a, z_v, targets, z_off), evaluate(z_a, z_v, targets, z_off=z_off)
    for k in KEYS:
        assert ours[k] == pytest.approx(repo[k], abs=1e-12), k
    assert ours["correct_off"] + ours["missed_off"] == repo["offscreen_pairs"]


def test_answer_key_reads_modality(tmp_path):
    (tmp_path / "classes.csv").write_text('index,mid,display_name\n1,m1,"dog"\n0,m0,"cat"\n')
    (tmp_path / "labels.csv").write_text("video_id,label,modality\nc1,dog,A\nc1,cat,AV\nc2,dog,V\nzz,cat,A\n")
    t, classes = sm.answer_key(str(tmp_path / "labels.csv"), str(tmp_path / "classes.csv"), ["c1", "c2"])
    assert classes == ["cat", "dog"]
    assert t[0, 1].tolist() == [1, 0] and t[0, 0].tolist() == [1, 1] and t[1, 1].tolist() == [0, 1]
