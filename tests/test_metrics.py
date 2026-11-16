import numpy as np

from v2a_offscreen.eval.metrics import stage1_metrics


def _targets(rng, n=200, c=12):
    t = np.zeros((n, c, 2), np.float32)
    for i in range(n):
        for k in rng.choice(c, size=2, replace=False):
            mod = rng.choice(["A", "V", "AV"], p=[0.4, 0.1, 0.5])
            t[i, k] = ["A" in mod, "V" in mod]
    return t


def test_perfect_scores_give_perfect_metrics():
    rng = np.random.default_rng(0)
    t = _targets(rng)
    m = stage1_metrics(t[..., 0], t[..., 1], t)
    for k in ["map_a", "map_v", "offscreen_ap", "offscreen_ap_given_audible", "clip_offscreen_ap", "best_f1_f1"]:
        assert abs(m[k] - 1.0) < 1e-9, (k, m[k])


def test_random_scores_are_near_chance():
    rng = np.random.default_rng(1)
    t = _targets(rng, n=2000)
    m = stage1_metrics(rng.random(t.shape[:2]), rng.random(t.shape[:2]), t)
    off = (t[..., 0] > 0.5) & (t[..., 1] < 0.5)
    assert abs(m["offscreen_ap"] - off.mean()) < 0.02
    assert 0.45 < m["offscreen_auc"] < 0.55


def test_slices_are_reported():
    rng = np.random.default_rng(2)
    t = _targets(rng)
    mask = np.zeros(len(t), bool)
    mask[:50] = True
    m = stage1_metrics(t[..., 0], t[..., 1], t, slices={"voice_over": mask})
    assert m["offscreen_ap[voice_over]"] == 1.0
