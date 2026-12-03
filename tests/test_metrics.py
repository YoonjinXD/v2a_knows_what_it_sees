import numpy as np

from v2a_offscreen.eval.metrics import evaluate, stage1_metrics, threshold_curve, tune_threshold


def _targets(rng, n=200, c=12):
    t = np.zeros((n, c, 2), np.float32)
    for i in range(n):
        for k in rng.choice(c, size=2, replace=False):
            mod = rng.choice(["A", "V", "AV"], p=[0.4, 0.1, 0.5])
            t[i, k] = ["A" in mod, "V" in mod]
    return t


def _logits(t):
    return np.where(t > 0.5, 3.0, -3.0)


def test_perfect_logits_give_perfect_metrics():
    t = _targets(np.random.default_rng(0))
    m = evaluate(_logits(t[..., 0]), _logits(t[..., 1]), t)
    for k in ["map_a", "map_v", "map_off", "acc_a", "f1_a", "f1_v", "acc_off", "f1_off", "clip_acc_off"]:
        assert abs(m[k] - 1.0) < 1e-9, (k, m[k])
    assert -3 < m["t_a"] < 3 and -3 < m["t_v"] < 3 and 0 < m["t_o"] < 1


def test_random_logits_are_near_chance():
    rng = np.random.default_rng(1)
    t = _targets(rng, n=2000)
    m = evaluate(rng.standard_normal(t.shape[:2]), rng.standard_normal(t.shape[:2]), t)
    assert abs(m["map_a"] - (t[..., 0] > 0.5).mean()) < 0.03
    assert m["f1_off"] < 0.2


def test_tuned_threshold_is_the_best_cut():
    rng = np.random.default_rng(3)
    y = rng.random(500) < 0.1
    z = rng.standard_normal(500) + 2 * y
    t = tune_threshold(z, y)
    best = max(threshold_curve(z, y)["f1"])

    def f1(cut):
        p = z >= cut
        tp = (p & y).sum()
        return 2 * tp / (p.sum() + y.sum())

    assert abs(f1(t) - best) < 1e-12
    assert all(f1(c) <= best + 1e-12 for c in np.linspace(-3, 5, 200))


def test_fixed_thresholds_and_slices():
    t = _targets(np.random.default_rng(2))
    mask = np.zeros(len(t), bool)
    mask[:50] = True
    z_a, z_v = _logits(t[..., 0]), _logits(t[..., 1])
    m = stage1_metrics(z_a, z_v, t, t_a=0.0, t_v=0.0, t_o=0.5, slices={"voice_over": mask})
    assert m["f1_off[voice_over]"] == 1.0 and m["clip_acc_off[voice_over]"] == 1.0
    # O never reaches 1: no off-screen calls at all
    m = stage1_metrics(z_a, z_v, t, t_a=0.0, t_v=0.0, t_o=1.0)
    assert m["predicted_offscreen_pairs"] == 0 and m["recall_off"] == 0.0


def test_offscreen_call_is_a_threshold_on_O():
    from v2a_offscreen.eval.metrics import offscreen_score, predictions
    z_a = np.array([[3.0, 3.0, -3.0, 0.5]])
    z_v = np.array([[-3.0, 3.0, -3.0, -3.0]])
    o = offscreen_score(z_a, z_v)
    p = predictions(z_a, z_v, t_a=0.0, t_v=0.0, t_o=0.5)
    assert list(p["off"][0]) == list(o[0] >= 0.5) == [True, False, False, True]
    # the tuned t_o is the best-F1 cut on O itself
    t = _targets(np.random.default_rng(4))
    rng = np.random.default_rng(5)
    za, zv = _logits(t[..., 0]) + rng.normal(0, 2, t.shape[:2]), _logits(t[..., 1]) + rng.normal(0, 2, t.shape[:2])
    m = evaluate(za, zv, t)
    off = (t[..., 0] > 0.5) & (t[..., 1] < 0.5)
    assert abs(m["t_o"] - tune_threshold(offscreen_score(za, zv), off)) < 1e-12
    assert abs(m["f1_off"] - max(threshold_curve(offscreen_score(za, zv), off)["f1"])) < 1e-9
