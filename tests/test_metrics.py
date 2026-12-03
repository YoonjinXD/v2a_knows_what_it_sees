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


def test_sync_logit_only_matters_where_something_is_seen():
    from v2a_offscreen.eval.metrics import offscreen_score

    rng = np.random.default_rng(6)
    z_a, z_v = rng.normal(0, 3, (20, 9)), rng.normal(0, 3, (20, 9))
    np.testing.assert_allclose(offscreen_score(z_a, z_v, np.full_like(z_a, 50.0)), offscreen_score(z_a, z_v))
    # S = 0 everywhere: nothing counts as seen, so O is just P(audible)
    np.testing.assert_allclose(offscreen_score(z_a, z_v, np.full_like(z_a, -50.0)), 1 / (1 + np.exp(-z_a)))
    t = _targets(np.random.default_rng(7))
    za, zv = _logits(t[..., 0]), _logits(t[..., 1])
    assert evaluate(za, zv, t, z_s=np.full(za.shape, 50.0))["f1_off"] == evaluate(za, zv, t)["f1_off"]


def test_sync_scores_per_kind():
    from v2a_offscreen.eval.metrics import sync_scores

    rng = np.random.default_rng(8)
    kinds = np.array(["matching"] * 200 + ["shifted"] * 100 + ["swapped"] * 100 + ["swapped_same_video"] * 20)
    z = np.r_[rng.normal(2, 1, 200), rng.normal(-2, 1, 100), rng.normal(2, 1, 100), rng.normal(-9, 1, 20)]
    m = sync_scores(z, kinds)
    assert m["sync_auc[shifted]"] > 0.95 and abs(m["sync_auc[swapped]"] - 0.5) < 0.1
    assert m["sync_auc[swapped_same_video]"] == 1.0
    assert abs(m["sync_auc"] - (m["sync_auc[shifted]"] + m["sync_auc[swapped]"]) / 2) < 1e-12
    assert m["sync_pairs[matching]"] == 200
