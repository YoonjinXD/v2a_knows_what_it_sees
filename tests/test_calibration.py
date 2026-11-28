"""The four v0 calibrations (src/v2a_offscreen/calibration.py) on synthetic logits."""
import itertools
import json

import numpy as np
import pytest

from v2a_offscreen import calibration as cb
from v2a_offscreen.eval.metrics import decision_outcome, offscreen_sweep
from v2a_offscreen.inference.decision import OFF_CODE, Thresholds, decide_array


def synthetic(n=400, c=30, seed=0):
    """PE-AV-like logits: negative (~ -10), a per-clip offset and scale (embedding norm), a per-class offset
    (some classes always score low, like speech), and a bump for true labels. Targets (N, C, 2) = (A, V)."""
    rng = np.random.default_rng(seed)
    t = np.zeros((n, c, 2), np.float32)
    for i in range(n):
        for k in rng.choice(c, size=rng.integers(1, 4), replace=False):
            mod = rng.choice(["A", "V", "AV"], p=[0.4, 0.1, 0.5])
            t[i, k] = ["A" in mod, "V" in mod]
    clip_scale = rng.uniform(0.7, 1.3, (n, 1))
    clip_shift = rng.normal(0, 0.6, (n, 1))
    class_shift = rng.normal(0, 0.8, (1, c))
    z = {}
    for j, m in enumerate("AV"):
        signal = 2.5 * t[..., j] + class_shift + rng.normal(0, 1.0, (n, c))
        z[m] = -10 + clip_shift + clip_scale * signal
    return z, t


def split(z, t, frac=0.6):
    n = int(len(t) * frac)
    return ({"z": {m: v[:n] for m, v in z.items()}, "targets": t[:n]},
            {"z": {m: v[n:] for m, v in z.items()}, "targets": t[n:]})


def test_sweep_matches_the_decision_rule():
    z, t = synthetic()
    rng = np.random.default_rng(1)
    s_a, s_v = cb.sigmoid(z["A"] + 8), cb.sigmoid(z["V"] + 8)
    grid_a, grid_v = np.sort(rng.random(7)), np.sort(rng.random(5))
    sw = offscreen_sweep(s_a, s_v, t, grid_a, grid_v)
    for i, ta in enumerate(grid_a):
        for j, tv in enumerate(grid_v):
            r = decision_outcome(s_a, s_v, t, Thresholds(ta, ta, tv, tv))
            assert sw["f1"][i, j] == pytest.approx(r["f1"])
            assert sw["precision"][i, j] == pytest.approx(r["precision"])


def test_platt_recovers_known_parameters():
    rng = np.random.default_rng(0)
    z = rng.normal(-9, 1.5, 200_000)
    y = (rng.random(z.shape) < cb.sigmoid(1.7 * z + 12)).astype(float)
    a, b, hist = cb.fit_platt(z.reshape(-1, 1), y.reshape(-1, 1), 1.0, 0.0)
    assert a[0] == pytest.approx(1.7, abs=0.05)
    assert b[0] == pytest.approx(12, abs=0.5)
    losses = [h["loss"] for h in hist]
    assert all(l1 <= l0 + 1e-12 for l0, l1 in itertools.pairwise(losses))  # never goes up


def test_per_class_shrinkage_limits():
    z, t = synthetic(n=300, c=12)
    x, y = z["A"] - z["A"].mean(), t[..., 0]
    ga, gb, _ = cb.fit_platt(x.reshape(-1, 1), y.reshape(-1, 1))
    a_hi, b_hi, _ = cb.fit_platt(x, y, ga[0], gb[0], prior=(ga[0], gb[0]), strength=1e7)
    np.testing.assert_allclose(a_hi, ga[0], atol=1e-3)  # infinite shrinkage = the global fit
    np.testing.assert_allclose(b_hi, gb[0], atol=1e-3)
    a_lo, b_lo, _ = cb.fit_platt(x, y, ga[0], gb[0], prior=(ga[0], gb[0]), strength=0.0)
    for k in range(3):  # no shrinkage = a separate fit per class
        ak, bk, _ = cb.fit_platt(x[:, k : k + 1], y[:, k : k + 1], ga[0], gb[0])
        assert a_lo[k] == pytest.approx(ak[0], rel=1e-4)
        assert b_lo[k] == pytest.approx(bk[0], rel=1e-4)


def test_rank_thresholds_match_ranks():
    z, _ = synthetic(n=50, c=30)
    r = cb.ranks_within_clip(z["A"])
    assert (np.sort(r, axis=1) == np.arange(1, 31)).all()
    assert (np.take_along_axis(z["A"], np.argsort(r, axis=1), 1) == -np.sort(-z["A"], axis=1)).all()
    s = cb.rank_score(r, 30)
    for k in (1, 3, 10, 29):
        th = cb.rank_threshold(k, 30)
        assert ((s >= th) == (r <= k)).all()
        assert cb.rank_from_threshold(th, 30) == k


def test_clip_norm_ignores_per_clip_affine_changes():
    z, t = synthetic()
    train, val = split(z, t)
    cal, _ = cb.fit("clip_norm", train["z"], {"A": train["targets"][..., 0], "V": train["targets"][..., 1]})
    rng = np.random.default_rng(3)
    za = val["z"]["A"]
    za2 = za * rng.uniform(0.5, 2, (len(za), 1)) + rng.normal(0, 3, (len(za), 1))
    np.testing.assert_allclose(cal.score(za, "A"), cal.score(za2, "A"), atol=1e-10)


def _same_order(x, y, axis):
    """Is the order of x along `axis` the same as the order of y (for every row / column)?"""
    ox, oy = np.argsort(x, axis=axis, kind="stable"), np.argsort(y, axis=axis, kind="stable")
    return bool((ox == oy).all())


def test_which_order_each_method_keeps():
    z, t = synthetic()
    train, val = split(z, t)
    y = {"A": train["targets"][..., 0], "V": train["targets"][..., 1]}
    yv = {"A": val["targets"][..., 0], "V": val["targets"][..., 1]}
    za = val["z"]["A"]
    scores = {m: cb.fit(m, train["z"], y, val["z"], yv, log=lambda s: None)[0].score(za, "A")
              for m in cb.METHODS}
    assert _same_order(scores["global"], za, axis=1) and _same_order(scores["global"], za, axis=0)
    assert _same_order(scores["per_class"], za, axis=0)          # across clips, per class
    assert not _same_order(scores["per_class"], za, axis=1)      # within a clip it can reorder classes
    for m in ("rank", "clip_norm"):
        assert _same_order(scores[m], za, axis=1)                # within a clip
        assert not _same_order(scores[m], za, axis=0)            # across clips it changes


@pytest.mark.parametrize("method", ["raw", *cb.METHODS])
def test_fit_and_evaluate_end_to_end(method):
    z, t = synthetic()
    train, val = split(z, t)
    rec = cb.fit_and_evaluate(method, train, val, log=lambda s: None)
    rec = json.loads(json.dumps(rec))  # JSON round trip, as on disk
    cal = cb.calibration_of(rec)
    th = cal.thresholds
    assert 0 <= th["audible_high"] <= 1 and 0 <= th["visible_high"] <= 1
    m = rec["val"]["metrics"]
    assert m["tuned_f1"] == pytest.approx(th["f1"], rel=1e-5)     # the tuned rule really scores this
    assert m["tuned_f1"] == pytest.approx(m["best_f1_f1"], rel=1e-5)  # and it is the best grid point
    assert rec["val"]["band"][0]["kept"] == 1.0                   # no band, no skipped clips
    codes = cal.decide(val["z"]["A"], val["z"]["V"])
    s_a, s_v = cal.scores(val["z"]["A"], val["z"]["V"])
    assert ((codes == OFF_CODE) == ((s_a >= th["audible_high"]) & (s_v < th["visible_high"]))).all()
    if method == "rank":
        assert 1 <= th["top_k"] <= 10
        assert (codes == OFF_CODE).sum(1).max() <= th["top_k"]
    else:
        assert m["nll_a"] > 0 and 0 <= m["ece_a"] <= 1


def test_calibration_beats_raw_probabilities():
    z, t = synthetic(n=2000)
    train, val = split(z, t)
    nll = {m: cb.fit_and_evaluate(m, train, val, log=lambda s: None)["val"]["metrics"]["nll_a"]
           for m in ("raw", "global", "per_class", "clip_norm")}
    assert nll["global"] < nll["raw"] / 2          # raw sigmoid(z) puts ~1e-4 on true labels
    assert nll["per_class"] < nll["global"]        # synthetic data has per-class offsets
    assert nll["clip_norm"] < nll["global"]        # ... and per-clip offsets


def test_results_round_trip(tmp_path):
    """write_results (cluster step 5) -> load_results (notebooks): same calibrations, same val scores."""
    z, t = synthetic(n=300, c=20)
    train, val = split(z, t)
    clips = [f"clip{i:03d}_000000" for i in range(len(val["targets"]))]
    classes = [f"class {k}" for k in range(20)]
    text = cb.write_results(tmp_path, train, val, clips, classes, {"encoder": "synthetic", "note": "test"},
                            log=lambda s: None)
    assert "| rank within clip (`rank`) |" in text and "test" in text
    R = cb.load_results(tmp_path)
    assert R["val"]["clips"] == clips and R["meta"]["classes"] == classes
    np.testing.assert_allclose(R["val"]["z_a"], val["z"]["A"], rtol=1e-6)  # float32 on disk
    for m in ("raw", *cb.METHODS):
        cal = cb.calibration_of(R[m])
        ev = cb.evaluate(cal, R["val"]["z_a"], R["val"]["z_v"], val["targets"])
        assert ev["metrics"]["tuned_f1"] == pytest.approx(R[m]["val"]["metrics"]["tuned_f1"], rel=1e-4)
    assert (tmp_path / "per_class_ap.csv").read_text().startswith("class,n_audible")


def test_band_widens_into_skipped_clips():
    z, t = synthetic(n=800)
    train, val = split(z, t)
    rec = cb.fit_and_evaluate("global", train, val, log=lambda s: None)
    kept = [b["kept"] for b in rec["val"]["band"]]
    assert kept[0] == 1.0 and kept[-1] < kept[0]
    assert all(k1 <= k0 for k0, k1 in itertools.pairwise(kept))
    cal = cb.calibration_of(rec)
    s_a, s_v = cal.scores(val["z"]["A"], val["z"]["V"])
    np.testing.assert_array_equal(decide_array(s_a, s_v, None, cb.band_rule(cal, 0.0)),
                                  decide_array(s_a, s_v, None, cal.rule()))
