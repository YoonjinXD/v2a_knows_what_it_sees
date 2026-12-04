"""Calibration of Stage 1 logits: four ways to turn per-class logits into scores the decision rule can read.

Written for v0 and used for v1 too (training/train.py runs it on the decoders' logits). v0 scores class c in
clip i with PE-AV's own match logit

    z_ic = emb_i · text_c · scale + bias          (scale ≈ 2.2, bias ≈ -10 for pe-av-large)

which sits around -12 .. -5, so sigmoid(z) is ~1e-5 .. 5e-3 and the rule's 0.7 / 0.3 thresholds never fire.
The *order* of the logits carries the signal, the scale does not. Each method keeps a different order:

  method      score s_ic                                  fit on train           order it keeps
  ---------   -----------------------------------------   --------------------   ------------------------------
  rank        (C - rank_ic) / (C - 1), rank within clip   nothing                within each clip
  global      sigmoid(a z + b), one (a, b)                2 numbers / modality   all of it (only the scale moves)
  per_class   sigmoid(a_c z + b_c), shrunk to global      2 x 309 / modality     within each class (across clips)
  clip_norm   sigmoid(a ẑ + b), ẑ = z-score within clip   2 numbers / modality   within each clip

Every method returns scores in [0, 1], higher = more likely, so the decision rule (inference/decision.py) and the
Stage 1 metrics (eval/metrics.py) apply unchanged. For rank the score is not a probability, and its thresholds
are also kept in rank units ("top_k", "v_rank").

Protocol: fit on train only (v1: on train videos held out of its training); per_class's shrinkage and every
method's decision thresholds are chosen on val; the test split is never touched. scripts/fit_calibration.py runs
it all for v0 on the cluster's cached embeddings.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from v2a_offscreen.eval.metrics import decision_outcome, offscreen_sweep, stage1_metrics
from v2a_offscreen.inference.decision import OFF_CODE, UNCERTAIN_CODE, Thresholds, decide_array

METHODS = ("rank", "global", "per_class", "clip_norm")
REFERENCE = "raw"  # sigmoid(z) as PE-AV gives it, for comparison only
MODALITIES = ("A", "V")
TITLES = {
    "raw": "raw PE-AV sigmoid(z)",
    "rank": "rank within clip",
    "global": "global Platt",
    "per_class": "per-class Platt",
    "clip_norm": "clip z-score + Platt",
}
STRENGTHS = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0)  # per_class shrinkage (pseudo-pairs)
RANK_TOP_K = tuple(range(1, 11))  # A: a class is audible if it is in the clip's top k
RANK_V_CUTOFFS = (1, 2, 3, 5, 7, 10, 15, 20, 30, 50, 75, 100, 150, 200, 250)  # V: visible if rank <= m


# ------------------------------------------------------------------ elementary transforms

def sigmoid(s: np.ndarray) -> np.ndarray:
    return np.exp(-np.logaddexp(0.0, -np.asarray(s, dtype=np.float64)))


def logit(p: np.ndarray | float) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-15, 1 - 1e-15)
    return np.log(p) - np.log1p(-p)


def bce(s: np.ndarray, y: np.ndarray) -> float:
    """Mean binary cross-entropy of logits s against 0/1 targets y."""
    s = np.asarray(s, dtype=np.float64)
    return float(np.mean(np.logaddexp(0.0, s) - y * s))


def ranks_within_clip(z: np.ndarray) -> np.ndarray:
    """(N, C) logits -> (N, C) int ranks 1..C within each clip (1 = highest logit; ties by class index)."""
    order = np.argsort(-z, axis=1, kind="stable")
    ranks = np.empty_like(order)
    np.put_along_axis(ranks, order, np.arange(1, z.shape[1] + 1)[None].repeat(len(z), 0), axis=1)
    return ranks


def rank_score(ranks: np.ndarray, n_classes: int) -> np.ndarray:
    """Rank 1 -> 1.0, rank C -> 0.0."""
    return (n_classes - np.asarray(ranks, dtype=np.float64)) / (n_classes - 1)


def rank_threshold(k: int, n_classes: int) -> float:
    """Score threshold equivalent to "rank <= k" (halfway to the next rank, so no float ties)."""
    return (n_classes - k - 0.5) / (n_classes - 1)


def rank_from_threshold(threshold: float, n_classes: int) -> int:
    """Inverse of rank_threshold."""
    return round(n_classes - 0.5 - threshold * (n_classes - 1))


def zscore_within_clip(z: np.ndarray) -> np.ndarray:
    """Standardise the C logits of each clip: (z - clip mean) / clip std."""
    z = np.asarray(z, dtype=np.float64)
    return (z - z.mean(1, keepdims=True)) / np.maximum(z.std(1, keepdims=True), 1e-8)


# ------------------------------------------------------------------ Platt fitting (Newton)

def fit_platt(
    x: np.ndarray,
    y: np.ndarray,
    a0: np.ndarray | float = 1.0,
    b0: np.ndarray | float = 0.0,
    prior: tuple[np.ndarray, np.ndarray] | None = None,
    strength: float = 0.0,
    max_iter: int = 100,
    tol: float = 1e-10,
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """Logistic fit p = sigmoid(a x + b), one (a, b) per column of x, by Newton's method with backtracking.

    x, y: (N, K). Minimises, for each column k,
        sum_i BCE(sigmoid(a_k x_ik + b_k), y_ik) + strength * ((a_k - pa_k)^2 + (b_k - pb_k)^2)
    with prior = (pa, pb) (strength = 0: plain maximum likelihood). Starts from (a0, b0).
    Returns a (K,), b (K,) and the history: one entry per iteration with the mean BCE per pair, and a, b when
    K == 1. Two parameters per column, so each step solves a 2x2 system exactly; it converges in a few steps.
    """
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    k = x.shape[1]
    a = np.broadcast_to(np.asarray(a0, np.float64), (k,)).copy()
    b = np.broadcast_to(np.asarray(b0, np.float64), (k,)).copy()
    pa, pb = (np.zeros(k), np.zeros(k)) if prior is None else (np.broadcast_to(prior[0], (k,)),
                                                               np.broadcast_to(prior[1], (k,)))
    lam = float(strength)

    def objective(a_, b_):
        s = x * a_ + b_
        data = (np.logaddexp(0.0, s) - y * s).sum(0)
        return data + lam * ((a_ - pa) ** 2 + (b_ - pb) ** 2), data

    f, data = objective(a, b)
    n_pairs = x.size

    def record(it):
        h = {"iter": it, "loss": float(data.sum() / n_pairs)}
        if k == 1:
            h.update(a=float(a[0]), b=float(b[0]))
        return h

    history = [record(0)]
    for it in range(1, max_iter + 1):
        p = sigmoid(x * a + b)
        r, w = p - y, p * (1 - p)
        ga = (r * x).sum(0) + 2 * lam * (a - pa)
        gb = r.sum(0) + 2 * lam * (b - pb)
        haa, hab, hbb = (w * x * x).sum(0) + 2 * lam, (w * x).sum(0), w.sum(0) + 2 * lam
        det = np.maximum(haa * hbb - hab**2, 1e-300)
        da, db = (hbb * ga - hab * gb) / det, (haa * gb - hab * ga) / det
        t = np.ones(k)
        f_new, data_new = objective(a - da, b - db)
        for _ in range(40):  # halve the step where the objective went up
            bad = f_new > f
            if not bad.any():
                break
            t = np.where(bad, t / 2, t)
            f_try, data_try = objective(a - t * da, b - t * db)
            f_new, data_new = np.where(bad, f_try, f_new), np.where(bad, data_try, data_new)
        t = np.where(f_new > f, 0.0, t)  # no descent found: stay
        f_new, data_new = np.where(t > 0, f_new, f), np.where(t > 0, data_new, data)
        a, b = a - t * da, b - t * db
        decrease = f - f_new
        f, data = f_new, data_new
        history.append(record(it))
        if np.all(decrease <= tol * np.maximum(1.0, np.abs(f))):
            break
    return a, b, history


# ------------------------------------------------------------------ the fitted object

class Calibration:
    """One fitted method: per-modality parameters plus decision thresholds (in score space).

    params[m] for m in "A", "V":
        raw / rank:          {}
        global / clip_norm:  {"a": float, "b": float}            p = sigmoid(a·x + b), x = z or ẑ
        per_class:           {"a": [C], "b": [C], "strength": λ}  p_c = sigmoid(a_c·z + b_c)
    thresholds: audible_high / audible_low / visible_high / visible_low (decision rule), plus top_k / v_rank for
    rank. Use to_dict / from_dict (JSON) to move it between the cluster and the notebooks.
    """

    def __init__(self, method: str, params: dict, thresholds: dict | None = None):
        if method not in (*METHODS, REFERENCE):
            raise ValueError(f"unknown method {method!r}")
        self.method, self.params, self.thresholds = method, params, dict(thresholds or {})

    @property
    def title(self) -> str:
        return TITLES[self.method]

    def transformed_input(self, z: np.ndarray) -> np.ndarray:
        """What the method looks at before its own fitted step: z, its within-clip rank, or its z-score."""
        z = np.atleast_2d(np.asarray(z, dtype=np.float64))
        if self.method == "rank":
            return ranks_within_clip(z)
        if self.method == "clip_norm":
            return zscore_within_clip(z)
        return z

    def score(self, z: np.ndarray, modality: str) -> np.ndarray:
        """(N, C) raw logits of one modality -> (N, C) scores in [0, 1]."""
        z = np.atleast_2d(np.asarray(z, dtype=np.float64))
        p = self.params.get(modality, {})
        if self.method == "raw":
            return sigmoid(z)
        if self.method == "rank":
            return rank_score(ranks_within_clip(z), z.shape[1])
        x = self.transformed_input(z)
        a, b = np.asarray(p["a"], np.float64), np.asarray(p["b"], np.float64)
        return sigmoid(x * a + b)

    def scores(self, z_a: np.ndarray, z_v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self.score(z_a, "A"), self.score(z_v, "V")

    def rule(self) -> Thresholds:
        t = self.thresholds
        return Thresholds(t["audible_high"], t["audible_low"], t["visible_high"], t["visible_low"])

    def decide(self, z_a: np.ndarray, z_v: np.ndarray, rule: Thresholds | None = None) -> np.ndarray:
        """Decision codes (N, C) (inference/decision.py: ON / OFF / ABSENT / UNCERTAIN) from raw logits."""
        s_a, s_v = self.scores(z_a, z_v)
        return decide_array(s_a, s_v, None, rule or self.rule())

    def to_dict(self) -> dict:
        return {"method": self.method, "params": _jsonable(self.params), "thresholds": _jsonable(self.thresholds)}

    @classmethod
    def from_dict(cls, d: dict) -> Calibration:
        return cls(d["method"], d["params"], d.get("thresholds"))


# ------------------------------------------------------------------ fitting each method

def fit(
    method: str,
    z_train: dict[str, np.ndarray],
    y_train: dict[str, np.ndarray],
    z_val: dict[str, np.ndarray] | None = None,
    y_val: dict[str, np.ndarray] | None = None,
    strengths: tuple[float, ...] = STRENGTHS,
    log=print,
) -> tuple[Calibration, dict]:
    """Fit one method on train. z_*[m], y_*[m]: (N, C) logits and 0/1 targets per modality m in "A", "V".

    per_class also needs val (it picks its shrinkage strength by val BCE). Returns the calibration (without
    thresholds; see tune_thresholds) and diagnostics per modality: how the fit went, for the notebooks.
    """
    params, diag = {}, {}
    for m in MODALITIES:
        z, y = np.asarray(z_train[m], np.float64), np.asarray(y_train[m], np.float64)
        d = {"base_rate": float(y.mean()), "loss_raw": bce(z, y), "loss_prior": _prior_loss(y)}
        if method == "raw":
            params[m] = {}
        elif method == "rank":
            params[m] = {}
            d.update(_rank_diagnostics(z, y))
        elif method == "global":
            center = float(z.mean())
            a, b, hist = fit_platt((z - center).reshape(-1, 1), y.reshape(-1, 1), 1.0, center)
            params[m] = _uncenter(a[0], b[0], center)
            d.update(center=center, history=_uncenter_history(hist, center), loss=hist[-1]["loss"],
                     histogram=_histogram(z, y))
        elif method == "clip_norm":
            zn = zscore_within_clip(z)
            a, b, hist = fit_platt(zn.reshape(-1, 1), y.reshape(-1, 1), 1.0, float(logit(y.mean())))
            params[m] = {"a": float(a[0]), "b": float(b[0])}
            clip_mean, clip_std = z.mean(1), z.std(1)
            d.update(history=hist, loss=hist[-1]["loss"], histogram=_histogram(zn, y),
                     clip_mean=_summary(clip_mean), clip_std=_summary(clip_std),
                     clip_stats_hist=_histogram2(clip_mean, clip_std))
        elif method == "per_class":
            if z_val is None or y_val is None:
                raise ValueError("per_class picks its shrinkage on val: pass z_val and y_val")
            zv, yv = np.asarray(z_val[m], np.float64), np.asarray(y_val[m], np.float64)
            center = float(z.mean())
            ga, gb, _ = fit_platt((z - center).reshape(-1, 1), y.reshape(-1, 1), 1.0, center)
            curve, fits = [], {}
            for lam in strengths:
                a, b, hist = fit_platt(z - center, y, ga[0], gb[0], prior=(ga[0], gb[0]), strength=lam)
                fits[lam] = (a, b, hist)
                curve.append({"strength": lam, "train_loss": hist[-1]["loss"],
                              "val_loss": bce((zv - center) * a + b, yv)})
                log(f"  per_class {m}: strength {lam:g}: train BCE {curve[-1]['train_loss']:.5f}, "
                    f"val BCE {curve[-1]['val_loss']:.5f}")
            best = min(curve, key=lambda r: r["val_loss"])["strength"]
            a, b, hist = fits[best]
            g = _uncenter(ga[0], gb[0], center)
            params[m] = {"a": a.tolist(), "b": (b - a * center).tolist(), "strength": best, "global": g}
            pos = y > 0.5
            d.update(center=center, strength_curve=curve, strength=best, history=hist, loss=hist[-1]["loss"],
                     global_params=g, n_pos=pos.sum(0).astype(int).tolist(),
                     mean_z_pos=_masked_mean(z, pos).tolist(), mean_z_neg=_masked_mean(z, ~pos).tolist(),
                     histogram=_histogram(z, y))
        else:
            raise ValueError(f"unknown method {method!r}")
        if method != "rank":
            cal = Calibration(method, {m: params[m]})
            d["reliability_raw"] = reliability(y, sigmoid(z))
            d["reliability"] = reliability(y, cal.score(z, m))
        diag[m] = d
    return Calibration(method, params), diag


def threshold_grids(cal: Calibration, s_a: np.ndarray, s_v: np.ndarray, n: int = 40):
    """Candidate thresholds for each modality, in score space.

    Probabilities: n values evenly spaced in log-odds between the median score and the 99.99th percentile, so
    every method (including raw sigmoid(z), whose values are tiny) gets the same resolution. Rank: the rank
    cutoffs RANK_TOP_K (A) and RANK_V_CUTOFFS (V).
    """
    if cal.method == "rank":
        c = s_a.shape[1]
        return (np.array([rank_threshold(k, c) for k in RANK_TOP_K]),
                np.array([rank_threshold(m, c) for m in RANK_V_CUTOFFS]))

    def grid(s):
        lo, hi = np.quantile(s, [0.05, 0.9999])
        return sigmoid(np.linspace(logit(lo), logit(hi), n))

    return grid(s_a), grid(s_v)


def tune_thresholds(cal: Calibration, z_a: np.ndarray, z_v: np.ndarray, targets: np.ndarray) -> dict:
    """Pick the hard thresholds with the best off-screen F1 on these (val) clips and store them in `cal`.

    Returns the whole sweep (precision / recall / F1 for every threshold pair) for plotting.
    """
    s_a, s_v = cal.scores(z_a, z_v)
    grid_a, grid_v = threshold_grids(cal, s_a, s_v)
    sw = offscreen_sweep(s_a, s_v, targets, grid_a, grid_v)
    i, j = np.unravel_index(int(np.argmax(sw["f1"])), sw["f1"].shape)
    ta, tv = float(sw["grid_a"][i]), float(sw["grid_v"][j])
    cal.thresholds = {"audible_high": ta, "audible_low": ta, "visible_high": tv, "visible_low": tv,
                      "f1": float(sw["f1"][i, j]), "precision": float(sw["precision"][i, j]),
                      "recall": float(sw["recall"][i, j])}
    if cal.method == "rank":
        c = s_a.shape[1]
        cal.thresholds.update(top_k=rank_from_threshold(ta, c), v_rank=rank_from_threshold(tv, c), n_classes=c)
    return sw


def band_rule(cal: Calibration, width: float) -> Thresholds:
    """The tuned thresholds widened into an uncertain band of half-width `width` (in log-odds; for rank, in
    log-rank on V only, because a band in A ranks would hold some class in every clip and skip them all)."""
    t = cal.thresholds
    if cal.method == "rank":
        m, c = t["v_rank"], t["n_classes"]
        m_on, m_off = max(1, round(m * np.exp(-width))), round(m * np.exp(width))
        return Thresholds(t["audible_high"], t["audible_low"], rank_threshold(m_on, c),
                          rank_threshold(min(m_off, c - 1), c))
    ta, tv = logit(t["audible_high"]), logit(t["visible_high"])
    return Thresholds(float(sigmoid(ta + width)), float(sigmoid(ta - width)),
                      float(sigmoid(tv + width)), float(sigmoid(tv - width)))


def kept_clip_outcome(codes: np.ndarray, targets: np.ndarray) -> dict[str, float]:
    """Off-screen calls when clips with any uncertain class are skipped (the project's rule).

    precision: among off-screen calls in kept clips; recall: of all true off-screen pairs; kept: fraction of
    clips not skipped."""
    off_true = (targets[..., 0] > 0.5) & (targets[..., 1] < 0.5)
    kept = ~(codes == UNCERTAIN_CODE).any(1)
    called = (codes == OFF_CODE) & kept[:, None]
    tp = int((called & off_true).sum())
    return {"precision": tp / max(int(called.sum()), 1), "recall": tp / max(int(off_true.sum()), 1),
            "kept": float(kept.mean()), "calls": int(called.sum())}


BAND_WIDTHS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)


def evaluate(cal: Calibration, z_a: np.ndarray, z_v: np.ndarray, targets: np.ndarray,
             slices: dict[str, np.ndarray] | None = None) -> dict:
    """Everything the notebooks and the summary report for one method on one split (val)."""
    s_a, s_v = cal.scores(z_a, z_v)
    grid_a, grid_v = threshold_grids(cal, s_a, s_v)
    m = stage1_metrics(s_a, s_v, targets, slices, grid_a=grid_a, grid_v=grid_v)
    a_true, v_true = targets[..., 0] > 0.5, targets[..., 1] > 0.5
    m["lrap_a"], m["lrap_v"] = _lrap(a_true, s_a), _lrap(v_true, s_v)
    if cal.method != "rank":
        m["nll_a"], m["nll_v"] = bce(logit(s_a), a_true), bce(logit(s_v), v_true)
        rel_a, rel_v = reliability(a_true, s_a), reliability(v_true, s_v)
        m["ece_a"], m["ece_v"] = rel_a["ece"], rel_v["ece"]
    out = {"metrics": m}
    if cal.thresholds:
        tuned = decision_outcome(s_a, s_v, targets, cal.rule())
        m.update({f"tuned_{k}": v for k, v in tuned.items() if isinstance(v, float)})
        out["band"] = [{"width": w, **kept_clip_outcome(decide_array(s_a, s_v, None, band_rule(cal, w)), targets)}
                       for w in BAND_WIDTHS]
    if cal.method != "rank":
        out["reliability"] = {"A": reliability(a_true, s_a), "V": reliability(v_true, s_v)}
    return out


def fit_and_evaluate(method: str, train: dict, val: dict, log=print, *,
                     strengths: tuple[float, ...] = STRENGTHS) -> dict:
    """train / val: {"z": {"A": (N, C), "V": (N, C)}, "targets": (N, C, 2)}, val may also hold "slices".

    Fit on train, tune on val, evaluate on val. Returns the JSON-ready record written per method."""
    y_tr = {"A": train["targets"][..., 0], "V": train["targets"][..., 1]}
    y_va = {"A": val["targets"][..., 0], "V": val["targets"][..., 1]}
    cal, diag = fit(method, train["z"], y_tr, val["z"], y_va, strengths=strengths, log=log)
    sweep = tune_thresholds(cal, val["z"]["A"], val["z"]["V"], val["targets"])
    ev = evaluate(cal, val["z"]["A"], val["z"]["V"], val["targets"], val.get("slices"))
    sweep = {k: sweep[k] for k in ("grid_a", "grid_v", "f1", "precision", "recall", "called")}
    return {"method": method, "title": cal.title, "calibration": cal.to_dict(),  # full precision
            "fit": _jsonable(diag, digits=6), "val": _jsonable({**ev, "sweep": sweep}, digits=6)}


# ------------------------------------------------------------------ results on disk

SUMMARY_KEYS = ["map_a", "map_v", "lrap_a", "lrap_v", "offscreen_ap", "offscreen_ap_given_audible",
                "tuned_f1", "tuned_precision", "tuned_recall", "nll_a", "nll_v", "ece_a", "ece_v"]


def write_results(out: str | Path, train: dict, val: dict, val_clips: list[str], classes: list[str], meta: dict,
                  log=print, *, strengths: tuple[float, ...] = STRENGTHS) -> str:
    """Fit, tune and evaluate every method; write the files the notebooks read (see scripts/fit_calibration.py).

    train / val as in fit_and_evaluate. meta: anything to record (encoder, prompts, commit...); these keys also
    change the summary's wording: title, logits (what z is), fit_on (what "train" is), raw_title, notebook.
    Returns the summary markdown."""
    import datetime

    import pandas as pd

    from v2a_offscreen.eval.report import per_class_table

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "val_logits.npz", clips=np.array(val_clips),
                        z_a=np.asarray(val["z"]["A"], np.float32), z_v=np.asarray(val["z"]["V"], np.float32))
    records = {}
    for method in (REFERENCE, *METHODS):
        rec = fit_and_evaluate(method, train, val, log=log, strengths=strengths)
        if method == REFERENCE and meta.get("raw_title"):
            rec["title"] = meta["raw_title"]  # e.g. "v1 σ(z)": the uncalibrated output of whatever made the logits
        records[method] = rec
        (out / f"{method}.json").write_text(json.dumps(rec))
        m = rec["val"]["metrics"]
        log(f"{method:10s} off-screen AP {m['offscreen_ap']:.3f}  tuned F1 {m['tuned_f1']:.3f}  "
            f"mAP A {m['map_a']:.3f} V {m['map_v']:.3f}  LRAP A {m['lrap_a']:.3f}")

    tables = []
    for method, rec in records.items():
        s_a, s_v = calibration_of(rec).scores(val["z"]["A"], val["z"]["V"])
        t = per_class_table(classes, s_a, s_v, val["targets"]).set_index("class")
        tables.append(t[["ap_a", "ap_v", "offscreen_ap_given_audible"]].add_suffix(f"[{method}]"))
    counts = t[["n_audible", "n_visible", "n_offscreen"]]
    pd.concat([counts, *tables], axis=1).reset_index().to_csv(out / "per_class_ap.csv", index=False)

    meta = {**meta, "train_clips": len(train["targets"]), "val_clips": len(val_clips), "classes": list(classes),
            "methods": list(records), "created": datetime.datetime.now().isoformat(timespec="seconds")}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    text = summary_markdown(records, meta)
    (out / "summary.md").write_text(text)
    return text


def summary_markdown(records: dict, meta: dict) -> str:
    from v2a_offscreen.eval.report import metrics_table

    rows = {f"{r['title']} (`{name}`)": r["val"]["metrics"] for name, r in records.items()}
    th_lines = []
    for name, r in records.items():
        t = r["calibration"]["thresholds"]
        if name == "rank":
            rule = f"audible = top {t['top_k']} in A; off-screen if V rank > {t['v_rank']}"
        else:
            rule = f"off-screen if A ≥ {t['audible_high']:.4g} and V < {t['visible_high']:.4g}"
        band = ", ".join(f"{b['width']:g}: {b['kept']:.0%} kept, P {b['precision']:.2f}"
                         for b in r["val"]["band"][1:4])
        th_lines.append(f"| `{name}` | {rule} | {band} |")
    params = []
    for name in ("global", "clip_norm"):
        if name in records:
            p = records[name]["calibration"]["params"]
            x = "ẑ" if name == "clip_norm" else "z"
            params.append(f"- `{name}`: A = sigmoid({p['A']['a']:.3f}·{x} {p['A']['b']:+.3f}), "
                          f"V = sigmoid({p['V']['a']:.3f}·{x} {p['V']['b']:+.3f})")
    if "per_class" in records:
        p = records["per_class"]["calibration"]["params"]
        params.append(f"- `per_class`: shrinkage strength A {p['A']['strength']:g}, V {p['V']['strength']:g} "
                      "(picked by val BCE)")
    note = [f"> **{meta['note']}**", ""] if meta.get("note") else []
    logits = meta.get("logits", "Raw v0 logits z = emb · text · scale + bias (template-mean prompts)")
    intro = (f"{logits}, turned into scores four ways (`src/v2a_offscreen/calibration.py`). Fitted on "
             f"{meta.get('fit_on', 'train')}; thresholds (and per_class's shrinkage) tuned on val, so the F1 values "
             "are optimistic. mAP: per-class AP across clips. LRAP: within-clip ranking of the true classes. "
             "NLL / ECE: calibration of the probabilities (lower is better; not defined for rank).")
    band_note = ("Band: the tuned thresholds widened by ±width in log-odds (rank: in log V-rank); clips with any "
                 "class in the band are skipped. Shown for widths 0.25 / 0.5 / 0.75.")
    footer = (f"Created {meta['created']} from commit {meta.get('git', '?')}. Per-class AP: `per_class_ap.csv`. "
              f"Figures: `{meta.get('notebook', 'notebooks/02_v0_zero_shot.ipynb')}`.")
    title = (f"# {meta.get('title', 'v0 calibration')}: {meta.get('model', meta.get('encoder', '?'))} (fit "
             f"{meta['train_clips']:,} → val {meta['val_clips']:,} clips)")
    lines = [
        title,
        "",
        *note,
        intro,
        "",
        *metrics_table(rows, SUMMARY_KEYS),
        "",
        "## Tuned decision rule and the uncertain band",
        "",
        band_note,
        "",
        "| method | tuned rule (best off-screen F1 on val) | band width: clips kept, precision |",
        "|---|---|---|",
        *th_lines,
        "",
        "## Fitted parameters",
        "",
        *params,
        "",
        footer,
        "",
    ]
    return "\n".join(lines)


def load_results(results_dir: str | Path) -> dict:
    """What scripts/fit_calibration.py wrote: {"meta", "val": {clips, z_a, z_v}, method: record, ...}."""
    d = Path(results_dir)
    if not (d / "meta.json").exists():
        raise FileNotFoundError(f"no calibration results in {d}: run cluster step 5 (scripts/fit_calibration.py)")
    out = {"dir": d, "meta": json.loads((d / "meta.json").read_text())}
    with np.load(d / "val_logits.npz", allow_pickle=False) as f:
        out["val"] = {"clips": [str(c) for c in f["clips"]], "z_a": f["z_a"].astype(np.float64),
                      "z_v": f["z_v"].astype(np.float64)}
    for name in (REFERENCE, *METHODS):
        p = d / f"{name}.json"
        if p.exists():
            out[name] = json.loads(p.read_text())
    return out


def calibration_of(record: dict) -> Calibration:
    return Calibration.from_dict(record["calibration"])


# ------------------------------------------------------------------ diagnostics helpers

def reliability(y: np.ndarray, p: np.ndarray, n_bins: int = 15, min_count: int = 1) -> dict:
    """Reliability diagram data: bins evenly spaced in log-odds (probabilities here span 1e-6 .. 0.9).

    Per bin: mean predicted probability, observed positive rate, count. ece: count-weighted |mean p - rate|."""
    y, p = np.ravel(y).astype(np.float64), np.clip(np.ravel(p).astype(np.float64), 1e-12, 1 - 1e-12)
    lo, hi = np.quantile(logit(p), [0.001, 1.0])
    edges = np.linspace(lo, hi + 1e-9, n_bins + 1)
    idx = np.clip(np.searchsorted(edges, logit(p), side="right") - 1, 0, n_bins - 1)
    count = np.bincount(idx, minlength=n_bins)
    sum_p = np.bincount(idx, weights=p, minlength=n_bins)
    sum_y = np.bincount(idx, weights=y, minlength=n_bins)
    ok = count >= min_count
    mean_p, rate = sum_p[ok] / count[ok], sum_y[ok] / count[ok]
    ece = float(np.sum(count[ok] * np.abs(mean_p - rate)) / count.sum())
    return {"mean_p": mean_p.tolist(), "rate": rate.tolist(), "count": count[ok].astype(int).tolist(),
            "edges": sigmoid(edges).tolist(), "ece": ece}


def _rank_diagnostics(z: np.ndarray, y: np.ndarray) -> dict:
    """How often the class at each within-clip rank is a true label (train), and recall within the top k."""
    ranks = ranks_within_clip(z)
    n, c = z.shape
    pos_at = np.bincount(ranks.ravel() - 1, weights=y.ravel(), minlength=c)
    return {"precision_at_rank": (pos_at / n).tolist(), "recall_at_k": (np.cumsum(pos_at) / max(y.sum(), 1)).tolist(),
            "labels_per_clip": float(y.sum() / n)}


def _histogram(x: np.ndarray, y: np.ndarray, bins: int = 60) -> dict:
    lo, hi = np.quantile(x, [0.0005, 1.0])
    edges = np.linspace(lo, hi, bins + 1)
    pos = y > 0.5
    return {"edges": edges.tolist(), "pos": np.histogram(x[pos], edges)[0].tolist(),
            "neg": np.histogram(x[~pos], edges)[0].tolist()}


def _histogram2(mean: np.ndarray, std: np.ndarray, bins: int = 30) -> dict:
    h, e1, e2 = np.histogram2d(mean, std, bins=bins)
    return {"counts": h.astype(int).tolist(), "mean_edges": e1.tolist(), "std_edges": e2.tolist()}


def _summary(x: np.ndarray) -> dict:
    q = np.quantile(x, [0.05, 0.5, 0.95])
    return {"mean": float(x.mean()), "std": float(x.std()), "q05": float(q[0]), "median": float(q[1]),
            "q95": float(q[2])}


def _masked_mean(z: np.ndarray, mask: np.ndarray) -> np.ndarray:
    return np.where(mask.sum(0) > 0, (z * mask).sum(0) / np.maximum(mask.sum(0), 1), np.nan)


def _prior_loss(y: np.ndarray) -> float:
    """BCE of predicting the base rate for every pair (the best constant)."""
    r = float(np.clip(y.mean(), 1e-12, 1 - 1e-12))
    return float(-(r * np.log(r) + (1 - r) * np.log(1 - r)))


def _uncenter(a: float, b: float, center: float) -> dict:
    """sigmoid(a (z - center) + b) == sigmoid(a z + (b - a center))."""
    return {"a": float(a), "b": float(b - a * center)}


def _uncenter_history(hist: list[dict], center: float) -> list[dict]:
    return [{**h, **_uncenter(h["a"], h["b"], center)} for h in hist]


def _lrap(y: np.ndarray, s: np.ndarray) -> float:
    """Label ranking AP over clips with at least one positive: are a clip's true classes on top of its list?"""
    from sklearn.metrics import label_ranking_average_precision_score

    keep = y.any(1)
    return float(label_ranking_average_precision_score(y[keep], s[keep])) if keep.any() else float("nan")


def _jsonable(x, digits: int | None = None):
    """Plain Python types for json.dumps; NaN -> None; floats to `digits` significant digits if given."""
    if isinstance(x, dict):
        return {str(k): _jsonable(v, digits) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v, digits) for v in x]
    if isinstance(x, np.ndarray):
        return _jsonable(x.tolist(), digits)
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (np.integer, int)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        if np.isnan(x):
            return None
        return float(f"{x:.{digits}g}") if digits else float(x)
    return x
