"""Score the LLM judge's off-screen decisions with the same metrics as v2a_knows_what_it_sees.

The repo grades a table with one row per clip and one column per VGGSound class (309), where each cell holds an
off-screen score O in [0, 1] and the answer key says whether that (clip, class) pair is off-screen
(VGGSounder modality "A": heard, not seen). Metrics (same definitions as the repo's
scripts/share_metrics/measure_map_f1.py and src/v2a_offscreen/eval/metrics.py):

    map_off   mean over classes (with at least one off-screen pair) of the per-class average precision of O
    f1_off    precision / recall / F1 over all (clip, class) pairs of a yes/no decision

Our judge does not output that table, so this script builds it:

1. Class mapping. Each judged sound carries AudioSet labels. data/class_map_vggsound_audioset.json maps every
   VGGSound class to the AudioSet classes that count as evidence for it; inverted, a sound lands in every
   VGGSound class one of its AudioSet labels belongs to. Sounds with no AudioSet label (some caption-only
   sounds) and AudioSet labels outside the map (e.g. "Music") land nowhere; they are counted.
2. Score. O(clip, class) = max over the sounds landing there of  weight[verdict] * strength, where strength is
   the audio tagger's clip score ("mean" of PANNs and BEATs, best over the sound's AudioSet labels) and
   weight = off_screen 1, uncertain 0.5, on_screen / false_detection 0. A sound with no tagger score
   (caption-only) gets strength --missing-strength.
3. Decision for f1_off: the judge's own call (a cell is "yes" if a sound with remove=true lands there).
   No threshold is tuned for it. For reference the script also reports f1_off at the best threshold on O
   for these clips: tune that on dev only, then pass it to the test run with --threshold. On test, pass
   --no-threshold-search so that number (tuned on test itself) is not reported.

Diagnostics:
  - mapping_oracle: the same metrics if every sound landed only in the candidate classes that are really heard
    in the clip (A or AV), when there is at least one. It is the best a judge could do by picking the right
    VGGSound class among its candidates, so (oracle - plain) is what coarse mapping costs.
  - unmapped_share: off-screen pairs whose class has no AudioSet match (they can never be found).
  - clip-level background music / voice-over: VGGSounder flags these per clip, not per class, so they never
    appear in the table above. Predicted "yes" if the judge removes a music sound (resp. a speech sound).

    python evaluate.py --judge-dir outputs/dev/llm_judge_tagger_video --tagger-dir outputs/dev/audio_tagger \
        --labels data/dev_subset/dev_labels.csv --classes data/vggsounder/metadata/classes.csv \
        --class-map data/class_map_vggsound_audioset.json --out outputs/dev/eval_tagger_video

Writes <out>.json (all numbers) and <out>.md (summary table). Needs numpy, pandas, scikit-learn.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

WEIGHTS = {"off_screen": 1.0, "uncertain": 0.5, "on_screen": 0.0, "false_detection": 0.0}
MUSIC = {"Music", "Background music", "Musical instrument", "Song", "Theme music", "Soundtrack music"}
SPEECH_WORDS = ("speech", "speaking", "narration", "conversation", "voice")


# ---------- metrics (same definitions as the repo) ----------

def per_class_ap(y: np.ndarray, s: np.ndarray) -> np.ndarray:
    out = np.full(y.shape[1], np.nan)
    for c in range(y.shape[1]):
        if y[:, c].any():
            out[c] = average_precision_score(y[:, c], s[:, c])
    return out


def binary_scores(pred: np.ndarray, true: np.ndarray) -> dict:
    pred, true = np.ravel(pred).astype(bool), np.ravel(true).astype(bool)
    tp = int((pred & true).sum())
    fp, fn = int((pred & ~true).sum()), int((~pred & true).sum())
    p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {"f1": 2 * p * r / max(p + r, 1e-12), "precision": p, "recall": r,
            "correct": tp, "false_alarm": fp, "missed": fn}


def best_threshold(s: np.ndarray, y: np.ndarray) -> float:
    """The repo's exhaustive search: best F1 over every cut between two distinct scores."""
    s, y = np.ravel(s).astype(float), np.ravel(y).astype(bool)
    order = np.argsort(-s, kind="stable")
    s, y = s[order], y[order]
    keep = np.r_[s[:-1] > s[1:], True]
    called = np.arange(1, len(s) + 1)[keep]
    tp = np.cumsum(y)[keep]
    f1 = 2 * tp / (called + max(int(y.sum()), 1))
    b = int(np.argmax(f1))
    nxt = np.r_[s[1:], s[-1] - 1.0][keep]
    return float((s[keep][b] + nxt[b]) / 2)


# ---------- loading ----------

def clip_id(path: str, suffix: str) -> str:
    return os.path.basename(path)[: -len(suffix)]


def load_labels(labels_csv: str, classes: list[str], clips: list[str]):
    """(N, C) heard and off-screen answer keys, plus per-clip flags."""
    df = pd.read_csv(labels_csv)
    df = df[df.video_id.isin(clips)]
    row, col = {c: i for i, c in enumerate(clips)}, {c: j for j, c in enumerate(classes)}
    heard = np.zeros((len(clips), len(classes)), bool)
    off = np.zeros_like(heard)
    for r in df.itertuples():
        i, j = row[r.video_id], col[r.label]
        heard[i, j] |= r.modality in ("A", "AV")
        off[i, j] |= r.modality == "A"
    flags = df.groupby("video_id")[["background_music", "voice_over", "static_image"]].first()
    flags = flags.reindex(clips).fillna(False).astype(bool)
    missing = sorted(set(clips) - set(df.video_id))
    return heard, off, flags, missing


def tagger_strength(path: str) -> dict[str, float]:
    """AudioSet label -> best clip score; falls back to event confidences for outputs without clip_scores."""
    d = json.load(open(path))
    out: dict[str, float] = {}
    for c in d.get("clip_scores", []):
        out[c["label"]] = max(out.get(c["label"], 0.0), float(c["mean"]))
    for e in d.get("events", []):
        out[e["label"]] = max(out.get(e["label"], 0.0), float(e["confidence"]))
    return out


<<<<<<< Updated upstream
# ---------- building the score table ----------

def build(judge_dir, tagger_dir, classes, cmap, heard, clips, missing_strength):
=======
def tagger_floor_table(tagger_dir, classes, cmap, clips):
    """(N, C) tagger score per cell: best tagger strength among the AudioSet labels the class map links to it."""
    out = np.zeros((len(clips), len(classes)))
    for i, clip in enumerate(clips):
        path = os.path.join(tagger_dir, f"{clip}.events.json")
        if not os.path.exists(path):
            continue
        strength = tagger_strength(path)
        for j, vgg in enumerate(classes):
            vals = [strength[a] for a in cmap.get(vgg, []) if a in strength]
            if vals:
                out[i, j] = max(vals)
    return out


# ---------- building the score table ----------

def build(judge_dir, tagger_dir, classes, cmap, heard, clips, missing_strength, vgg_map=None):
    """vgg_map: optional {clip: [[VGGSound classes of sound 0], ...]} from map_to_vggsound.py; replaces cmap."""
>>>>>>> Stashed changes
    col = {c: j for j, c in enumerate(classes)}
    to_vgg: dict[str, list[int]] = defaultdict(list)
    for vgg, aset in cmap.items():
        for a in aset:
            to_vgg[a].append(col[vgg])

    n, C = len(clips), len(classes)
    score, decide = np.zeros((n, C)), np.zeros((n, C), bool)
    score_o, decide_o = np.zeros((n, C)), np.zeros((n, C), bool)
    music_removed, speech_removed = np.zeros(n, bool), np.zeros(n, bool)
    rank = {"off_screen": 4, "uncertain": 3, "on_screen": 2, "false_detection": 1}
    best = np.zeros((n, C), int)   # strongest verdict among the sounds landing in each cell (0 = none)
    stats = defaultdict(int)

    for i, clip in enumerate(clips):
        judge = json.load(open(os.path.join(judge_dir, f"{clip}.judge.json")))
        tpath = os.path.join(tagger_dir, f"{clip}.events.json")
        strength = tagger_strength(tpath) if os.path.exists(tpath) else {}
<<<<<<< Updated upstream
        for s in judge.get("sounds", []):
=======
        for k, s in enumerate(judge.get("sounds", [])):
>>>>>>> Stashed changes
            verdict, labels = s.get("verdict"), s.get("audioset_labels") or []
            stats[f"sounds[{verdict}]"] += 1
            removes = bool(s.get("remove"))
            if removes and (MUSIC & set(labels) or "music" in s.get("name", "").lower()):
                music_removed[i] = True
            if removes and ("Speech" in labels or any(w in s.get("name", "").lower() for w in SPEECH_WORDS)):
                speech_removed[i] = True

<<<<<<< Updated upstream
            cols = sorted({j for a in labels for j in to_vgg.get(a, [])})
=======
            if vgg_map is None:
                cols = sorted({j for a in labels for j in to_vgg.get(a, [])})
            else:
                mine = vgg_map[clip][k] if k < len(vgg_map[clip]) else []
                cols = sorted({col[x] for x in mine if x in col})
>>>>>>> Stashed changes
            if not cols:
                stats[f"unmapped_sounds[{verdict}]"] += 1
                continue
            known = [strength[a] for a in labels if a in strength]
            st = max(known) if known else missing_strength
            if not known:
                stats[f"no_tagger_score[{verdict}]"] += 1
            o = WEIGHTS.get(verdict, 0.0) * st
            best[i, cols] = np.maximum(best[i, cols], rank.get(verdict, 0))
            right = [j for j in cols if heard[i, j]]
            for target, dec, cs in ((score, decide, cols), (score_o, decide_o, right or cols)):
                target[i, cs] = np.maximum(target[i, cs], o)
                if removes:
                    dec[i, cs] = True
            stats["candidate_classes_total"] += len(cols)
            stats["mapped_sounds"] += 1
    return score, decide, score_o, decide_o, music_removed, speech_removed, dict(stats), best


def table_metrics(score, decide, off, threshold, search):
    m = {"map_off": float(np.nanmean(per_class_ap(off, score))),
         "f1_off[judge decision]": binary_scores(decide, off)}
    if search:
        t_best = best_threshold(score, off)
        m["f1_off[best threshold here]"] = {**binary_scores(score >= t_best, off), "threshold": t_best}
    if threshold is not None:
        m["f1_off[given threshold]"] = {**binary_scores(score >= threshold, off), "threshold": threshold}
    return m


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--judge-dir", required=True)
    ap.add_argument("--tagger-dir", required=True)
    ap.add_argument("--labels", required=True, help="VGGSounder labels (vggsounder+background-music.csv format)")
    ap.add_argument("--classes", required=True, help="classes.csv (309 VGGSound classes)")
    ap.add_argument("--class-map", required=True)
    ap.add_argument("--ids", default=None, help="clip ids to score (default: every *.judge.json)")
    ap.add_argument("--threshold", type=float, default=None, help="threshold on O tuned on dev (for test)")
    ap.add_argument("--no-threshold-search", action="store_true",
                    help="test split: do not report F1 at the best threshold found on these same clips")
    ap.add_argument("--missing-strength", type=float, default=0.5,
                    help="tagger strength for sounds the tagger never scored")
<<<<<<< Updated upstream
=======
    ap.add_argument("--vgg-classes", default=None,
                    help="_all.json from map_to_vggsound.py: place sounds in these classes instead of --class-map")
    ap.add_argument("--tagger-floor", type=float, default=0.0,
                    help="cells with judge score 0 get this x the tagger score (mAP only; 0 = off)")
>>>>>>> Stashed changes
    ap.add_argument("--out", required=True, help="output path without extension")
    args = ap.parse_args()

    classes = pd.read_csv(args.classes).display_name.tolist()
    cmap = json.load(open(args.class_map))["map"]
    judged = sorted(clip_id(p, ".judge.json") for p in glob.glob(os.path.join(glob.escape(args.judge_dir), "*.judge.json")))
    clips = open(args.ids).read().split() if args.ids else judged
    lost = sorted(set(clips) - set(judged))
    if lost:
        raise SystemExit(f"{len(lost)} clips have no judge output, e.g. {lost[:3]}")

<<<<<<< Updated upstream
=======
    vgg = json.load(open(args.vgg_classes)) if args.vgg_classes else None
    if vgg is not None and set(clips) - set(vgg):
        raise SystemExit(f"{len(set(clips) - set(vgg))} clips have no VGGSound mapping in {args.vgg_classes}")
>>>>>>> Stashed changes
    heard, off, flags, no_label = load_labels(args.labels, classes, clips)
    if no_label:
        raise SystemExit(f"{len(no_label)} clips have no labels in {args.labels}, e.g. {no_label[:3]}")
    score, decide, score_o, decide_o, music, speech, stats, best = build(
<<<<<<< Updated upstream
        args.judge_dir, args.tagger_dir, classes, cmap, heard, clips, args.missing_strength)
=======
        args.judge_dir, args.tagger_dir, classes, cmap, heard, clips, args.missing_strength, vgg)

    floor_stats = None
    if args.tagger_floor > 0:
        nonzero = score[score > 0]
        if nonzero.size and args.tagger_floor > nonzero.min():
            print(f"warning: floor {args.tagger_floor} can exceed the smallest judge score {nonzero.min():.4f}")
        T = args.tagger_floor * tagger_floor_table(args.tagger_dir, classes, cmap, clips)
        filled = (score == 0) & (T > 0)
        floor_stats = {"epsilon": args.tagger_floor, "cells_filled": int(filled.sum()),
                       "offscreen_pairs_filled": int((filled & off).sum()),
                       "smallest_judge_score": float(nonzero.min()) if nonzero.size else None}
        score = np.where(score == 0, T, score)
        score_o = np.where(score_o == 0, T, score_o)
>>>>>>> Stashed changes

    unmapped_cols = np.array([not cmap.get(c) for c in classes])
    res = {
        "clips": len(clips), "classes": len(classes), "offscreen_pairs": int(off.sum()),
        "unmapped_share": float(off[:, unmapped_cols].sum() / max(off.sum(), 1)),
<<<<<<< Updated upstream
=======
        "mapping": f"LLM ({args.vgg_classes})" if vgg is not None else f"class map ({args.class_map})",
        "tagger_floor": floor_stats,
>>>>>>> Stashed changes
        "weights": WEIGHTS, "missing_strength": args.missing_strength,
        "plain": table_metrics(score, decide, off, args.threshold, not args.no_threshold_search),
        "mapping_oracle": table_metrics(score_o, decide_o, off, args.threshold, not args.no_threshold_search),
        "clip_level": {"background_music": binary_scores(music, flags.background_music.values),
                       "voice_over": binary_scores(speech, flags.voice_over.values)},
        "f1_off[judge decision] by slice": {},
        "where_offscreen_pairs_go": {},
        "sound_stats": stats,
    }
    slices = {"voice_over": flags.voice_over.values, "background_music": flags.background_music.values,
              "static_image": flags.static_image.values,
              "none of these": ~(flags.voice_over.values | flags.background_music.values | flags.static_image.values)}
    for name, mask in slices.items():
        if mask.any():
            res["f1_off[judge decision] by slice"][name] = binary_scores(decide[mask], off[mask])["f1"]

<<<<<<< Updated upstream
=======
    if vgg is not None:  # the LLM can place sounds in any class
        unmapped_cols = np.zeros_like(unmapped_cols)
>>>>>>> Stashed changes
    # Where each true off-screen pair ends up: the strongest verdict among the sounds landing in its class.
    names = {4: "judge: off_screen (found)", 3: "judge: uncertain", 2: "judge: on_screen",
             1: "judge: false_detection", 0: "no judged sound lands in this class"}
    go = res["where_offscreen_pairs_go"]
    go["class has no AudioSet match"] = int(off[:, unmapped_cols].sum())
    for k, name in names.items():
        go[name] = int((off & ~unmapped_cols[None, :] & (best == k)).sum())

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(res, open(args.out + ".json", "w"), indent=2)

    search = not args.no_threshold_search

    def row(name, m):
        d = m["f1_off[judge decision]"]
        out = f"| {name} | {m['map_off']:.3f} | {d['f1']:.3f} | {d['precision']:.3f} | {d['recall']:.3f} |"
        if search:
            b = m["f1_off[best threshold here]"]
            out += f" {b['f1']:.3f} (t = {b['threshold']:.3f}) |"
        return out
    head = "| | mAP off | F1 off (judge) | precision | recall |" + (
        " F1 off (best threshold on these clips) |" if search else "")
    rule = "|---|---|---|---|---|" + ("---|" if search else "")
    lines = [f"# Off-screen evaluation: `{os.path.basename(os.path.normpath(args.judge_dir))}`", "",
             f"{len(clips)} clips, {len(classes)} classes, {int(off.sum())} off-screen pairs "
<<<<<<< Updated upstream
             f"({res['unmapped_share']:.1%} in classes with no AudioSet match, never findable).", "",
=======
             f"({res['unmapped_share']:.1%} in classes with no AudioSet match"
             + (", never findable)." if vgg is None else ").") + f" Sounds placed by {res['mapping']}."
             + (f" Tagger floor {args.tagger_floor} on cells the judge left at 0 (mAP only)." if floor_stats else ""), "",
>>>>>>> Stashed changes
             head, rule,
             row("plain mapping", res["plain"]), row("mapping oracle", res["mapping_oracle"]), ""]
    if args.threshold is not None:
        g = res["plain"]["f1_off[given threshold]"]
        lines += [f"F1 off at the given threshold {args.threshold}: {g['f1']:.3f}", ""]
    lines += ["Clip level (flags VGGSounder gives per clip, not per class):", "",
              "| | F1 | precision | recall |", "|---|---|---|---|"]
    for k, v in res["clip_level"].items():
        lines.append(f"| {k} | {v['f1']:.3f} | {v['precision']:.3f} | {v['recall']:.3f} |")
    lines += ["", "Where the off-screen pairs go (strongest verdict among the sounds landing in their class):", "",
              "| | pairs | share |", "|---|---|---|"]
    lines += [f"| {k} | {v} | {v / max(off.sum(), 1):.1%} |" for k, v in go.items()]
    lines += ["", "F1 off (judge) by clip slice: " +
              ", ".join(f"{k} {v:.3f}" for k, v in res["f1_off[judge decision] by slice"].items()), "",
              "Sounds: " + ", ".join(f"{k} {v}" for k, v in sorted(stats.items()))]
    open(args.out + ".md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
