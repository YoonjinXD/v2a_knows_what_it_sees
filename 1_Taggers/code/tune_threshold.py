"""Pick the audio tagger's threshold on the dev subset (clip-level, against VGGSounder labels).

Reads the audio tagger outputs of the dev clips (their "clip_scores": per AudioSet class, the best
score held for min_dur), scores a small fixed grid of rules, and picks one with a rule fixed in advance:

    highest F2 (recall weighted 4x over precision); ties -> higher precision.

Recall is favoured because a sound the tagger misses never reaches the judge, while a false alarm can
still be rejected there by the captioner and the video tags.

Scoring (clip level; VGGSounder has no timestamps):
  - Ground truth: a clip's labels with modality A or AV (audible). V-only labels are not audible.
  - VGGSound -> AudioSet via data/class_map_vggsound_audioset.json. Labels with no AudioSet match are
    left out (counted separately).
  - Recall: share of audible, mappable labels for which at least one of their AudioSet classes fires.
  - Precision: of the fired AudioSet classes that belong to some VGGSound class, the share that belong
    to one of the clip's audible labels. Classes outside the mapping (e.g. "Music") are not scored.

    python tune_threshold.py --tagger-dir outputs/dev/audio_tagger --labels data/dev_subset/dev_labels.csv \
        --class-map data/class_map_vggsound_audioset.json --out outputs/dev/threshold_choice
Writes <out>.md (table) and <out>.json (chosen setting).
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
from collections import defaultdict

GRID = [0.1, 0.15, 0.2, 0.25, 0.3]
OR_PANNS = [0.1, 0.15, 0.2, 0.3]
OR_BEATS = [0.2, 0.3, 0.4, 0.5]


def rules():
    """(name, settings, fire(scores) -> bool). Fixed before looking at any result."""
    out = []
    for t in GRID:
        out.append((f"mean >= {t}", {"ensemble": "mean", "threshold": t}, lambda s, t=t: s["mean"] >= t))
    for t in GRID:
        out.append((f"max >= {t}", {"ensemble": "max", "threshold": t},
                    lambda s, t=t: max(s["panns"], s["beats"]) >= t))
    for tp in OR_PANNS:
        for tb in OR_BEATS:
            out.append((f"PANNs >= {tp} or BEATs >= {tb}",
                        {"ensemble": "or", "panns_threshold": tp, "beats_threshold": tb},
                        lambda s, tp=tp, tb=tb: s["panns"] >= tp or s["beats"] >= tb))
    return out


def reference_rules():
    """Shown for comparison only, never chosen."""
    return [(f"PANNs alone >= {t}", None, lambda s, t=t: s["panns"] >= t) for t in (0.2, 0.3)] + \
           [(f"BEATs alone >= {t}", None, lambda s, t=t: s["beats"] >= t) for t in (0.3, 0.5)]


def load(tagger_dir, labels_csv, map_json):
    cmap = json.load(open(map_json))["map"]
    scored = {a for v in cmap.values() for a in v}
    truth = defaultdict(set)
    for r in csv.DictReader(open(labels_csv)):
        if r["modality"] in ("A", "AV"):
            truth[r["video_id"]].add(r["label"])
    clips = {}
    for p in sorted(glob.glob(os.path.join(tagger_dir, "*.events.json"))):
        d = json.load(open(p))
        cid = d.get("clip_id") or os.path.basename(p).split(".events.json")[0]
        if "clip_scores" not in d:
            raise SystemExit(f"{p} has no clip_scores: rerun the audio tagger with the current audio_tagger.py")
        clips[cid] = d["clip_scores"]
    return cmap, scored, truth, clips


def evaluate(fire, cmap, scored, truth, clips):
    hits = n_true = tp = fp = n_fired = 0
    for cid, scores in clips.items():
        fired = {s["label"] for s in scores if fire(s)}
        n_fired += len(fired)
        labels = [l for l in truth.get(cid, ()) if cmap[l]]
        evidence = {a for l in labels for a in cmap[l]}
        n_true += len(labels)
        hits += sum(1 for l in labels if fired & set(cmap[l]))
        tp += len(fired & evidence)
        fp += len((fired & scored) - evidence)
    r = hits / n_true if n_true else 0.0
    p = tp / (tp + fp) if tp + fp else 0.0
    f2 = 5 * p * r / (4 * p + r) if p + r else 0.0
    return {"recall": r, "precision": p, "f2": f2, "fired_per_clip": n_fired / max(1, len(clips))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tagger-dir", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--class-map", required=True)
    ap.add_argument("--out", required=True, help="output path without extension")
    args = ap.parse_args()

    cmap, scored, truth, clips = load(args.tagger_dir, args.labels, args.class_map)
    missing = [c for c in truth if c not in clips]
    all_labels = [l for c in clips for l in truth.get(c, ())]
    n_unmapped = sum(1 for l in all_labels if not cmap[l])

    rows = [(name, cfg, evaluate(fire, cmap, scored, truth, clips)) for name, cfg, fire in rules()]
    best = max(rows, key=lambda r: (round(r[2]["f2"], 6), r[2]["precision"]))
    refs = [(name, cfg, evaluate(fire, cmap, scored, truth, clips)) for name, cfg, fire in reference_rules()]

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    lines = [
        "# Audio tagger threshold, chosen on the dev subset",
        "",
        f"- Dev clips scored: **{len(clips)}** (labels for {len(truth)}; {len(missing)} labelled clips without tagger output)",
        f"- Audible labels: {len(all_labels)}, of which {len(all_labels) - n_unmapped} map to AudioSet "
        f"({n_unmapped} have no AudioSet class and are left out)",
        "- Rule fixed in advance: highest F2, ties broken by precision.",
        f"- **Chosen: `{best[0]}`**  (recall {best[2]['recall']:.3f}, precision {best[2]['precision']:.3f}, "
        f"F2 {best[2]['f2']:.3f})",
        "",
        "| Rule | Recall | Precision | F2 | AudioSet classes fired / clip |",
        "|---|---|---|---|---|",
    ]
    for name, _, m in rows:
        mark = " **(chosen)**" if name == best[0] else (" (pilot setting)" if name == "mean >= 0.3" else "")
        lines.append(f"| {name}{mark} | {m['recall']:.3f} | {m['precision']:.3f} | {m['f2']:.3f} | {m['fired_per_clip']:.1f} |")
    lines += ["", "For comparison only (not candidates):", "", "| Rule | Recall | Precision | F2 | Fired / clip |", "|---|---|---|---|---|"]
    for name, _, m in refs:
        lines.append(f"| {name} | {m['recall']:.3f} | {m['precision']:.3f} | {m['f2']:.3f} | {m['fired_per_clip']:.1f} |")
    lines += ["", "Scores are clip level: a class fires if it stays above threshold for at least min_dur. "
              "For max and or rules each model's sustained score is taken separately, a close approximation."]
    open(args.out + ".md", "w").write("\n".join(lines) + "\n")
    json.dump({"chosen_rule": best[0], "tagger_config": best[1], "metrics": best[2],
               "dev_clips": len(clips)}, open(args.out + ".json", "w"), indent=2)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
