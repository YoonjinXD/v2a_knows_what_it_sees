"""Which audible dev labels does the audio tagger miss, and why?

For every audible (A / AV), mappable label of the dev clips, under the chosen rule
(outputs/dev/threshold_choice.json, default "PANNs >= 0.1 or BEATs >= 0.5"):

  hit              one of its AudioSet classes fires
  below threshold  one of its AudioSet classes has a score, but under the rule
  no score         none of its AudioSet classes reaches even 0.01: the tagger does not hear it at all,
                   or the class map points to the wrong AudioSet classes

For each miss it lists what the tagger heard instead (top fired classes), which shows mapping gaps
(e.g. "playing erhu" heard as "Violin, fiddle").

    python analyze_misses.py --tagger-dir outputs/dev/audio_tagger --labels data/dev_subset/dev_labels.csv \
        --class-map data/class_map_vggsound_audioset.json --choice outputs/dev/threshold_choice.json \
        --out outputs/dev/miss_analysis.md
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from collections import Counter, defaultdict

from tune_threshold import load


def fire_rule(cfg: dict):
    mode = cfg.get("ensemble", "mean")
    if mode == "or":
        tp, tb = cfg["panns_threshold"], cfg["beats_threshold"]
        return lambda s: s["panns"] >= tp or s["beats"] >= tb, f"PANNs >= {tp} or BEATs >= {tb}"
    t = cfg.get("threshold", 0.3)
    if mode == "max":
        return lambda s: max(s["panns"], s["beats"]) >= t, f"max >= {t}"
    return lambda s: s["mean"] >= t, f"mean >= {t}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tagger-dir", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--class-map", required=True)
    ap.add_argument("--choice", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cfg = (json.load(open(args.choice))["tagger_config"] if args.choice and os.path.exists(args.choice)
           else {"ensemble": "or", "panns_threshold": 0.1, "beats_threshold": 0.5})
    fire, rule_name = fire_rule(cfg)
    cmap, _, _, clips = load(args.tagger_dir, args.labels, args.class_map)

    rows = [r for r in csv.DictReader(open(args.labels)) if r["video_id"] in clips]
    meta = {r["video_id"]: r for r in rows}
    items, unmapped = [], Counter()
    for r in rows:
        if r["modality"] not in ("A", "AV"):
            continue
        label, cid = r["label"], r["video_id"]
        if not cmap[label]:
            unmapped[label] += 1
            continue
        scores = {s["label"]: s for s in clips[cid]}
        mine = [scores[a] for a in cmap[label] if a in scores]
        best = max(mine, key=lambda s: max(s["panns"], s["beats"]), default=None)
        if any(fire(s) for s in mine):
            status = "hit"
        elif best is not None:
            status = "below threshold"
        else:
            status = "no score"
        heard = [s for s in clips[cid] if fire(s)]
        heard.sort(key=lambda s: -max(s["panns"], s["beats"]))
        items.append({"clip": cid, "label": label, "modality": r["modality"], "status": status,
                      "best": best, "heard": [s["label"] for s in heard[:4]]})

    n = len(items)
    by_status = Counter(i["status"] for i in items)
    L = [f"# Audio tagger misses on the dev subset", "",
         f"Rule: `{rule_name}`. Audible, mappable labels: **{n}** "
         f"(plus {sum(unmapped.values())} audible labels with no AudioSet class, not scored).", "",
         "| Outcome | Labels | Share |", "|---|---|---|"]
    for s in ("hit", "below threshold", "no score"):
        L.append(f"| {s} | {by_status[s]} | {by_status[s] / n:.1%} |")

    # Slices: on-screen vs off-screen, and the meta flags
    L += ["", "## Recall by slice", "", "| Slice | Labels | Recall | Below threshold | No score |", "|---|---|---|---|---|"]

    def slice_row(name, sel):
        if not sel:
            return
        c = Counter(i["status"] for i in sel)
        L.append(f"| {name} | {len(sel)} | {c['hit'] / len(sel):.2f} | {c['below threshold']} | {c['no score']} |")

    slice_row("on-screen (AV)", [i for i in items if i["modality"] == "AV"])
    slice_row("off-screen (A only)", [i for i in items if i["modality"] == "A"])
    for flag in ("background_music", "voice_over", "static_image"):
        slice_row(f"clip has {flag}", [i for i in items if meta[i["clip"]][flag] == "True"])
        slice_row(f"clip without {flag}", [i for i in items if meta[i["clip"]][flag] != "True"])

    # Per class
    per = defaultdict(list)
    for i in items:
        per[i["label"]].append(i)
    worst = sorted(per.items(), key=lambda kv: (-sum(x["status"] != "hit" for x in kv[1]), kv[0]))
    L += ["", "## Classes missed most often", "",
          "| VGGSound class | Missed / total | Below thr. | No score | AudioSet classes in the map |", "|---|---|---|---|---|"]
    for label, its in worst:
        miss = [x for x in its if x["status"] != "hit"]
        if not miss:
            continue
        c = Counter(x["status"] for x in miss)
        L.append(f"| {label} | {len(miss)} / {len(its)} | {c['below threshold']} | {c['no score']} | "
                 f"{', '.join(cmap[label])} |")

    # What the tagger heard instead
    L += ["", "## Every miss: best score of its own classes, and what fired instead", "",
          "| Clip | Label | Mod. | Outcome | Best own class (PANNs / BEATs) | Fired instead |", "|---|---|---|---|---|---|"]
    for i in sorted(items, key=lambda x: (x["status"], x["label"])):
        if i["status"] == "hit":
            continue
        b = i["best"]
        own = f"{b['label']} ({b['panns']:.2f} / {b['beats']:.2f})" if b else "—"
        L.append(f"| {i['clip']} | {i['label']} | {i['modality']} | {i['status']} | {own} | "
                 f"{', '.join(i['heard']) or '—'} |")

    L += ["", "## Audible labels with no AudioSet class (not scored)", ""]
    L += [f"- {k}: {v}" for k, v in unmapped.most_common()]

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    open(args.out, "w").write("\n".join(L) + "\n")
    print("\n".join(L[:40]))


if __name__ == "__main__":
    main()
