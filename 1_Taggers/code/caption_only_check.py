"""How many caption-only sounds (evidence == "caption") are really off-screen? Analysis only.

A caption-only sound has no AudioSet labels, so evaluate.py cannot place it in a VGGSound class. This script
matches the sound's free-text name to the clip's own VGGSounder labels by shared keywords (with a small
synonym list), then counts how many land on an off-screen label (modality A) and whether a tagger-based sound
already covered that pair. Keyword matching is approximate: check the printed samples.

    python code/caption_only_check.py --judge-dir outputs/test/llm_judge_tagger_caption_video \
        --tagger-dir outputs/test/audio_tagger --ids data/test_ids.txt --out outputs/test/eval/analysis_caption_only/caption_only
"""
import argparse
import collections
import csv
import glob
import json
import os
import random
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluate import build, load_labels  # noqa: E402

GENERIC = {"sound", "sounds", "noise", "generic", "some", "background", "distant", "loud", "soft", "faint", "low",
           "high", "the", "a", "an", "of", "and", "on", "in", "with", "or", "etc", "playing", "people", "person",
           "general", "ambient", "ambience", "various", "other", "small", "large", "heavy", "light", "short",
           "brief", "repeated", "occasional", "multiple", "possible", "unidentified", "unknown", "like", "type",
           "effect", "effects", "audio", "running", "calling", "call"}
# Word -> shared key. Applied after a crude stem.
SYN = {
    "speak": "speech", "speech": "speech", "talk": "speech", "voice": "speech", "conversation": "speech",
    "narration": "speech", "narrator": "speech", "chatter": "speech", "speaker": "speech", "dialogue": "speech",
    "whisper": "whisper", "laugh": "laugh", "laughter": "laugh", "giggl": "laugh", "chuckl": "laugh",
    "snigger": "laugh", "chirp": "chirp", "tweet": "chirp", "bird": "bird", "birdsong": "bird", "bark": "bark",
    "dog": "dog", "cry": "cry", "crying": "cry", "sob": "cry", "wail": "cry", "cheer": "cheer", "applaus": "clap",
    "clap": "clap", "car": "car", "vehicle": "car", "automobil": "car", "engin": "engine", "motor": "engine",
    "horn": "horn", "honk": "horn", "siren": "siren", "gun": "gun", "gunshot": "gun", "gunfir": "gun",
    "shoot": "gun", "explos": "explosion", "bang": "explosion", "firework": "explosion", "firecrack": "explosion",
    "water": "water", "splash": "water", "stream": "water", "waterfal": "water", "burbl": "water",
    "wave": "water", "ocean": "water", "sea": "water", "rain": "rain", "wind": "wind", "breez": "wind",
    "thunder": "thunder", "crowd": "crowd", "audienc": "crowd", "babbl": "babble", "baby": "baby",
    "infant": "baby", "child": "child", "kid": "child", "sing": "sing", "singer": "sing", "vocal": "sing",
    "song": "sing", "rap": "rap", "footstep": "footstep", "step": "footstep", "door": "door", "bell": "bell",
    "chime": "chime", "phone": "phone", "telephon": "phone", "ring": "ring", "beep": "beep", "alarm": "alarm",
    "fan": "fan", "helicopt": "helicopter", "airplan": "airplane", "plane": "airplane", "aircraft": "airplane",
    "jet": "airplane", "train": "train", "boat": "boat", "motorcycl": "motorcycle", "drum": "drum",
    "guitar": "guitar", "piano": "piano", "keyboard": "keyboard", "typ": "typing", "cat": "cat", "meow": "cat",
    "cough": "cough", "sneez": "sneeze", "scream": "scream", "shout": "shout", "yell": "shout",
    "whistl": "whistle", "hum": "hum", "fire": "fire", "crackl": "fire", "chicken": "chicken", "rooster": "chicken",
    "duck": "duck", "quack": "duck", "goos": "goose", "horse": "horse", "cow": "cattle", "cattl": "cattle",
    "moo": "cattle", "sheep": "sheep", "goat": "goat", "pig": "pig", "frog": "frog", "insect": "insect",
    "cricket": "cricket", "bee": "buzz", "buzz": "buzz", "fly": "buzz", "violin": "violin", "fiddl": "violin",
    "flute": "flute", "trumpet": "trumpet", "organ": "organ", "synth": "synthesizer", "synthes": "synthesizer",
    "eat": "eat", "chew": "eat", "crunch": "eat", "slurp": "slurp", "skateboard": "skateboard", "skid": "skid",
    "tire": "skid", "screech": "skid", "orchestra": "orchestra", "choir": "choir", "toilet": "toilet",
    "flush": "toilet", "vacuum": "vacuum", "blender": "blender", "lawn": "lawn", "mower": "lawn",
    "chainsaw": "chainsaw", "saw": "chainsaw", "hammer": "hammer", "drill": "drill", "printer": "printer",
}


def stem(w):
    for suf in ("ings", "ing", "ers", "er", "es", "s", "ed", "e"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            return w[: -len(suf)]
    return w


def keys(text):
    out = set()
    for w in re.findall(r"[a-z]+", text.lower()):
        if w in GENERIC:
            continue
        k = SYN.get(w) or SYN.get(stem(w)) or stem(w)
        if k not in GENERIC:
            out.add(k)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge-dir", required=True)
    ap.add_argument("--tagger-dir", required=True)
    ap.add_argument("--labels", default="data/vggsounder/metadata/vggsounder+background-music.csv")
    ap.add_argument("--classes", default="data/vggsounder/metadata/classes.csv")
    ap.add_argument("--class-map", default="data/class_map_vggsound_audioset.json")
    ap.add_argument("--ids", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    clips = open(args.ids).read().split()
    classes = pd.read_csv(args.classes).display_name.tolist()
    col = {c: j for j, c in enumerate(classes)}
    cmap = json.load(open(args.class_map))["map"]
    heard, off, _, _ = load_labels(args.labels, classes, clips)
    score = build(args.judge_dir, args.tagger_dir, classes, cmap, heard, clips, 0.5)[0]

    labels = collections.defaultdict(list)  # clip -> [(label, modality)]
    for r in csv.DictReader(open(args.labels)):
        labels[r["video_id"]].append((r["label"], r["modality"]))
    row = {c: i for i, c in enumerate(clips)}

    kind = collections.Counter()
    verdicts = collections.defaultdict(collections.Counter)
    samples = collections.defaultdict(list)
    new_pairs, covered_pairs = set(), set()
    for c in clips:
        judged = json.load(open(os.path.join(args.judge_dir, f"{c}.judge.json")))
        for s in judged["sounds"]:
            if s.get("evidence") != "caption":
                continue
            k = keys(s["name"])
            hits = [(lab, m) for lab, m in labels[c] if k & keys(lab)]
            mods = {m for _, m in hits}
            what = ("off-screen label (A)" if "A" in mods else
                    "on-screen label (AV/V)" if mods else "no label of the clip")
            kind[what] += 1
            verdicts[what][s["verdict"]] += 1
            samples[what].append(f"{c} | {s['name']!r} -> {[lab for lab, _ in hits] or [lab for lab, _ in labels[c]]}")
            for lab, m in hits:
                if m == "A" and lab in col:
                    pair = (c, lab)
                    (covered_pairs if score[row[c], col[lab]] > 0 else new_pairs).add(pair)

    covered_pairs -= new_pairs  # a pair is "new" only if no tagger sound reached it
    total = sum(kind.values())
    res = {"caption_only_sounds": total, "by_match": dict(kind),
           "verdicts_by_match": {k: dict(v) for k, v in verdicts.items()},
           "offscreen_pairs_total": int(off.sum()),
           "offscreen_pairs_hit_by_caption_only": len(new_pairs) + len(covered_pairs),
           "of_which_no_tagger_sound_scored_it": len(new_pairs),
           "of_which_already_scored_by_a_tagger_sound": len(covered_pairs)}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(res, open(args.out + ".json", "w"), indent=1)
    random.seed(0)
    with open(args.out + "_samples.txt", "w") as f:
        for what, rows in samples.items():
            f.write(f"## {what} ({len(rows)})\n")
            for line in random.sample(rows, min(40, len(rows))):
                f.write(line + "\n")
            f.write("\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
