"""Place each judged sound in VGGSound classes with an LLM (replaces the AudioSet -> VGGSound class map).

Reads <judge-dir>/<clip>.judge.json, sends the clip's sounds (name, AudioSet labels, evidence, the judge's
reason) with the list of 309 VGGSound classes, and gets back up to MAX_CLASSES classes per sound, best first,
or none. Verdicts are not sent and not changed. See outputs/test/eval/step8_llm_mapping/preregistration_vgg_mapping.md.

Writes <out-dir>/<clip>.vgg.json and, at the end, <out-dir>/_all.json ({clip: [[classes of sound 0], ...]}),
which evaluate.py --vgg-classes reads. Resumable: finished clips are skipped.

    python map_to_vggsound.py --judge-dir outputs/test/llm_judge_tagger_caption_video \
        --classes classes.csv --out-dir outputs/test/vgg_map_tagger_caption_video --workers 16
"""
import argparse
import glob
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

MODEL, EFFORT, MAX_CLASSES, MAX_TOKENS = "claude-haiku-5-5", "low", 3, 4000

SYSTEM = """\
You map sounds to a fixed list of VGGSound class names. A pipeline has already listed the distinct sounds in
a short video clip; for each sound you get its short name, the AudioSet labels an audio tagger gave it (empty
if only an audio caption mentions it), where the evidence came from, and a note on why it was listed.

For each sound, choose the VGGSound classes, from the list below only, that an annotator would use to label
that sound in this clip. Give at most {k}, best first. Prefer one class; add more only when the sound really
fits several (e.g. "crowd cheering" -> "people cheering", "people crowd"). Give none when no class names this
sound (e.g. generic clicks, ticking, breathing, impacts). Use the note to pick between close classes (male or
female, which instrument, which animal). Return one entry per sound, in the given order, with its index.

VGGSound classes:
{classes}
"""


def schema(classes):
    entry = {"type": "object", "additionalProperties": False, "required": ["index", "classes"],
             "properties": {"index": {"type": "integer"},
                            "classes": {"type": "array", "items": {"type": "string", "enum": classes}}}}
    return {"type": "object", "additionalProperties": False, "required": ["sounds"],
            "properties": {"sounds": {"type": "array", "items": entry}}}


def clip_input(judged):
    return [{"index": i, "name": s["name"], "audioset_labels": s.get("audioset_labels", []),
             "evidence": s.get("evidence", "tagger"), "note": s.get("reason", "")}
            for i, s in enumerate(judged["sounds"])]


def write_json(path, data):
    with open(path + ".tmp", "w") as f:
        json.dump(data, f, indent=1, ensure_ascii=False)
    os.replace(path + ".tmp", path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--judge-dir", required=True)
    ap.add_argument("--classes", required=True, help="classes.csv with a display_name column (309 classes)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--ids", default=None, help="only these clips (default: every *.judge.json)")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--dry-run", action="store_true", help="print one request, call nothing")
    args = ap.parse_args()

    classes = pd.read_csv(args.classes).display_name.tolist()
    system = SYSTEM.format(k=MAX_CLASSES, classes="\n".join(classes))
    fmt = {"type": "json_schema", "schema": schema(classes)}
    os.makedirs(args.out_dir, exist_ok=True)
    clips = (open(args.ids).read().split() if args.ids else
             sorted(os.path.basename(p)[:-len(".judge.json")]
                    for p in glob.glob(os.path.join(glob.escape(args.judge_dir), "*.judge.json"))))
    out = lambda c: os.path.join(args.out_dir, f"{c}.vgg.json")  # noqa: E731
    todo = [c for c in clips if not os.path.exists(out(c))]
    print(f"[map] {len(clips)} clips, {len(todo)} to do -> {args.out_dir}", flush=True)

    def params(c):
        judged = json.load(open(os.path.join(args.judge_dir, f"{c}.judge.json")))
        return judged, {"model": MODEL, "max_tokens": MAX_TOKENS,
                        "system": [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
                        "output_config": {"effort": EFFORT, "format": fmt},
                        "messages": [{"role": "user", "content": json.dumps(clip_input(judged), ensure_ascii=False)}]}

    if args.dry_run:
        judged, p = params(todo[0] if todo else clips[0])
        print(p["messages"][0]["content"][:2000])
        print(f"system prompt: {len(system):,} chars; {len(judged['sounds'])} sounds")
        return

    import anthropic
    client = anthropic.Anthropic()

    def one(c):
        judged, p = params(c)
        n = len(judged["sounds"])
        if n == 0:
            write_json(out(c), {"clip_id": c, "classes": [], "usage": None})
            return True
        msg = client.messages.create(**p)
        if msg.stop_reason != "end_turn":
            raise RuntimeError(f"stop_reason={msg.stop_reason}")
        got = json.loads(next(b.text for b in msg.content if b.type == "text"))["sounds"]
        per_sound = [[] for _ in range(n)]
        for e in got:
            if 0 <= e["index"] < n and not per_sound[e["index"]]:
                per_sound[e["index"]] = list(dict.fromkeys(e["classes"]))[:MAX_CLASSES]
        write_json(out(c), {"clip_id": c, "settings": {"model": MODEL, "effort": EFFORT, "max_classes": MAX_CLASSES},
                            "names": [s["name"] for s in judged["sounds"]], "classes": per_sound,
                            "usage": {"input_tokens": msg.usage.input_tokens, "output_tokens": msg.usage.output_tokens,
                                      "cache_read": getattr(msg.usage, "cache_read_input_tokens", None)}})
        return True

    failed = 0
    with ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(one, c): c for c in todo}
        for i, fut in enumerate(as_completed(futures), 1):
            try:
                fut.result()
            except (anthropic.AuthenticationError, anthropic.PermissionDeniedError) as e:
                sys.exit(f"credentials rejected: {e}")
            except Exception as e:  # noqa: BLE001 - logged and retried on the next run
                failed += 1
                with open(os.path.join(args.out_dir, "_errors.jsonl"), "a") as f:
                    f.write(json.dumps({"clip_id": futures[fut], "error": str(e)[:500],
                                        "time": time.strftime("%Y-%m-%d %H:%M:%S")}) + "\n")
            if i % 50 == 0 or i == len(todo):
                print(f"[map] {i}/{len(todo)} done, {failed} failed", flush=True)

    done = {c: json.load(open(out(c)))["classes"] for c in clips if os.path.exists(out(c))}
    write_json(os.path.join(args.out_dir, "_all.json"), done)
    print(f"[map] {len(done)}/{len(clips)} clips mapped; {len(clips) - len(done)} missing (run again to retry)")


if __name__ == "__main__":
    main()
