"""Module 3: LLM Judge. Decide which detected sounds have no visible source, using the Claude API.

For each clip it reads the outputs of the three perception modules:

    audio tagger     <clip>.events.json                      (PANNs + BEATs events with timestamps)
    audio captioner  <clip>.audio_caption.<model>.json       (Audio Flamingo 3: caption, speech / music flags)
    video tagger     <clip>.video_tags.json                  (Qwen2.5-VL: visible sound sources, people, scene)

and asks Claude to list the distinct sounds in the clip, say for each one whether its source is on screen, and
give a short text prompt and time spans that SAM Audio (Module 4) can use to remove the off-screen ones.
It never reads dataset labels: the judge sees only what the perception modules produced.

Two variants (--variant), to measure what the audio captioner adds:

    tagger_video          audio tagger + video tagger
    tagger_caption_video  audio tagger + audio captioner + video tagger (default). The caption is cross-checked
                          against the tagger: a sound only the caption names is never removed, except speech and
                          music, which the captioner answers with dedicated yes/no questions.

Give each variant its own --out-dir.

Credentials: the script never contains a key. The Anthropic SDK reads ANTHROPIC_API_KEY from the environment
(or a profile from `ant auth login`). In Colab, store the key under Secrets (the key icon on the left) as
ANTHROPIC_API_KEY and run, before this script:

    from google.colab import userdata; import os
    os.environ["ANTHROPIC_API_KEY"] = userdata.get("ANTHROPIC_API_KEY")

Two ways to run (both resumable: clips that already have a <clip>.judge.json are skipped):

    # sync: one request per clip, results right away. Use it for a quick check on a few clips.
    python llm_judge.py --in-dir outputs/pilot --out-dir outputs/pilot/llm_judge --mode sync --limit 10

    # batch: Message Batches API, half the price, results usually within an hour (at most 24 h).
    # The first call submits the batch and saves its id in <out-dir>/_batch.json; run the same command
    # again (or add --wait) to collect the results.
    python llm_judge.py --in-dir outputs/test --out-dir outputs/test/llm_judge_tagger_caption_video --mode batch --wait

    # dry run: build the prompts and save them to <out-dir>/_dry_run/, without calling the API
    python llm_judge.py --in-dir outputs/test --out-dir /tmp/judge_check --dry-run --limit 3

--in-dir expects the layout written by run_inference.py (<in-dir>/audio_tagger, /audio_captioner,
/video_tagger). Use --tagger-dir / --caption-dir / --video-dir to point at other folders.

Each output records the model that answered, the prompt version and a hash of the prompt and schema, so
results from different settings can't be mixed silently: the script refuses to add to an output folder
that was made with another model, effort or prompt.

Requires: pip install anthropic
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

DEFAULT_MODEL = "claude-haiku-5-5"
# Models that accept the server-side refusal fallback (Claude Haiku 5.5 does not; batches never do).
FALLBACK_MODELS = {"claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5", "claude-fable-5-2", "claude-fable-5-1"}
DEFAULT_EFFORT = "medium"
MAX_TOKENS = 16000
PROMPT_VERSION = 2
CUSTOM_ID = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")   # what the Batches API accepts as custom_id

# Two pipelines, for an ablation of the audio captioner:
#   tagger_video          the judge sees the audio tagger and the video tagger
#   tagger_caption_video  it also sees the audio captioner and cross-checks it against the tagger
VARIANTS = ("tagger_video", "tagger_caption_video")
DEFAULT_VARIANT = "tagger_caption_video"

_INTRO = """\
You are the judge in a pipeline that removes off-screen sounds from short video clips (about 10 seconds).
Perception models have already analysed the clip. You get their outputs as JSON:

- audio_events: sound events from two audio taggers (PANNs and BEATs) with AudioSet labels, start and end
  times in seconds, and confidences (confidence = mean of the two models; panns_conf and beats_conf are each
  model's own score over the event). Labels overlap in the AudioSet hierarchy (e.g. "Speech" and
  "Male speech, man speaking" are the same sound). A short event that only one model hears weakly may be
  a false detection.
"""
_CAPTION_INPUT = """\
- audio_caption: an audio-language model's free description of the audio, and its yes/no answers on
  whether there is speech, whether it is a voice-over, whether there is music, and whether the music is a
  background score.
"""
_VIDEO_INPUT = """\
- video: a vision-language model's description of the frames: the scene, visible sound sources, people
  (and whether they speak or sing on screen), visible musical instruments, whether the video is a static
  image, and whether it has edited overlays. If it could not be parsed, you get its raw text instead.

Your task: list the distinct sounds in the clip and decide whether each one's source is visible.
"""
_MERGE_TAGGER_ONLY = """\
1. Merge tagger events that are the same sound (hierarchy duplicates, the same sound split into several
   events). Every sound you list must come from the audio events.
"""
_MERGE_WITH_CAPTION = """\
1. Merge tagger events that are the same sound (hierarchy duplicates, the same sound split into several
   events), and cross-check them with the caption. The caption is a free description and can name sounds
   that are not there, so weigh the two sources this way:
   - A sound that both the audio events and the caption support is well established.
   - A tagger sound the caption does not mention: judge it from the tagger confidences alone.
   - Speech or music that only the caption reports (from its yes/no answers): list it; it may be judged
     off-screen, for example a voice-over or a background score that the taggers missed.
   - Any other sound that only the caption mentions, with no audio event: list it with verdict
     "uncertain". It has no timing and may not be there, so it is never removed.
"""
_RULES = """\
2. For each sound, give one verdict:
   - "on_screen": a visible source produces it: a person speaking or singing on screen, a visible
     instrument being played, a visible vehicle, animal, machine or object, or ambient sound of the
     environment that is shown (wind or rain outdoors, a crowd that is in view, traffic on a visible street).
   - "off_screen": the sound is really there but nothing on screen produces it: narration or voice-over,
     music added in editing (a background score, or music while no instrument or performer is visible),
     sounds of animals, vehicles or people that are not shown, sound effects added in editing. When the
     video is a static image or a slideshow, a sound whose source is not depicted is off-screen.
   - "uncertain": the evidence conflicts or is too thin to decide.
   - "false_detection": the audio evidence is too weak or inconsistent to believe the sound is there
     (e.g. one brief, low-confidence event heard by only one of the two taggers).
3. Set remove = true only for "off_screen". Never remove "on_screen", "uncertain" or "false_detection":
   removing a real on-screen sound is worse than leaving an off-screen one.
4. For each sound give:
   - sam_prompt: a short lowercase noun phrase naming the sound as a text prompt for a source separation
     model (e.g. "background music", "man speaking", "dog barking", "car engine").
   - spans: the time spans where the sound is heard, from the audio events (merge overlapping ones).{span_extra}
   - audioset_labels: the tagger labels you merged into this sound{labels_extra}.
   - visible_source: what on screen produces it, or an empty string.
   - reason: one or two sentences citing the evidence.

Judge only from the given outputs. Be concrete and brief.
"""


def system_prompt(variant: str) -> str:
    if variant == "tagger_video":
        return _INTRO + _VIDEO_INPUT + _MERGE_TAGGER_ONLY + _RULES.format(span_extra="", labels_extra="")
    return (_INTRO + _CAPTION_INPUT + _VIDEO_INPUT + _MERGE_WITH_CAPTION + _RULES.format(
        span_extra="\n     For speech or music that only the caption reports, use the whole clip.",
        labels_extra=" (empty if only the caption reports it)"))


SPAN = {"type": "object", "additionalProperties": False, "required": ["start", "end"],
        "properties": {"start": {"type": "number"}, "end": {"type": "number"}}}


def schema(variant: str) -> dict:
    evidence = ["tagger"] if variant == "tagger_video" else ["tagger", "caption", "both"]
    sound = {
        "type": "object", "additionalProperties": False,
        "required": ["name", "audioset_labels", "evidence", "spans", "visible_source", "verdict", "remove",
                     "sam_prompt", "reason"],
        "properties": {
            "name": {"type": "string"},
            "audioset_labels": {"type": "array", "items": {"type": "string"}},
            "evidence": {"type": "string", "enum": evidence},
            "spans": {"type": "array", "items": SPAN},
            "visible_source": {"type": "string"},
            "verdict": {"type": "string", "enum": ["on_screen", "off_screen", "uncertain", "false_detection"]},
            "remove": {"type": "boolean"},
            "sam_prompt": {"type": "string"},
            "reason": {"type": "string"},
        },
    }
    return {"type": "object", "additionalProperties": False, "required": ["sounds", "notes"],
            "properties": {"sounds": {"type": "array", "items": sound}, "notes": {"type": "string"}}}


def prompt_sha(variant: str) -> str:
    return hashlib.sha256((system_prompt(variant) + json.dumps(schema(variant), sort_keys=True)).encode()
                          ).hexdigest()[:12]


# ---- inputs ---------------------------------------------------------------------------------------

def find_caption(caption_dir: str, clip: str, caption_model: str | None) -> str | None:
    pattern = f"{clip}.audio_caption.{caption_model}.json" if caption_model else f"{clip}.audio_caption.*.json"
    found = sorted(glob.glob(os.path.join(glob.escape(caption_dir), pattern)))
    if len(found) > 1:
        sys.exit(f"several captions for {clip} ({[os.path.basename(f) for f in found]}): pass --caption-model")
    return found[0] if found else None


def clip_inputs(args) -> tuple[dict[str, dict[str, str]], list[str]]:
    """Map every clip that has the module outputs its variant needs to its files; also list clips missing some."""
    tagged = {os.path.basename(p)[: -len(".events.json")]
              for p in glob.glob(os.path.join(glob.escape(args.tagger_dir), "*.events.json"))}
    files, incomplete = {}, []
    for clip in sorted(tagged):
        paths = {"tagger": os.path.join(args.tagger_dir, f"{clip}.events.json"),
                 "video": os.path.join(args.video_dir, f"{clip}.video_tags.json")}
        if args.variant == "tagger_caption_video":
            paths["caption"] = find_caption(args.caption_dir, clip, args.caption_model)
        if all(paths.values()) and os.path.exists(paths["video"]):
            files[clip] = paths
        else:
            incomplete.append(clip)
    return files, incomplete


def judge_input(clip: str, paths: dict[str, str]) -> dict:
    """The part of the three module outputs the judge needs, without file paths or debug fields."""
    tagger = json.load(open(paths["tagger"]))
    video = json.load(open(paths["video"]))
    events = [{"label": e["label"], "start": round(e["start"], 2), "end": round(e["end"], 2),
               "confidence": round(e["confidence"], 2), "panns_conf": round(e["panns_conf"], 2),
               "beats_conf": round(e["beats_conf"], 2)}
              for e in sorted(tagger["events"], key=lambda e: (e["start"], e["label"]))]
    if video.get("tags") is not None and not video.get("parse_error"):
        seen = video["tags"]
    else:
        seen = {"unparsed_description": (video.get("raw_response") or "")[:4000]}
    data = {"clip_id": clip,
            "duration_seconds": round(tagger.get("duration") or video.get("duration") or 0, 2),
            "audio_events": events}
    if "caption" in paths:
        caption = json.load(open(paths["caption"]))
        data["audio_caption"] = {"caption": caption.get("free_caption", ""),
                                 "speech": caption.get("speech"), "music": caption.get("music")}
    data["video"] = seen
    return data


def request_params(args, clip_json: dict) -> dict:
    return {
        "model": args.model,
        "max_tokens": MAX_TOKENS,
        "system": system_prompt(args.variant),
        "output_config": {"effort": args.effort,
                          "format": {"type": "json_schema", "schema": schema(args.variant)}},
        "messages": [{"role": "user", "content": json.dumps(clip_json, ensure_ascii=False)}],
    }


# ---- outputs --------------------------------------------------------------------------------------

def output_path(out_dir: str, clip: str) -> str:
    return os.path.join(out_dir, f"{clip}.judge.json")


def write_json(path: str, data: dict) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=1, ensure_ascii=False)
    os.replace(tmp, path)


def log_error(out_dir: str, clip: str, error: str) -> None:
    with open(os.path.join(out_dir, "_errors.jsonl"), "a") as f:
        f.write(json.dumps({"clip_id": clip, "error": error, "time": time.strftime("%Y-%m-%d %H:%M:%S")}) + "\n")


def settings(args) -> dict:
    return {"variant": args.variant, "model": args.model, "effort": args.effort,
            "prompt_version": PROMPT_VERSION, "prompt_sha": prompt_sha(args.variant)}


def check_out_dir(out_dir: str, want: dict) -> None:
    """Refuse to mix results from different models, efforts or prompts in one folder."""
    done = sorted(glob.glob(os.path.join(glob.escape(out_dir), "*.judge.json")))
    if done:
        old = json.load(open(done[0]))["settings"]
        if old != want:
            sys.exit(f"{out_dir} holds results made with {old}, not {want}. Use a new --out-dir.")


def save_result(out_dir: str, clip: str, message, args, paths: dict, seconds: float | None) -> bool:
    """Parse one API response and write <clip>.judge.json. Returns False (and logs) if unusable."""
    if message.stop_reason != "end_turn":
        detail = getattr(message, "stop_details", None)
        log_error(out_dir, clip, f"stop_reason={message.stop_reason} {detail or ''}".strip())
        return False
    text = next((b.text for b in message.content if b.type == "text"), "")
    try:
        verdict = json.loads(text)
    except json.JSONDecodeError as e:
        log_error(out_dir, clip, f"invalid JSON: {e}")
        return False
    write_json(output_path(out_dir, clip), {
        "clip_id": clip,
        "settings": settings(args),
        "answered_by": message.model,             # differs from settings.model only after a refusal fallback
        "inputs": {k: os.path.basename(v) for k, v in paths.items()},
        "sounds": verdict["sounds"],
        "notes": verdict["notes"],
        "remove": [s["sam_prompt"] for s in verdict["sounds"] if s["remove"]],
        "usage": {"input_tokens": message.usage.input_tokens, "output_tokens": message.usage.output_tokens},
        "seconds": seconds,
        "request_id": getattr(message, "_request_id", None) or getattr(message, "id", None),
    })
    return True


# ---- runners --------------------------------------------------------------------------------------

def run_sync(client, todo: dict, args) -> None:
    import anthropic

    def one(clip):
        t0 = time.time()
        params = request_params(args, judge_input(clip, todo[clip]))
        if args.model in FALLBACK_MODELS:
            # On a safety decline the API retries the same request on a fallback model.
            message = client.beta.messages.create(betas=["server-side-fallback-2026-07-01"], fallbacks="default",
                                                  **params)
        else:
            message = client.messages.create(**params)
        return save_result(args.out_dir, clip, message, args, todo[clip], round(time.time() - t0, 1))

    ok = failed = 0
    with ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(one, clip): clip for clip in todo}
        for i, fut in enumerate(as_completed(futures), 1):
            clip = futures[fut]
            try:
                good = fut.result()
            except (anthropic.AuthenticationError, anthropic.PermissionDeniedError) as e:
                sys.exit(f"credentials rejected: {e}. Set ANTHROPIC_API_KEY (or run `ant auth login`).")
            except anthropic.BadRequestError as e:
                good = False
                log_error(args.out_dir, clip, f"bad request: {e.message}")
            except anthropic.APIStatusError as e:
                good = False
                log_error(args.out_dir, clip, f"API error {e.status_code}: {e.message}")
            except anthropic.APIConnectionError as e:
                good = False
                log_error(args.out_dir, clip, f"connection error: {e}")
            ok, failed = ok + good, failed + (not good)
            if i % 10 == 0 or i == len(todo):
                print(f"[llm_judge] {i}/{len(todo)} done, {failed} failed", flush=True)


def run_batch(client, todo: dict, all_files: dict, args) -> None:
    state_path = os.path.join(args.out_dir, "_batch.json")
    if not os.path.exists(state_path):
        requests = [{"custom_id": clip, "params": request_params(args, judge_input(clip, paths))}
                    for clip, paths in todo.items()]
        batch = client.messages.batches.create(requests=requests)
        write_json(state_path, {"batch_id": batch.id, "settings": settings(args), "clips": list(todo),
                                "submitted": time.strftime("%Y-%m-%d %H:%M:%S")})
        print(f"[llm_judge] submitted batch {batch.id} with {len(requests)} clips")

    state = json.load(open(state_path))
    if state["settings"] != settings(args):
        sys.exit(f"{state_path} is a batch made with {state['settings']}; finish it with those settings first.")
    while True:
        batch = client.messages.batches.retrieve(state["batch_id"])
        counts = batch.request_counts
        print(f"[llm_judge] batch {batch.id}: {batch.processing_status}, {counts.processing} processing, "
              f"{counts.succeeded} succeeded, {counts.errored} errored", flush=True)
        if batch.processing_status == "ended":
            break
        if not args.wait:
            print("Not finished yet: run the same command again later, or add --wait.")
            return
        time.sleep(60)

    ok = failed = 0
    for result in client.messages.batches.results(state["batch_id"]):
        clip = result.custom_id
        if result.result.type == "succeeded":
            good = save_result(args.out_dir, clip, result.result.message, args, all_files[clip], None)
        else:
            good = False
            error = getattr(result.result, "error", None)
            log_error(args.out_dir, clip, f"batch result {result.result.type}: {error or ''}".strip())
        ok, failed = ok + good, failed + (not good)
    os.replace(state_path, os.path.join(args.out_dir, f"_batch_{state['batch_id']}.done.json"))
    print(f"[llm_judge] collected {ok} results, {failed} failed")
    if failed:
        print("See _errors.jsonl. Run the same command again to submit the failed clips in a new batch.")


def write_summary(out_dir: str, total: int, args) -> None:
    results = [json.load(open(p)) for p in glob.glob(os.path.join(glob.escape(out_dir), "*.judge.json"))]
    verdicts = {}
    for r in results:
        for s in r["sounds"]:
            verdicts[s["verdict"]] = verdicts.get(s["verdict"], 0) + 1
    write_json(os.path.join(out_dir, "_summary.json"), {
        "stage": "llm_judge", "settings": settings(args), "clips_total": total, "clips_done": len(results),
        "sounds_by_verdict": verdicts,
        "clips_with_removals": sum(1 for r in results if r["remove"]),
        "tokens": {"input": sum(r["usage"]["input_tokens"] for r in results),
                   "output": sum(r["usage"]["output_tokens"] for r in results)},
        "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
    })


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in-dir", help="folder with audio_tagger/, audio_captioner/, video_tagger/")
    ap.add_argument("--tagger-dir")
    ap.add_argument("--caption-dir")
    ap.add_argument("--video-dir")
    ap.add_argument("--caption-model", default=None,
                    help="caption file infix, e.g. audio-flamingo-3-hf (only needed if a clip has several)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--variant", choices=VARIANTS, default=DEFAULT_VARIANT,
                    help="tagger_video: audio tagger + video tagger; "
                         "tagger_caption_video: also the audio captioner, cross-checked with the tagger")
    ap.add_argument("--mode", choices=["sync", "batch"], default="sync")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--effort", default=DEFAULT_EFFORT, choices=["low", "medium", "high", "xhigh", "max"])
    ap.add_argument("--workers", type=int, default=4, help="parallel requests in sync mode")
    ap.add_argument("--limit", type=int, default=None, help="only the first N pending clips")
    ap.add_argument("--wait", action="store_true", help="batch mode: poll until the batch ends")
    ap.add_argument("--dry-run", action="store_true", help="write the prompts, don't call the API")
    args = ap.parse_args()

    for name in ("tagger", "caption", "video"):
        stage = {"tagger": "audio_tagger", "caption": "audio_captioner", "video": "video_tagger"}[name]
        if getattr(args, f"{name}_dir") is None:
            if args.in_dir is None:
                ap.error(f"give --in-dir or --{name}-dir")
            setattr(args, f"{name}_dir", os.path.join(args.in_dir, stage))
    os.makedirs(args.out_dir, exist_ok=True)

    files, incomplete = clip_inputs(args)
    if not files:
        sys.exit(f"no clip has the module outputs this variant needs: {len(incomplete)} *.events.json in {args.tagger_dir}, "
                 f"captions looked up in {args.caption_dir}, video tags in {args.video_dir}")
    if incomplete:
        print(f"[llm_judge] {len(incomplete)} clips lack a module output this variant needs and are skipped, "
              f"e.g. {incomplete[:3]}")
    bad_ids = [c for c in files if not CUSTOM_ID.match(c)]
    if bad_ids and args.mode == "batch":
        sys.exit(f"clip ids the Batches API can't use as custom_id: {bad_ids[:5]}")
    todo = {c: p for c, p in files.items() if not os.path.exists(output_path(args.out_dir, c))}
    already = len(files) - len(todo)
    if args.limit is not None:
        todo = dict(list(todo.items())[: args.limit])
    print(f"[llm_judge] {already}/{len(files)} clips already judged, {len(todo)} to go this run "
          f"({args.variant}, {args.model}, effort {args.effort}, prompt v{PROMPT_VERSION} {prompt_sha(args.variant)})")

    if args.dry_run:
        d = os.path.join(args.out_dir, "_dry_run")
        os.makedirs(d, exist_ok=True)
        sizes = []
        for clip, paths in todo.items():
            params = request_params(args, judge_input(clip, paths))
            write_json(os.path.join(d, f"{clip}.request.json"), params)
            sizes.append(len(params["system"]) + len(params["messages"][0]["content"]))
        if sizes:
            print(f"[llm_judge] dry run: {len(sizes)} requests in {d}, "
                  f"{sum(sizes) / len(sizes):.0f} characters each on average")
        return

    pending_batch = os.path.exists(os.path.join(args.out_dir, "_batch.json"))
    if pending_batch and args.mode == "sync":
        sys.exit(f"{args.out_dir} has a submitted batch that is not collected yet: run with --mode batch first, "
                 "or the same clips would be judged twice.")
    has_batch = args.mode == "batch" and pending_batch
    check_out_dir(args.out_dir, settings(args))   # also when nothing is left: never report old results as new
    if not todo and not has_batch:
        write_summary(args.out_dir, len(files), args)
        print("[llm_judge] nothing to do")
        return

    import anthropic
    key = os.environ.get("ANTHROPIC_API_KEY")
    # A key pasted with a trailing newline or space makes every request fail with LocalProtocolError.
    client = anthropic.Anthropic(api_key=key.strip()) if key else anthropic.Anthropic()   # else: `ant auth login`
    if args.mode == "sync":
        run_sync(client, todo, args)
    else:
        run_batch(client, todo, files, args)
    write_summary(args.out_dir, len(files), args)


if __name__ == "__main__":
    main()
