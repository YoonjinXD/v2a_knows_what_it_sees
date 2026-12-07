"""Batch inference: run one module over every clip in a folder, resumably.

Clips are laid out as <clips dir>/<clip id>/{audio.wav,video.mp4}. Each stage loads its model once,
then writes one JSON per clip to <out dir>/<stage>/. A clip whose output already exists is skipped,
so after a Colab disconnect you just run the same command again and it carries on.

    python run_inference.py --stage audio_tagger    --clips-dir CLIPS --out-dir OUT \
        --beats-ckpt BEATs.pt --beats-code beats/ --panns-ckpt Cnn14_DecisionLevelMax.pth
    python run_inference.py --stage video_tagger    --clips-dir CLIPS --out-dir OUT --model /content/models/Qwen2.5-VL-7B-Instruct
    python run_inference.py --stage audio_captioner --clips-dir CLIPS --out-dir OUT --model /content/models/audio-flamingo-3-hf

Failures are logged to <out dir>/<stage>/_errors.jsonl and the clip is retried on the next run.
Each run also writes <out dir>/<stage>/_summary.json (counts, average seconds per clip).
"""
from __future__ import annotations

import argparse
import json
import os
import time
import traceback

STAGES = ("audio_tagger", "video_tagger", "audio_captioner")
INPUT_FILE = {"audio_tagger": "audio.wav", "video_tagger": "video.mp4", "audio_captioner": "audio.wav"}


def output_name(stage: str, clip_id: str, model_id: str | None = None) -> str:
    if stage == "audio_tagger":
        return f"{clip_id}.events.json"
    if stage == "video_tagger":
        return f"{clip_id}.video_tags.json"
    return f"{clip_id}.audio_caption.{os.path.basename((model_id or '').rstrip('/'))}.json"


def list_clips(clips_dir: str, stage: str) -> list[str]:
    name = INPUT_FILE[stage]
    return sorted(c for c in os.listdir(clips_dir) if os.path.isfile(os.path.join(clips_dir, c, name)))


def write_json(path: str, data: dict) -> None:
    """Write via a temp file, so an interrupted run never leaves a half-written output behind."""
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def pending_clips(stage: str, clips_dir: str, stage_dir: str, model_id: str | None) -> tuple[list[str], int]:
    clips = list_clips(clips_dir, stage)
    todo = [c for c in clips if not os.path.exists(os.path.join(stage_dir, output_name(stage, c, model_id)))]
    return todo, len(clips)


def load_runner(stage: str, args):
    """Return a function clip_input_path -> result dict, with the model loaded once."""
    if stage == "audio_tagger":
        from audio_tagger import AudioTagger, TaggerConfig
        cfg = TaggerConfig(threshold=args.threshold, ensemble=args.ensemble,
                           panns_threshold=args.panns_threshold, beats_threshold=args.beats_threshold)
        tagger = AudioTagger(args.beats_ckpt, args.beats_code, panns_ckpt=args.panns_ckpt, config=cfg)
        return tagger.tag
    if stage == "video_tagger":
        from video_tagger import VideoTagger, VideoTaggerConfig
        tagger = VideoTagger(args.model, config=VideoTaggerConfig(fps=args.fps))
        return tagger.tag
    from audio_captioner import AudioCaptioner
    captioner = AudioCaptioner(args.model)
    return captioner.caption


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", required=True, choices=STAGES)
    p.add_argument("--clips-dir", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--model", default=None, help="video_tagger / audio_captioner: HF id or local folder")
    p.add_argument("--fps", type=float, default=2.0, help="video_tagger frame rate (pilot used 2.0)")
    p.add_argument("--beats-ckpt", default=None)
    p.add_argument("--beats-code", default=None)
    p.add_argument("--panns-ckpt", default=None)
    p.add_argument("--threshold", type=float, default=0.3, help="audio_tagger (pilot used 0.3)")
    p.add_argument("--ensemble", default="mean", choices=["mean", "max", "min", "or"], help="audio_tagger")
    p.add_argument("--panns-threshold", type=float, default=None, help='audio_tagger, ensemble "or" only')
    p.add_argument("--beats-threshold", type=float, default=None, help='audio_tagger, ensemble "or" only')
    p.add_argument("--limit", type=int, default=0, help="only process this many pending clips (for a quick test)")
    args = p.parse_args()

    stage_dir = os.path.join(args.out_dir, args.stage)
    os.makedirs(stage_dir, exist_ok=True)
    todo, n_all = pending_clips(args.stage, args.clips_dir, stage_dir, args.model)
    print(f"[{args.stage}] {n_all - len(todo)}/{n_all} clips already done, {len(todo)} to go", flush=True)
    if args.limit:
        todo = todo[: args.limit]
    if not todo:
        return

    run = load_runner(args.stage, args)
    t_start, done, failed = time.time(), 0, 0
    for i, clip in enumerate(todo, 1):
        src = os.path.join(args.clips_dir, clip, INPUT_FILE[args.stage])
        t0 = time.time()
        try:
            result = run(src)
            result["clip_id"] = clip
            write_json(os.path.join(stage_dir, output_name(args.stage, clip, args.model)), result)
            done += 1
        except Exception as e:  # keep going; the clip is retried on the next run
            failed += 1
            with open(os.path.join(stage_dir, "_errors.jsonl"), "a") as f:
                f.write(json.dumps({"clip_id": clip, "error": repr(e), "traceback": traceback.format_exc(),
                                    "time": time.strftime("%Y-%m-%d %H:%M:%S")}) + "\n")
            print(f"  FAILED {clip}: {e!r}", flush=True)
        if i % 10 == 0 or i == len(todo) or i <= 3:
            per = (time.time() - t_start) / i
            eta = per * (len(todo) - i) / 3600
            print(f"[{args.stage}] {i}/{len(todo)}  last {time.time() - t0:.1f}s  avg {per:.1f}s/clip  "
                  f"ETA {eta:.1f} h  failed {failed}", flush=True)

    remaining, _ = pending_clips(args.stage, args.clips_dir, stage_dir, args.model)
    summary = {"stage": args.stage, "clips_total": n_all, "clips_done": n_all - len(remaining),
               "failed_this_run": failed, "avg_seconds_per_clip": round((time.time() - t_start) / len(todo), 2),
               "model": args.model, "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
    write_json(os.path.join(stage_dir, "_summary.json"), summary)
    print(f"[{args.stage}] {summary['clips_done']}/{n_all} done; {failed} failed this run", flush=True)


if __name__ == "__main__":
    main()
