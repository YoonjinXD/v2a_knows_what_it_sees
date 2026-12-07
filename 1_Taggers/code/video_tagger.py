"""Module 2 — Video tagger.

Samples frames from a video at a fixed rate and asks Qwen2.5-VL-Instruct for a
structured JSON description of what is VISIBLE: sound-making sources and what
they are doing, whether people are talking or singing on screen, visible
instruments, and signs of editing. The LLM judge compares this against the
audio tagger's events.

Usage:
    python video_tagger.py data/vggsounder/*/video.mp4
    python video_tagger.py clip.mp4 --model Qwen/Qwen2.5-VL-3B-Instruct --fps 1
Each result is written to outputs/<clip name>.video_tags.json.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
from dataclasses import asdict, dataclass

DEFAULT_MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"
GENERIC_STEMS = {"video", "audio", "clip"}

PROMPT = """You are annotating a short video clip for an audio-visual grounding task.
Describe only what is VISIBLE in the frames. Do not infer sounds from context you cannot see.
The frames are sampled at {fps} frames per second from a {duration:.1f}-second clip.

Return ONLY a JSON object with exactly these keys:
{{
  "scene": "<one sentence describing the setting>",
  "visible_sound_sources": [
    {{
      "source": "<visible thing that can make sound: person, animal, object, vehicle, instrument, water, weather, ...>",
      "action": "<what it is doing>",
      "possible_sounds": ["<short description of a sound it could plausibly be making right now>"],
      "time": "<'whole clip' or 'start-end' in seconds>"
    }}
  ],
  "people": {{
    "count": <number of visible people, 0 if none>,
    "speaking_on_screen": <true if a visible person's mouth moves as if talking>,
    "singing_on_screen": <true if a visible person is singing>
  }},
  "musical_instruments_visible": ["<instrument>"],
  "is_static_image": <true if the clip is a still image or a slideshow>,
  "has_edited_overlay": <true if there are captions, on-screen text, title cards, transitions or other signs of editing>,
  "other_visible_objects": ["<object>"]
}}"""

DEFAULT_TAGS = {
    "scene": "",
    "visible_sound_sources": [],
    "people": {"count": 0, "speaking_on_screen": False, "singing_on_screen": False},
    "musical_instruments_visible": [],
    "is_static_image": False,
    "has_edited_overlay": False,
    "other_visible_objects": [],
}


@dataclass
class VideoTaggerConfig:
    fps: float = 2.0                   # frame sampling rate (frames / s)
    max_frames: int = 32               # cap for long clips (frames are spread evenly)
    max_pixels: int = 360 * 640        # per-frame pixel budget before patching
    max_new_tokens: int = 1024
    quantization: str = "auto"         # auto | none | 4bit | 8bit (CUDA only)


# --------------------------------------------------------------------------
# Helpers (no model dependencies)
# --------------------------------------------------------------------------

def clip_name(path: str) -> str:
    """File stem, or the parent folder's name when the stem is generic (e.g. <id>/video.mp4)."""
    stem = os.path.splitext(os.path.basename(path))[0]
    if stem.lower() in GENERIC_STEMS:
        return os.path.basename(os.path.dirname(os.path.abspath(path))) or stem
    return stem


def sample_frames(video_path: str, fps: float, max_frames: int):
    """Decode frames at `fps` (nearest decoded frame to each target time).

    Returns (list of PIL images, their timestamps in s, clip duration in s, effective fps).
    """
    import av

    with av.open(video_path) as container:
        stream = container.streams.video[0]
        decoded = [(float(f.time), f.to_image()) for f in container.decode(stream) if f.time is not None]
    if not decoded:
        raise RuntimeError(f"no video frames decoded from {video_path}")
    times = [t for t, _ in decoded]
    t0 = times[0]
    duration = (times[-1] - t0) + (times[1] - times[0] if len(times) > 1 else 0.0)

    n = max(1, int(duration * fps))
    if n > max_frames:
        n, fps = max_frames, max_frames / duration
    targets = [t0 + (i + 0.5) / fps for i in range(n)]

    frames, stamps, j = [], [], 0
    for tgt in targets:
        while j + 1 < len(times) and abs(times[j + 1] - tgt) <= abs(times[j] - tgt):
            j += 1
        frames.append(decoded[j][1])
        stamps.append(round(times[j] - t0, 3))
    return frames, stamps, round(duration, 3), fps


def parse_json_response(text: str):
    """Pull the JSON object out of a model reply (tolerates ``` fences and extra prose)."""
    cleaned = re.sub(r"```(?:json)?", "", text).strip()
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start == -1 or end <= start:
        return None, "no JSON object found"
    try:
        return json.loads(cleaned[start:end + 1]), None
    except json.JSONDecodeError as e:
        return None, f"JSON decode error: {e}"


def normalize_tags(tags: dict) -> dict:
    """Fill in missing keys so downstream code can rely on the schema."""
    out = json.loads(json.dumps(DEFAULT_TAGS))
    for key, value in (tags or {}).items():
        if key == "people" and isinstance(value, dict):
            out["people"].update(value)
        else:
            out[key] = value
    return out


# --------------------------------------------------------------------------
# Model wrapper
# --------------------------------------------------------------------------

class VideoTagger:
    def __init__(self, model_id: str = DEFAULT_MODEL, device: str | None = None,
                 config: VideoTaggerConfig | None = None):
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        self.cfg = config or VideoTaggerConfig()
        self.model_id = model_id
        if device is None:
            device = "cuda" if torch.cuda.is_available() else (
                "mps" if torch.backends.mps.is_available() else "cpu")
        self.device = device

        kwargs = {}
        quant = "none"
        if device == "cuda":
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            quant = self.cfg.quantization
            if quant == "auto":  # 7B in 16-bit needs ~17 GB of weights alone
                vram = torch.cuda.get_device_properties(0).total_memory
                quant = "4bit" if vram < 20e9 else "none"
            if quant in ("4bit", "8bit"):
                from transformers import BitsAndBytesConfig
                kwargs["quantization_config"] = (
                    BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                       bnb_4bit_compute_dtype=dtype)
                    if quant == "4bit" else BitsAndBytesConfig(load_in_8bit=True))
            kwargs["device_map"] = "auto"
        elif device == "mps":
            dtype = torch.bfloat16
        else:
            dtype = torch.float32
        self.quantization = quant
        self.dtype = str(dtype).replace("torch.", "")

        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_id, dtype=dtype, **kwargs)
        if "device_map" not in kwargs:
            self.model.to(device)
        self.model.eval()
        self.processor = AutoProcessor.from_pretrained(model_id)

    def _generate(self, frames, fps: float, prompt: str) -> str:
        import torch
        from qwen_vl_utils import process_vision_info

        messages = [{"role": "user", "content": [
            # qwen_vl_utils reads the frame rate of a pre-sampled frame list from "sample_fps"
            {"type": "video", "video": frames, "sample_fps": fps, "max_pixels": self.cfg.max_pixels},
            {"type": "text", "text": prompt},
        ]}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs, video_kwargs = process_vision_info(messages, return_video_kwargs=True)
        # qwen_vl_utils returns fps as a per-video list; transformers 5.x expects a single number.
        if isinstance(video_kwargs.get("fps"), (list, tuple)) and len(video_kwargs["fps"]) == 1:
            video_kwargs["fps"] = video_kwargs["fps"][0]
        inputs = self.processor(text=[text], images=image_inputs, videos=video_inputs,
                                padding=True, return_tensors="pt", **video_kwargs)
        inputs = inputs.to(self.model.device)
        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=self.cfg.max_new_tokens, do_sample=False)
        new_tokens = out[:, inputs["input_ids"].shape[1]:]
        return self.processor.batch_decode(new_tokens, skip_special_tokens=True)[0]

    def tag(self, video_path: str) -> dict:
        t0 = time.time()
        frames, stamps, duration, fps = sample_frames(video_path, self.cfg.fps, self.cfg.max_frames)
        raw = self._generate(frames, fps, PROMPT.format(fps=round(fps, 2), duration=duration))
        tags, error = parse_json_response(raw)
        return {
            "video_path": video_path,
            "duration": duration,
            "model": self.model_id,
            "device": self.device,
            "dtype": self.dtype,
            "quantization": self.quantization,
            "config": asdict(self.cfg),
            "num_frames": len(frames),
            "frame_times": stamps,
            "tags": normalize_tags(tags) if tags is not None else None,
            "parse_error": error,
            "raw_response": raw,
            "seconds": round(time.time() - t0, 1),
        }


def main():
    p = argparse.ArgumentParser(description="Qwen2.5-VL video tagger")
    p.add_argument("videos", nargs="+")
    p.add_argument("--model", default=DEFAULT_MODEL, help="HF model id or local folder")
    p.add_argument("--fps", type=float, default=VideoTaggerConfig.fps)
    p.add_argument("--max-pixels", type=int, default=VideoTaggerConfig.max_pixels)
    p.add_argument("--quantization", choices=["auto", "none", "4bit", "8bit"], default="auto")
    p.add_argument("--device", default=None)
    p.add_argument("--out-dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs"))
    args = p.parse_args()

    cfg = VideoTaggerConfig(fps=args.fps, max_pixels=args.max_pixels, quantization=args.quantization)
    tagger = VideoTagger(args.model, device=args.device, config=cfg)
    os.makedirs(args.out_dir, exist_ok=True)
    for path in args.videos:
        result = tagger.tag(path)
        out = os.path.join(args.out_dir, f"{clip_name(path)}.video_tags.json")
        with open(out, "w") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        status = "ok" if result["tags"] is not None else f"PARSE ERROR ({result['parse_error']})"
        print(f"[{result['seconds']}s] {path} -> {out}  {status}")


if __name__ == "__main__":
    main()
