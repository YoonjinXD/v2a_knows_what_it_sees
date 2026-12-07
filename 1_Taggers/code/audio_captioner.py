"""Module 1b — Audio captioner (experimental).

Asks an audio-language model what is audible, in two parts per clip:
  1. a neutral free-form caption ("describe all the sounds you hear"), and
  2. short multiple-choice questions, each asked on its own:
       speech present?  -> (only if yes) voice-over or in-scene speech?
       music present?   -> (only if yes) background score or in-scene music?  + short music description
The model only ever writes a caption, a letter, or one short phrase; the JSON result is
assembled by this script, so it is always well formed. Follow-up questions are asked only
after a "yes", so the model is never told to describe speech or music that may not exist.

Complements the audio tagger: the tagger gives timestamps and calibrated scores, the
caption gives specific descriptions the LLM judge can compare with the video tags.
Models tend to answer "yes" to "is there X?" questions, so the judge should cross-check
these answers against the tagger's Speech / Music probabilities.

Supported models (picked from the model id / folder name):
  - Audio Flamingo 3:  nvidia/audio-flamingo-3-hf   (default; non-commercial research licence)
  - Qwen2.5-Omni:      Qwen/Qwen2.5-Omni-3B, Qwen/Qwen2.5-Omni-7B   (audio input only)

Usage:
    python audio_captioner.py data/vggsounder/*/audio.wav
    python audio_captioner.py clip.wav --model Qwen/Qwen2.5-Omni-7B
Each result is written to outputs/<clip name>.audio_caption.<model name>.json.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time

from video_tagger import clip_name

DEFAULT_MODEL = "nvidia/audio-flamingo-3-hf"
SAMPLE_RATE = 16000
SYSTEM_PROMPT = "You are a careful audio annotator. You describe only sounds you can actually hear."
PROMPT_VERSION = 2

CAPTION_PROMPT = "Describe in detail all the sounds you can hear in this audio, in the order they occur."


def choice_question(question: str, option_a: str, option_b: str) -> str:
    """Multiple-choice wording in the style Audio Flamingo 3 was trained on."""
    return (f"{question}\nChoose the correct option from the following options:\n"
            f"(A) {option_a}\n(B) {option_b}")


QUESTIONS = {
    "speech": choice_question("Is there human speech in this audio?", "yes", "no"),
    "voice_over": choice_question(
        "What does the speech in this audio sound like?",
        "a voice-over recorded separately, clean and close to the microphone",
        "someone speaking within the scene, with the scene's background sound and room acoustics"),
    "music": choice_question("Is there music in this audio?", "yes", "no"),
    "background_score": choice_question(
        "What does the music in this audio sound like?",
        "a background score added in editing",
        "music being played live within the scene"),
    "music_description": "Describe the music in this audio briefly: its genre and main instruments.",
}

OPTION_WORDS = {  # fallback when the reply names the option instead of its letter
    "speech": ("yes", "no"), "music": ("yes", "no"),
    "voice_over": ("voice-over", "within the scene"),
    "background_score": ("background score", "within the scene"),
}

MAX_NEW_TOKENS = {"caption": 512, "choice": 32, "music_description": 64}


def parse_choice(reply: str, key: str | None = None) -> str | None:
    """Return 'A', 'B' or None from a multiple-choice reply such as '(A) yes', 'B', 'Answer: (B)'."""
    m = re.search(r"\(([AB])\)", reply) or re.match(r"\s*(?:answer\s*[:：]?\s*)?([AB])\b", reply, re.I)
    if m:
        return m.group(1).upper()
    text = reply.strip().lower()
    if key in OPTION_WORDS:
        a, b = OPTION_WORDS[key]
        has = lambda w: re.search(rf"\b{re.escape(w)}\b", text) is not None  # whole words: 'cannot' is not 'no'
        if has(a) and not has(b):
            return "A"
        if has(b) and not has(a):
            return "B"
    return None


def model_family(model_id: str) -> str:
    name = model_id.lower()
    if "flamingo" in name:
        return "af3"
    if "omni" in name:
        return "omni"
    raise ValueError(f"unsupported audio captioning model: {model_id}")


def model_short_name(model_id: str) -> str:
    """'nvidia/audio-flamingo-3-hf' or '/content/models/audio-flamingo-3-hf' -> 'audio-flamingo-3-hf'."""
    return os.path.basename(model_id.rstrip("/"))


class AudioCaptioner:
    def __init__(self, model_id: str = DEFAULT_MODEL, device: str | None = None, quantization: str = "auto"):
        import torch

        self.family = model_family(model_id)
        if device is None:
            device = "cuda" if torch.cuda.is_available() else (
                "mps" if torch.backends.mps.is_available() else "cpu")
        self.device, self.model_id = device, model_id

        kwargs, quant = {}, "none"
        if device == "cuda":
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            quant = quantization
            if quant == "auto":  # both 7B-class models need ~17-18 GB in 16-bit
                quant = "4bit" if torch.cuda.get_device_properties(0).total_memory < 24e9 else "none"
            if quant in ("4bit", "8bit"):
                from transformers import BitsAndBytesConfig
                # Keep the audio encoder and projector in full precision; only the LLM is quantized.
                skip = ["audio_tower", "multi_modal_projector", "lm_head"] if self.family == "af3" else None
                kwargs["quantization_config"] = (
                    BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                       bnb_4bit_compute_dtype=dtype, llm_int8_skip_modules=skip)
                    if quant == "4bit" else BitsAndBytesConfig(load_in_8bit=True, llm_int8_skip_modules=skip))
            kwargs["device_map"] = "auto"
        else:
            dtype = torch.bfloat16 if device == "mps" else torch.float32
        self.torch_dtype = dtype
        self.quantization, self.dtype = quant, str(dtype).replace("torch.", "")

        if self.family == "af3":
            from transformers import AudioFlamingo3ForConditionalGeneration, AutoProcessor
            self.model = AudioFlamingo3ForConditionalGeneration.from_pretrained(model_id, dtype=dtype, **kwargs)
            self.processor = AutoProcessor.from_pretrained(model_id)
        else:
            # Thinker only: the text-generating half of Omni (skips the speech "talker").
            from transformers import Qwen2_5OmniProcessor, Qwen2_5OmniThinkerForConditionalGeneration
            self.model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(model_id, dtype=dtype, **kwargs)
            self.processor = Qwen2_5OmniProcessor.from_pretrained(model_id)
        if "device_map" not in kwargs:
            self.model.to(device)
        self.model.eval()

    # ---- input building -------------------------------------------------------------

    def _inputs_af3(self, audio_path: str, prompt: str):
        conversation = [{"role": "user", "content": [
            {"type": "text", "text": prompt},
            {"type": "audio", "path": audio_path},
        ]}]
        return self.processor.apply_chat_template(
            conversation, tokenize=True, add_generation_prompt=True, return_dict=True)

    def _inputs_omni(self, audio_path: str, wav, prompt: str):
        conversation = [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
            {"role": "user", "content": [
                {"type": "audio", "audio": audio_path},
                {"type": "text", "text": prompt},
            ]},
        ]
        text = self.processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
        return self.processor(text=text, audio=[wav], return_tensors="pt", padding=True)

    def build_inputs(self, audio_path: str, wav, prompt: str):
        """Tokenized model inputs on the model's device (no generation)."""
        import torch

        inputs = (self._inputs_af3(audio_path, prompt) if self.family == "af3"
                  else self._inputs_omni(audio_path, wav, prompt))
        inputs = inputs.to(self.model.device)
        for k, v in inputs.items():  # audio features must match the model's compute dtype
            if torch.is_floating_point(v):
                inputs[k] = v.to(self.torch_dtype)
        return inputs

    def ask(self, audio_path: str, wav, prompt: str, max_new_tokens: int) -> str:
        import torch

        inputs = self.build_inputs(audio_path, wav, prompt)
        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        return self.processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()

    # ---- public API -----------------------------------------------------------------

    def caption(self, audio_path: str) -> dict:
        import librosa

        t0 = time.time()
        wav, _ = librosa.load(audio_path, sr=SAMPLE_RATE, mono=True)
        duration = len(wav) / SAMPLE_RATE
        raw, unparsed = {}, []

        def choose(key: str) -> bool | None:
            raw[key] = self.ask(audio_path, wav, QUESTIONS[key], MAX_NEW_TOKENS["choice"])
            letter = parse_choice(raw[key], key)
            if letter is None:
                unparsed.append(key)
            return None if letter is None else letter == "A"

        free_caption = self.ask(audio_path, wav, CAPTION_PROMPT, MAX_NEW_TOKENS["caption"])

        speech = {"present": choose("speech"), "voice_over": None}
        if speech["present"]:
            speech["voice_over"] = choose("voice_over")

        music = {"present": choose("music"), "background_score": None, "description": ""}
        if music["present"]:
            music["background_score"] = choose("background_score")
            raw["music_description"] = self.ask(audio_path, wav, QUESTIONS["music_description"],
                                                MAX_NEW_TOKENS["music_description"])
            music["description"] = raw["music_description"]

        return {
            "audio_path": audio_path,
            "duration": round(duration, 3),
            "model": self.model_id,
            "prompt_version": PROMPT_VERSION,
            "device": self.device,
            "dtype": self.dtype,
            "quantization": self.quantization,
            "free_caption": free_caption,
            "speech": speech,           # present / voice_over: True, False, or None (unanswered)
            "music": music,             # present / background_score: True, False, or None
            "raw_answers": raw,         # model's exact replies, for checking the letter parsing
            "unparsed_questions": unparsed,
            "seconds": round(time.time() - t0, 1),
        }


def output_path(out_dir: str, audio_path: str, model_id: str) -> str:
    return os.path.join(out_dir, f"{clip_name(audio_path)}.audio_caption.{model_short_name(model_id)}.json")


def main():
    p = argparse.ArgumentParser(description="Audio captioner (Audio Flamingo 3 / Qwen2.5-Omni)")
    p.add_argument("audios", nargs="+")
    p.add_argument("--model", default=DEFAULT_MODEL, help="HF model id or local folder")
    p.add_argument("--quantization", choices=["auto", "none", "4bit", "8bit"], default="auto")
    p.add_argument("--device", default=None)
    p.add_argument("--out-dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs"))
    args = p.parse_args()

    captioner = AudioCaptioner(args.model, device=args.device, quantization=args.quantization)
    os.makedirs(args.out_dir, exist_ok=True)
    for path in args.audios:
        result = captioner.caption(path)
        out = output_path(args.out_dir, path, args.model)
        with open(out, "w") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        note = f"  unparsed: {result['unparsed_questions']}" if result["unparsed_questions"] else ""
        print(f"[{result['seconds']}s] {path} -> {out}{note}")


if __name__ == "__main__":
    main()
