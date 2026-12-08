"""Extract frozen DAC-VAE (audio) and PE-Core (8 video frames) features into resumable shards: the talk's
alternative encoders for Method B (by Yuehan Huang; the Colab runs are in method_b/notebooks/dacvae_pe_core/).

    python method_b/scripts/features/extract_dacvae_pe_core.py --out data/embeddings/dacvae-pe-core-8frames

Then train v1 on it with PE-AV's class queries:

    python method_b/scripts/train_v1.py --name v1_dacvae_off embeddings=data/embeddings/dacvae-pe-core-8frames \
        text_queries=data/embeddings/pe-av-large/text.npz offscreen_head=true

Run from the repository root after installing the encoder dependencies.
For example, start with --limit-per-split 64 --out /content/drive/MyDrive/v2a-smoke.
Use a different --out for the full run; a cache verifies its clip list and settings before resuming.
"""
from __future__ import annotations

import argparse
import hashlib
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

import av
import numpy as np
import torch
import yaml
from tqdm import tqdm

from v2a_offscreen.data.download import HF_BASE, fetch, media_url
from v2a_offscreen.data.media import FPS, iter_video_frames, load_audio
from v2a_offscreen.eval.report import split_ids

AUDIO_REPO = "facebook/dacvae-watermarked"
VIDEO_NAME = "PE-Core-L14-336"
VIDEO_REPO = f"facebook/{VIDEO_NAME}"
FILES = ("audio.wav", "video.mp4")
SHARD_ARRAYS = ("audio_tokens", "video_tokens", "lengths", "video_frame_indices", "done")
UNIFORM_SAMPLING = "uniform decoded frame indices over the clip"
PE_AV_SAMPLING = f"PE-AV timestamp grid at {FPS} fps"


class ClipError(RuntimeError):
    """A bad or unavailable clip kept its shard from being published."""


def positive(value: str) -> int:
    n = int(value)
    if n <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return n


def sample_frames(path: Path, count: int):
    """Sample uniformly by decoded frame index, as in the single-clip notebook."""
    with av.open(str(path)) as container:
        n = sum(1 for _ in container.decode(video=0))
    if not n:
        raise ValueError(f"no decoded frames in {path}")
    indices = np.linspace(0, n - 1, min(n, count)).round().astype(np.int32)
    wanted = set(indices.tolist())
    images = []
    with av.open(str(path)) as container:
        for i, frame in enumerate(container.decode(video=0)):
            if i in wanted:
                images.append(frame.to_image())
                if len(images) == len(indices):
                    break
    if len(images) != len(indices):
        raise ValueError(f"decoded {len(images)} of {len(indices)} sampled frames in {path}")
    return images, indices


class Encoders:
    def __init__(self, device: torch.device, seconds: float, frames: int, frame_batch_size: int,
                 revisions: dict | None = None, cached_audio: dict | None = None, match_pe_av_fps: bool = False):
        from core.vision_encoder import pe
        from core.vision_encoder.transforms import get_image_transform
        from huggingface_hub import hf_hub_download

        revisions = revisions or {}
        if cached_audio is None:
            from dacvae import DACVAE

            audio_weights = Path(hf_hub_download(AUDIO_REPO, "weights.pth", revision=revisions.get("audio")))
            self.audio = DACVAE.load(str(audio_weights)).eval().to(device)
            sample_rate = int(self.audio.sample_rate)
            hop = int(self.audio.hop_length)
            cached_audio = {
                "checkpoint": AUDIO_REPO,
                "revision": audio_weights.parent.name,
                "sample_rate": sample_rate,
                "hop_length": hop,
                "tokens": math.ceil(round(seconds * sample_rate) / hop),
                "dimension": int(self.audio.codebook_dim),
                "latent": "DACVAE.encode with a stable seed derived from clip_id",
            }
        video_weights = Path(hf_hub_download(
            VIDEO_REPO, f"{VIDEO_NAME}.pt", revision=revisions.get("video")
        ))
        self.video = pe.CLIP.from_config(
            VIDEO_NAME, pretrained=True, checkpoint_path=str(video_weights)
        ).eval().to(device)
        self.transform = get_image_transform(self.video.image_size)
        self.device = device
        self.seconds = seconds
        self.frames = frames
        self.match_pe_av_fps = match_pe_av_fps
        self.frame_batch_size = frame_batch_size
        self.sample_rate = cached_audio["sample_rate"]
        self.hop = cached_audio["hop_length"]
        self.audio_steps = cached_audio["tokens"]
        self.audio_dim = cached_audio["dimension"]
        self.video_dim = int(self.video.visual.output_dim)
        self.meta = {
            "audio": cached_audio,
            "video": {
                "checkpoint": VIDEO_REPO,
                "revision": video_weights.parent.name,
                "frames": frames,
                "dimension": self.video_dim,
                "image_size": self.video.image_size,
                "sampling": PE_AV_SAMPLING if match_pe_av_fps else UNIFORM_SAMPLING,
                "preprocess": "Meta PE-Core get_image_transform",
            },
        }

    @torch.inference_mode()
    def encode(self, clip_id: str, audio_path: Path, video_path: Path):
        wave, valid_samples = load_audio(audio_path, self.seconds, self.sample_rate)
        if not valid_samples:
            raise ValueError("audio contains no decoded samples")
        seed = int.from_bytes(hashlib.blake2s(clip_id.encode(), digest_size=4).digest(), "little")
        torch.manual_seed(seed)
        audio = self.audio.encode(torch.from_numpy(wave)[None, None].to(self.device))
        audio = audio[0].transpose(0, 1).float().cpu().numpy().astype(np.float16)
        if audio.shape != (self.audio_steps, self.audio_dim):
            raise ValueError(f"unexpected DAC-VAE output shape {audio.shape}")
        if not np.isfinite(audio).all():
            raise ValueError("non-finite audio token")
        video, indices = self.encode_video(video_path)
        return audio, video, (math.ceil(valid_samples / self.hop), len(indices)), indices

    @torch.inference_mode()
    def encode_video(self, video_path: Path):
        if self.match_pe_av_fps:
            frames = ((frame.to_image(), index)
                      for frame, index, valid in iter_video_frames(video_path, FPS, self.seconds) if valid)
        else:
            images, indices = sample_frames(video_path, self.frames)
            frames = iter(zip(images, indices, strict=True))

        embeddings = []
        selected = []
        while batch := list(islice(frames, self.frame_batch_size)):
            images, indices = zip(*batch, strict=True)
            pixels = torch.stack([self.transform(image) for image in images]).to(self.device)
            embeddings.append(self.video.encode_image(pixels).float().cpu())
            selected.extend(indices)
        if not selected:
            raise ValueError(f"no valid video frames in {video_path}")
        indices = np.asarray(selected, dtype=np.int32)
        video = torch.cat(embeddings).numpy().astype(np.float16)
        if video.shape != (len(indices), self.video_dim):
            raise ValueError(f"unexpected PE-Core output shape {video.shape}")
        if not np.isfinite(video).all():
            raise ValueError("non-finite video token")
        return video, indices


def media_for_clip(clip_id: str, clips_dir: Path, scratch: Path, files=FILES) -> tuple[Path, ...]:
    paths = []
    for name in files:
        local = clips_dir / clip_id / name
        if local.is_file() and local.stat().st_size:
            paths.append(local)
            continue
        download = scratch / clip_id / name
        fetch(media_url(clip_id, name), download)
        paths.append(download)
    return tuple(paths)


def write_shard(path: Path, ids: list[str], enc: Encoders, clips_dir: Path, workers: int,
                audio_source: Path | None = None):
    n = len(ids)
    audio = np.empty((n, enc.audio_steps, enc.audio_dim), dtype=np.float16)
    video = np.zeros((n, enc.frames, enc.video_dim), dtype=np.float16)
    lengths = np.empty((n, 2), dtype=np.int32)
    indices = np.full((n, enc.frames), -1, dtype=np.int32)
    files = FILES
    if audio_source is not None:
        if (audio_source / "ids.txt").read_text().splitlines() != ids:
            raise ClipError(f"clip IDs do not match in {audio_source}")
        done = np.load(audio_source / "done.npy", allow_pickle=False)
        source_lengths = np.load(audio_source / "lengths.npy", allow_pickle=False)
        source_audio = np.load(audio_source / "audio_tokens.npy", allow_pickle=False)
        if (done.shape != (n,) or done.dtype != np.bool_ or not done.all()
                or source_lengths.shape != (n, 2) or source_lengths.dtype != np.int32
                or source_audio.shape != audio.shape or source_audio.dtype != audio.dtype
                or not np.isfinite(source_audio).all()
                or not np.all((source_lengths[:, 0] >= 1) & (source_lengths[:, 0] <= enc.audio_steps))):
            raise ClipError(f"invalid or incomplete audio cache in {audio_source}")
        audio = source_audio
        lengths[:, 0] = source_lengths[:, 0]
        files = ("video.mp4",)
    # Flush each update as a line when the notebook captures the subprocess output.
    bar_format = None if sys.stderr.isatty() else "{l_bar}{bar:20}{r_bar}\n"
    with TemporaryDirectory(prefix="v2a-media-") as scratch, ThreadPoolExecutor(workers) as pool:
        futures = [pool.submit(media_for_clip, clip, clips_dir, Path(scratch), files) for clip in ids]
        with tqdm(
            total=n, desc=f"Encoding {path.name}", unit="clip", mininterval=1.0, bar_format=bar_format,
        ) as progress:
            for row, (clip, future) in enumerate(zip(ids, futures, strict=True)):
                try:
                    media = future.result()
                    if audio_source is None:
                        audio[row], v, lengths[row], selected = enc.encode(clip, *media)
                    else:
                        v, selected = enc.encode_video(*media)
                        lengths[row, 1] = len(selected)
                except (OSError, ValueError, av.FFmpegError) as exc:
                    raise ClipError(f"{clip}: {exc}") from exc
                video[row, :len(v)] = v
                indices[row, :len(selected)] = selected
                progress.update()

    # Only a complete shard is published. Scratch media is deleted before copying to Drive.
    with TemporaryDirectory(prefix=".writing-", dir=path.parent) as staging:
        shard = Path(staging) / path.name
        shard.mkdir()
        (shard / "ids.txt").write_text("\n".join(ids) + "\n")
        np.save(shard / "audio_tokens.npy", audio)
        np.save(shard / "video_tokens.npy", video)
        np.save(shard / "lengths.npy", lengths)
        np.save(shard / "video_frame_indices.npy", indices)
        np.save(shard / "done.npy", np.ones(n, dtype=bool))
        shard.rename(path)


def check_meta(path: Path, saved: dict, expected: dict):
    if any(saved.get(key) != value for key, value in expected.items()):
        raise SystemExit(f"Extraction settings or clip IDs differ from {path}. Use a new --out.")


def record_meta(path: Path, meta: dict):
    temp = path.with_suffix(".yaml.part")
    temp.write_text(yaml.safe_dump({**meta, "first_run_torch": str(torch.__version__)}, sort_keys=False))
    os.replace(temp, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/data/vggsound.yaml"))
    parser.add_argument("--clips-dir", type=Path, help="Reuse existing clip media when available")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reuse-audio-from", type=Path, help="Encode only video for completed shards in this cache")
    parser.add_argument("--reference-cache", type=Path, help="Reuse the encoder revisions and settings of this cache")
    parser.add_argument("--split", choices=("train", "val", "test", "train-val"), default="train-val")
    parser.add_argument("--frames", type=positive, default=8)
    parser.add_argument("--match-pe-av-fps", action="store_true", help="Sample on the baseline's 30 fps timestamp grid")
    parser.add_argument("--frame-batch-size", type=positive, default=8)
    parser.add_argument("--download-workers", type=positive, default=8)
    parser.add_argument("--shard-size", type=positive, default=64)
    parser.add_argument("--limit-per-split", type=positive, help="Take the first N eligible IDs per split")
    parser.add_argument("--max-shards", type=positive, help="Stop after attempting N pending shards")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Select a Colab GPU runtime.")
    if args.reuse_audio_from is not None and args.reuse_audio_from.resolve() == args.out.resolve():
        parser.error("--reuse-audio-from and --out must be different directories.")

    cfg = yaml.safe_load(args.config.read_text())
    seconds = float(cfg["clip_seconds"])
    if args.match_pe_av_fps and args.frames != round(seconds * FPS):
        parser.error(f"--match-pe-av-fps requires --frames {round(seconds * FPS)} for this clip length.")
    splits = ("train", "val") if args.split == "train-val" else (args.split,)
    split_lists = [split_ids(cfg, split) for split in splits]
    full_count = sum(map(len, split_lists))
    ids = [clip for split in split_lists for clip in split[:args.limit_per_split]]
    if not ids:
        parser.error("No eligible clips in the selected splits.")
    args.out.mkdir(parents=True, exist_ok=True)
    meta_path = args.out / "meta.yaml"
    settings = {
        "format": "dacvae-pe-core-v1",
        "split": args.split,
        "clip_ids_sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest(),
        "dataset_revision": HF_BASE.rsplit("/", 1)[-1],
        "clip_seconds": seconds,
        "shard_size": args.shard_size,
        "dtype": "float16",
    }
    saved_meta = yaml.safe_load(meta_path.read_text()) if meta_path.exists() else None
    revisions = None
    reference = None
    if args.reference_cache is not None:
        reference_path = args.reference_cache / "meta.yaml"
        reference = yaml.safe_load(reference_path.read_text())
        shared = ("format", "dataset_revision", "clip_seconds", "dtype")
        check_meta(reference_path, reference, {k: settings[k] for k in shared})
        check_meta(reference_path, reference["video"], {
            "frames": args.frames, "sampling": PE_AV_SAMPLING if args.match_pe_av_fps else UNIFORM_SAMPLING,
        })
        revisions = {modality: reference[modality]["revision"] for modality in ("audio", "video")}
    if saved_meta is not None:
        check_meta(meta_path, saved_meta, settings)
        check_meta(
            meta_path, saved_meta["video"],
            {"frames": args.frames, "sampling": PE_AV_SAMPLING if args.match_pe_av_fps else UNIFORM_SAMPLING},
        )
        revisions = {modality: saved_meta[modality]["revision"] for modality in ("audio", "video")}
        if reference is not None:
            check_meta(meta_path, saved_meta, {modality: reference[modality] for modality in ("audio", "video")})

    cached_audio = None
    if args.reuse_audio_from is not None:
        source_meta_path = args.reuse_audio_from / "meta.yaml"
        if not source_meta_path.is_file():
            parser.error(f"No source cache metadata at {source_meta_path}.")
        source_meta = yaml.safe_load(source_meta_path.read_text())
        check_meta(source_meta_path, source_meta, settings)
        cached_audio = source_meta["audio"]
        source_revisions = {modality: source_meta[modality]["revision"] for modality in ("audio", "video")}
        if saved_meta is not None and (revisions != source_revisions or saved_meta["audio"] != cached_audio):
            parser.error("The source and destination caches use different encoder settings.")
        revisions = source_revisions

    shards = [ids[i:i + args.shard_size] for i in range(0, len(ids), args.shard_size)]
    paths = [args.out / f"shard_{i:03d}_of_{len(shards):03d}" for i in range(len(shards))]
    existing = 0
    pending = []
    for path, shard_ids in zip(paths, shards, strict=True):
        if path.exists():
            if saved_meta is None:
                parser.error(f"Missing {meta_path} for existing shards. Restore it or use a new --out.")
            for array in SHARD_ARRAYS:
                file = path / f"{array}.npy"
                if not file.is_file() or file.stat().st_size == 0:
                    parser.error(f"Missing or empty {file}. Restore it before resuming.")
            if (path / "ids.txt").read_text().splitlines() != shard_ids:
                parser.error(f"{path} contains different clip IDs. Use a new --out.")
            done = np.load(path / "done.npy", allow_pickle=False)
            if done.shape != (len(shard_ids),) or not done.all():
                parser.error(f"{path} is not a complete shard.")
            existing += len(shard_ids)
        else:
            pending.append((path, shard_ids))

    print(f"{len(ids):,} clips, {existing:,} cached, {len(pending)} shards pending.", flush=True)
    if args.reuse_audio_from is not None:
        available = [(path, clip_ids) for path, clip_ids in pending
                     if (args.reuse_audio_from / path.name).is_dir()]
        print(
            f"Video-only extraction: {len(available)} pending shards have source audio; "
            f"{len(pending) - len(available)} are waiting for source audio.",
            flush=True,
        )
        pending = available
    if not pending:
        return

    device = torch.device(args.device)
    model_started = time.perf_counter()
    enc = Encoders(device, seconds, args.frames, args.frame_batch_size, revisions, cached_audio, args.match_pe_av_fps)
    print(f"Models ready in {time.perf_counter() - model_started:.1f} s.", flush=True)
    meta = {**settings, **enc.meta}
    if reference is not None:
        check_meta(meta_path, meta, {modality: reference[modality] for modality in ("audio", "video")})
    if saved_meta is None:
        record_meta(meta_path, meta)
    else:
        check_meta(meta_path, saved_meta, meta)

    clips_dir = args.clips_dir or Path(cfg["clips_dir"])
    started = time.perf_counter()
    saved = 0
    errors = []
    for path, shard_ids in pending[:args.max_shards]:
        audio_source = args.reuse_audio_from / path.name if cached_audio is not None else None
        try:
            write_shard(path, shard_ids, enc, clips_dir, args.download_workers, audio_source)
        except ClipError as exc:
            print(f"FAILED {path.name}: {exc}", flush=True)
            errors.append(path.name)
            continue
        saved += len(shard_ids)
        rate = saved / (time.perf_counter() - started)
        eta_hours = (len(ids) - existing - saved) / rate / 3600
        print(
            f"{path.name}: {existing + saved:,}/{len(ids):,} cached, "
            f"{rate:.2f} clips/s, {eta_hours:.2f} h remaining at this rate",
            flush=True,
        )
    print(f"Saved {saved:,} new clips. Cache: {args.out}", flush=True)
    if saved and args.limit_per_split and args.reuse_audio_from is None:
        hours = full_count * (time.perf_counter() - started) / saved / 3600
        print(f"Estimated full {args.split} run at this rate: {hours:.2f} h (after model setup).")
    if errors:
        raise SystemExit(f"{len(errors)} shard(s) failed. Rerun to retry them.")


if __name__ == "__main__":
    main()
