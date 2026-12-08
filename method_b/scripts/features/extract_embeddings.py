"""Run frozen PE-AV once over the clips and cache its outputs (phase 3, pipeline step 4).

    python method_b/scripts/features/extract_embeddings.py --model data/models/pe-av-large --shard 0 --num_shards 8
    python method_b/scripts/features/extract_embeddings.py --model data/models/pe-av-large --ids val --limit 64 \
        --out <dir>

Clips are taken from the split files (train + val + test by default, sorted) and dealt round-robin to shards.
Each shard is resumable: rows already marked in done.npy are skipped. Output layout: see
method_b/v2a_offscreen/data/embeddings.py. Also writes text.npz (class prompts) and meta.yaml once.
"""
from __future__ import annotations

import argparse
import datetime
import os
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Dataset

from v2a_offscreen.data.embeddings import POOLED
from v2a_offscreen.data.media import FPS, FRAME_SIZE, SAMPLE_RATE, SECONDS, load_audio, load_frames
from v2a_offscreen.data.vggsounder import load_classes

TEMPLATES = ["{}", "the sound of {}", "a video of {}"]


class Clips(Dataset):
    def __init__(self, clips_dir: Path, ids: list[str]):
        self.dir, self.ids = clips_dir, ids

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, i: int):
        d = self.dir / self.ids[i]
        try:
            wav, real_samples = load_audio(d / "audio.wav")
            frames, real_frames = load_frames(d / "video.mp4")
            ok = True
        except Exception as e:  # noqa: BLE001 - a broken clip must not kill a multi-hour job
            print(f"WARNING: {self.ids[i]}: {type(e).__name__}: {e}", flush=True)
            wav = np.zeros(int(SECONDS * SAMPLE_RATE), np.float32)
            frames = np.zeros((int(SECONDS * FPS), FRAME_SIZE, FRAME_SIZE, 3), np.uint8)
            real_samples = real_frames = 0
            ok = False
        return i, torch.from_numpy(wav), torch.from_numpy(frames), real_samples, real_frames, ok


def select_ids(cfg: dict, which: str) -> list[str]:
    split_dir = Path(cfg["split_dir"])
    if which == "all":
        names = ["train", "val", "test"]
    elif which in ("train", "val", "test"):
        names = [which]
    else:
        return Path(which).read_text().split()
    return sorted(c for n in names for c in (split_dir / f"{n}.txt").read_text().split())


def write_text_and_meta(enc, out: Path, classes: list[str], model: str) -> None:
    if (out / "text.npz").exists() and (out / "meta.yaml").exists():
        return
    prompts = [t.format(c) for t in TEMPLATES for c in classes]
    text = enc.encode_text(prompts)
    n = len(TEMPLATES)
    arrays = {k: v.reshape(n, len(classes), -1) for k, v in text.items()}
    tmp = out / f"text.{os.getpid()}.npz"
    np.savez(tmp, classes=np.array(classes), templates=np.array(TEMPLATES), **arrays)
    os.replace(tmp, out / "text.npz")

    import transformers

    cfg = enc.model.config
    meta = {
        "encoder": model,
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "transformers": str(transformers.__version__),
        "torch": str(torch.__version__),
        "audio": {"sample_rate": SAMPLE_RATE, "seconds": SECONDS, "tokens": int(SECONDS * 25)},
        "video": {"fps": FPS, "frames": int(SECONDS * FPS), "size": FRAME_SIZE, "resize": "squash, bilinear+antialias"},
        "dims": {
            "audio_tokens": cfg.audio_video_config.audio_config.hidden_size,
            "video_tokens": cfg.audio_video_config.video_config.hidden_size,
            "text": cfg.text_config.hidden_size,
        },
        "logit_params": enc.logit_params(),
        "templates": TEMPLATES,
    }
    tmp = out / f"meta.{os.getpid()}.yaml"
    tmp.write_text(yaml.safe_dump(meta, sort_keys=False))
    os.replace(tmp, out / "meta.yaml")


def open_arrays(shard_dir: Path, n: int, dims: dict, n_audio: int, n_video: int) -> dict[str, np.ndarray]:
    specs = {
        "audio_tokens": ((n, n_audio, dims["audio_tokens"]), np.float16),
        "video_tokens": ((n, n_video, dims["video_tokens"]), np.float16),
        "lengths": ((n, 2), np.int32),
        **{k: ((n, dims["text"] if k.endswith("_emb") else dims[k.replace("_cls", "_tokens")]), np.float32)
           for k in POOLED if k != "av_cls"},
        "av_cls": ((n, dims["av"]), np.float32),
    }
    arrays = {}
    for k, (shape, dtype) in specs.items():
        path = shard_dir / f"{k}.npy"
        mode = "r+" if path.exists() else "w+"
        arrays[k] = np.lib.format.open_memmap(path, mode=mode, dtype=dtype, shape=shape)
    return arrays


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/data/vggsound.yaml")
    parser.add_argument("--model", default="data/models/pe-av-large", help="local dir or HF name")
    parser.add_argument("--clips_dir", default=None, help="default: clips_dir from the config")
    parser.add_argument("--out", default=None, help="default: <embedding_dir>/<model dir name>")
    parser.add_argument("--ids", default="all", help="all | train | val | test | path to an id list")
    parser.add_argument("--limit", type=int, default=0, help="only the first N clips (smoke test)")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    clips_dir = Path(args.clips_dir or cfg["clips_dir"])
    out = Path(args.out or Path(cfg["embedding_dir"]) / Path(args.model).name)
    out.mkdir(parents=True, exist_ok=True)

    ids = select_ids(cfg, args.ids)
    if args.limit:
        ids = ids[: args.limit]
    ids = ids[args.shard :: args.num_shards]
    shard_dir = out / f"shard_{args.shard:03d}_of_{args.num_shards:03d}"
    shard_dir.mkdir(exist_ok=True)
    if (shard_dir / "ids.txt").exists() and (shard_dir / "ids.txt").read_text().split() != ids:
        raise SystemExit(f"{shard_dir} holds a different id list; use another --out")
    (shard_dir / "ids.txt").write_text("\n".join(ids) + "\n")

    from v2a_offscreen.encoders.pe_av import PEAV

    t0 = time.time()
    enc = PEAV(args.model)
    print(f"loaded {args.model} on {enc.device} in {time.time() - t0:.0f}s", flush=True)
    classes = load_classes(Path(cfg["labels_dir"]) / cfg["classes_csv"])
    write_text_and_meta(enc, out, classes, args.model)

    c = enc.model.config
    dims = {
        "audio_tokens": c.audio_video_config.audio_config.hidden_size,
        "video_tokens": c.audio_video_config.video_config.hidden_size,
        "text": c.text_config.hidden_size,
        "av": c.audio_video_config.hidden_size,
    }
    arrays = open_arrays(shard_dir, len(ids), dims, int(SECONDS * 25), int(SECONDS * FPS))
    done_path = shard_dir / "done.npy"
    done = np.load(done_path) if done_path.exists() else np.zeros(len(ids), bool)
    todo = [i for i in range(len(ids)) if not done[i]]
    print(f"shard {args.shard}/{args.num_shards}: {len(ids)} clips, {len(todo)} to do", flush=True)

    loader = DataLoader(
        torch.utils.data.Subset(Clips(clips_dir, ids), todo),
        batch_size=args.batch_size, num_workers=args.workers, pin_memory=enc.device.type == "cuda",
        persistent_workers=False, prefetch_factor=4 if args.workers else None,
    )
    t0, n_done, failed = time.time(), 0, []
    for rows, wav, frames, real_samples, real_frames, ok in loader:
        res = enc.encode_clips(wav, frames, real_samples, real_frames)
        rows = rows.numpy()
        for k in POOLED:
            arrays[k][rows] = res[k]
        arrays["audio_tokens"][rows] = res["audio_tokens"].astype(np.float16)
        arrays["video_tokens"][rows] = res["video_tokens"].astype(np.float16)
        arrays["lengths"][rows] = np.stack([np.ceil(real_samples.numpy() / 1920), real_frames.numpy()], 1)
        failed += [ids[r] for r, good in zip(rows, ok.numpy()) if not good]
        done[rows[ok.numpy()]] = True
        n_done += len(rows)
        if n_done % (25 * args.batch_size) < args.batch_size or n_done == len(todo):
            for a in arrays.values():
                a.flush()
            np.save(shard_dir / "done.tmp.npy", done)
            os.replace(shard_dir / "done.tmp.npy", done_path)
            rate = n_done / (time.time() - t0)
            print(f"{n_done}/{len(todo)} clips, {rate:.2f} clips/s, eta {(len(todo) - n_done) / rate / 60:.0f} min",
                  flush=True)
    for a in arrays.values():
        a.flush()
    np.save(shard_dir / "done.tmp.npy", done)
    os.replace(shard_dir / "done.tmp.npy", done_path)
    if failed:
        (shard_dir / "failed.txt").write_text("\n".join(failed) + "\n")
    print(f"shard done: {int(done.sum())}/{len(ids)} clips written, {len(failed)} failed", flush=True)


if __name__ == "__main__":
    main()
