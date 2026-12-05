"""Train one DAC-VAE / PE-Core experiment on the shared eight-frame cache."""
from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import yaml

from v2a_offscreen.eval.report import split_ids
from v2a_offscreen.training.train import train


EXPERIMENTS = {
    "query-decoder": ("decoder", False),
    "linear": ("linear", False),
    "audio-conv3": ("decoder", True),
}
CALIBRATION_STRENGTHS = [0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0]
TRAINING_FILES = ("ids.txt", "done.npy", "audio_tokens.npy", "video_tokens.npy", "lengths.npy")


def prepare_cache(cache: Path, data_cfg: dict, limit: int, stage_root: Path | None) -> Path:
    metadata = (cache / "meta.yaml").read_bytes()
    meta = yaml.safe_load(metadata)
    if (
        meta.get("format") != "dacvae-pe-core-v1"
        or meta.get("split") != "train-val"
        or (meta["audio"]["tokens"], meta["audio"]["dimension"]) != (250, 128)
        or (meta["video"]["frames"], meta["video"]["dimension"]) != (8, 1024)
    ):
        raise ValueError(f"Expected the eight-frame train/validation cache at {cache}.")

    train_ids, val_ids = (split_ids(data_cfg, split) for split in ("train", "val"))
    ids = train_ids + val_ids
    if sha256("\n".join(ids).encode()).hexdigest() != meta["clip_ids_sha256"]:
        raise ValueError("The cache does not match the ordered train and validation split lists.")
    if stage_root is None:
        print(f"Reading embeddings from {cache}", flush=True)
        return cache

    local_cache = stage_root / f"dacvae-pe-core-8frames-{sha256(metadata).hexdigest()[:12]}"
    local_cache.mkdir(parents=True, exist_ok=True)
    (local_cache / "meta.yaml").write_bytes(metadata)
    size = meta["shard_size"]
    shards = [ids[i:i + size] for i in range(0, len(ids), size)]
    selected = set(train_ids[:limit] + val_ids[:limit]) if limit else None
    planned = [
        (f"shard_{i:03d}_of_{len(shards):03d}", shard_ids)
        for i, shard_ids in enumerate(shards)
        if selected is None or selected.intersection(shard_ids)
    ]
    pending = [(name, rows) for name, rows in planned if not (local_cache / name).is_dir()]
    print(f"Staging {len(pending)} shard(s); {len(planned) - len(pending)} already local.", flush=True)
    for i, (name, rows) in enumerate(pending, 1):
        print(f"Copying shard {i}/{len(pending)}: {name}", flush=True)
        with TemporaryDirectory(prefix=".staging-", dir=local_cache) as temp:
            staged = Path(temp)
            for filename in TRAINING_FILES:
                copyfile(cache / name / filename, staged / filename)
            if (staged / "ids.txt").read_text().splitlines() != rows:
                raise ValueError(f"Unexpected clip IDs in {name}.")
            staged.rename(local_cache / name)
    return local_cache


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", required=True, choices=EXPERIMENTS)
    parser.add_argument("--mode", default="smoke", choices=("smoke", "full"))
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--stage-root", type=Path, help="Reuse and stage needed shards on local disk")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--text-queries", type=Path, help="PE-AV text.npz for QueryDecoder")
    args = parser.parse_args()
    kind, temporal_conv = EXPERIMENTS[args.experiment]
    if kind == "decoder" and (args.text_queries is None or not args.text_queries.is_file()):
        parser.error("QueryDecoder requires --text-queries pointing to the team's text.npz.")

    cfg = yaml.safe_load(Path("configs/model/v1_av.yaml").read_text())
    data_cfg = yaml.safe_load(Path("configs/data/vggsound.yaml").read_text())
    cfg["model"].update(kind=kind, audio_temporal_conv=temporal_conv)
    if kind == "decoder":
        cfg["text_queries_file"] = str(args.text_queries.resolve())
    full = args.mode == "full"
    limit = 0 if full else 64
    cfg["require_complete_cache"] = full
    if full:
        cfg["calibration"]["strengths"] = CALIBRATION_STRENGTHS
    else:
        cfg["train"].update(epochs=1, warmup_epochs=0)
        cfg["calibration"]["enabled"] = False

    cfg["embeddings"] = str(prepare_cache(args.cache, data_cfg, limit, args.stage_root).resolve())
    run_dir = args.run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "requested_config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    print(f"Run directory: {run_dir}", flush=True)
    best = train(cfg, data_cfg, run_dir.name, limit=limit, log=lambda line: print(line, flush=True), run_dir=run_dir)
    print(f"best epoch {best['epoch']}: off-screen AP {best['offscreen_ap']:.3f}, "
          f"mAP A {best['map_a']:.3f}, mAP V {best['map_v']:.3f}")


if __name__ == "__main__":
    main()
