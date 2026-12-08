"""Unpack the HF parquet shards into one folder per clip: <clips_dir>/<clip id>/{video.mp4,audio.wav}.

    python data/scripts/extract_parquet.py --workers 8

Idempotent: a file that already exists with the right size is skipped, so it can be re-run.
"""
from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq
import yaml


def _write(path: Path, data: bytes) -> bool:
    if path.exists() and path.stat().st_size == len(data):
        return False
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_bytes(data)
    os.replace(tmp, path)
    return True


def extract_shard(shard: str, clips_dir: str) -> tuple[str, int, int, list[str]]:
    """Returns (shard name, rows, files written, clip ids)."""
    rows = written = 0
    ids: list[str] = []
    for batch in pq.ParquetFile(shard).iter_batches(batch_size=32, columns=["video_id", "video", "audio"]):
        d = batch.to_pydict()
        for vid, video, audio in zip(d["video_id"], d["video"], d["audio"]):
            out = Path(clips_dir) / vid
            out.mkdir(parents=True, exist_ok=True)
            written += _write(out / "video.mp4", video) + _write(out / "audio.wav", audio)
            rows += 1
            ids.append(vid)
    return Path(shard).name, rows, written, ids


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/data/vggsound.yaml")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    shards = sorted(Path(cfg["parquet_dir"]).glob("*.parquet"))
    if not shards:
        raise SystemExit(f"no parquet shards in {cfg['parquet_dir']} (run method_b/pipeline/01_download_data.sh first)")

    all_ids: list[str] = []
    with ProcessPoolExecutor(args.workers) as pool:
        futures = [pool.submit(extract_shard, str(s), cfg["clips_dir"]) for s in shards]
        for f in futures:
            name, rows, written, ids = f.result()
            all_ids += ids
            print(f"{name}: {rows} clips, {written} files written")
    dup = len(all_ids) - len(set(all_ids))
    print(f"total: {len(shards)} shards, {len(all_ids)} rows, {len(set(all_ids))} unique clips, {dup} duplicates")
    if dup:
        raise SystemExit("duplicate clip ids across shards")


if __name__ == "__main__":
    main()
