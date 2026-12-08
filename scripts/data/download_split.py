"""Download one split's clips to this machine (the laptop keeps the val split only).

    python scripts/download_split.py --split val          # ~765 clips, ~1.5 GB -> data/raw/vggsounder/clips/
    python scripts/download_split.py --split val --limit 50

Same layout and pinned source as the cluster (HF 11hu83/vggsound at a fixed revision), so every script and the
notebooks work unchanged. Excluded clips (data/splits/exclude.csv) are skipped. The test split is refused: it
stays locked until the final evaluation. Files are checked against their HTTP length; run
scripts/verify_media.py afterwards to probe them.
"""
from __future__ import annotations

import argparse
import os
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

from v2a_offscreen.eval.report import split_ids

HF_BASE = "https://huggingface.co/datasets/11hu83/vggsound/resolve/dc7815aa65132c48f070686e0004180f03b5abcf"


def fetch(url: str, dest: Path, retries: int = 3) -> int:
    """Download url to dest unless it is already complete. Returns bytes downloaded."""
    if dest.exists() and dest.stat().st_size > 0:
        return 0
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                expected = int(r.headers.get("Content-Length", -1))
                data = r.read()
            if expected >= 0 and len(data) != expected:
                raise OSError(f"short read {len(data)}/{expected}")
            tmp.write_bytes(data)
            os.replace(tmp, dest)
            return len(data)
        except OSError:
            if attempt == retries - 1:
                raise
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/data/vggsound.yaml")
    parser.add_argument("--split", default="val", choices=["train", "val"])
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    clips = split_ids(cfg, args.split)
    if args.limit:
        clips = clips[: args.limit]
    out = Path(cfg["clips_dir"])

    jobs = [(f"{HF_BASE}/{kind}/{c}/{name}", out / c / name)
            for c in clips for kind, name in (("video", "video.mp4"), ("audio", "audio.wav"))]
    total, failed = 0, []
    with ThreadPoolExecutor(args.threads) as pool:
        futures = {pool.submit(fetch, url, dest): dest for url, dest in jobs}
        for i, (fut, dest) in enumerate(futures.items(), 1):
            try:
                total += fut.result()
            except OSError as e:
                failed.append(f"{dest}: {e}")
            if i % 200 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} files, {total / 1e9:.2f} GB new", flush=True)
    print(f"{len(clips)} {args.split} clips in {out}; {len(failed)} failed")
    for f in failed[:20]:
        print("FAILED", f)


if __name__ == "__main__":
    main()
