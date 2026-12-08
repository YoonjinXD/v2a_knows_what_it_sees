"""Download one split's clips to this machine (the laptop keeps the val split only).

    python data/scripts/download_split.py --split val          # ~765 clips, ~1.5 GB -> data/raw/vggsounder/clips/
    python data/scripts/download_split.py --split val --limit 50

Same layout and pinned source as the full download (HF 11hu83/vggsound at a fixed revision), so every script and the
notebooks work unchanged. Excluded clips (data/splits/exclude.csv) are skipped. The test split is refused: it
stays locked until the final evaluation. Files are checked against their HTTP length; run
data/scripts/verify_media.py afterwards to probe them.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

from v2a_offscreen.data.download import fetch, media_url
from v2a_offscreen.eval.report import split_ids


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

    jobs = [(media_url(c, name), out / c / name) for c in clips for name in ("video.mp4", "audio.wav")]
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
