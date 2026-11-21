"""Download the frozen encoder to data/models/<model>/, pinned and sha256-checked (laptop version of
cluster/03_download_model.sh; standard library only).

    python scripts/download_model.py                  # facebook/pe-av-large, 8.9 GB

Resumable: complete files that match their checksum are skipped; partial files continue where they stopped.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import urllib.request
from pathlib import Path

REVISIONS = {"pe-av-large": "0d24878d4107d64bef49e53602fc34ce6f94f6d8"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path, size: int) -> None:
    part = dest.with_suffix(dest.suffix + ".part")
    have = part.stat().st_size if part.exists() else 0
    req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
    with urllib.request.urlopen(req, timeout=120) as r, open(part, "ab" if have else "wb") as f:
        if have and r.status != 206:  # server ignored the range: start over
            f.seek(0)
            f.truncate()
            have = 0
        done = have
        while chunk := r.read(1 << 22):
            f.write(chunk)
            done += len(chunk)
            if size > 1e8 and done % (1 << 30) < (1 << 22):
                print(f"  {dest.name}: {done / 1e9:.1f} / {size / 1e9:.1f} GB", flush=True)
    os.replace(part, dest)


def fast_download(repo: str, rev: str, name: str, out: Path) -> bool:
    """Use huggingface_hub (parallel xet chunks, resumable) when it is installed; False to fall back."""
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        return False
    print(f"  {name}: downloading with huggingface_hub", flush=True)
    hf_hub_download(repo_id=repo, filename=name, revision=rev, local_dir=out)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="pe-av-large", choices=sorted(REVISIONS))
    parser.add_argument("--out", default=None, help="default: data/models/<model>")
    args = parser.parse_args()
    rev = REVISIONS[args.model]
    out = Path(args.out or f"data/models/{args.model}")
    out.mkdir(parents=True, exist_ok=True)
    manifest = Path("cluster/manifests") / f"{args.model}.txt"
    for line in manifest.read_text().splitlines():
        expected, name, size = line.split()
        dest = out / name
        if dest.exists() and dest.stat().st_size == int(size) and sha256(dest) == expected:
            print(f"ok (cached)  {name}")
            continue
        if int(size) > 1e8 and fast_download(f"facebook/{args.model}", rev, name, out):
            pass  # big file: parallel, resumable Hugging Face client (several times faster than one connection)
        else:
            download(f"https://huggingface.co/facebook/{args.model}/resolve/{rev}/{name}", dest, int(size))
        got = sha256(dest)
        if got != expected:
            dest.unlink()
            raise SystemExit(f"checksum mismatch for {name}: expected {expected}, got {got}; run again")
        print(f"ok           {name}")
    print(f"facebook/{args.model} at {rev} in {out}")


if __name__ == "__main__":
    main()
