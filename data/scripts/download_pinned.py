"""Download pinned files and check them against data/manifests/<what>.txt (standard library and this package;
huggingface_hub is used for big files when it is installed, because it is several times faster).

    python data/scripts/download_pinned.py media          # VGGSound: 31 parquet shards, 31 GB
    python data/scripts/download_pinned.py pe-av-large    # facebook/pe-av-large, 8.9 GB
    python data/scripts/download_pinned.py ast-audioset   # MIT/ast-finetuned-audioset-10-10-0.4593, 346 MB

Media go to data/raw/vggsounder/parquet/, models to data/models/<name>/.

A manifest line is "<hash> <file> <bytes>": a sha256 (64 hex), or, for small files Hugging Face keeps outside LFS,
the git blob sha1 it lists (40 hex). Resumable: files that match are skipped, partial files continue.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import tempfile
import time
import urllib.request
from pathlib import Path

from v2a_offscreen.data.reports import write_section

SOURCES = {  # name -> (Hugging Face repo, repo type, pinned revision, folder in the repo, local folder)
    "media": ("11hu83/vggsound", "dataset", "dc7815aa65132c48f070686e0004180f03b5abcf", "data",
              "data/raw/vggsounder/parquet"),
    "pe-av-large": ("facebook/pe-av-large", "model", "0d24878d4107d64bef49e53602fc34ce6f94f6d8", "",
                    "data/models/pe-av-large"),
    "ast-audioset": ("MIT/ast-finetuned-audioset-10-10-0.4593", "model", "f826b80d28226b62986cc218e5cec390b1096902", "",
                     "data/models/ast-audioset"),
}


def checksum(path: Path, expected: str) -> str:
    """The file's hash in the manifest's kind: sha256, or the git blob sha1 (40 hex)."""
    h = hashlib.sha1(b"blob %d\0" % path.stat().st_size) if len(expected) == 40 else hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path, size: int) -> None:
    """One connection, resumable through a .part file."""
    part = dest.with_suffix(dest.suffix + ".part")
    have = part.stat().st_size if part.exists() else 0
    req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
    with urllib.request.urlopen(req, timeout=120) as r, open(part, "ab" if have else "wb") as f:
        if have and r.status != 206:  # the server ignored the range: start over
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


def fast_download(repo: str, repo_type: str, rev: str, filename: str, dest: Path) -> bool:
    """huggingface_hub (parallel, resumable) when it is installed; False to fall back to download()."""
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        return False
    print(f"  {dest.name}: downloading with huggingface_hub", flush=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        got = hf_hub_download(repo_id=repo, repo_type=repo_type, filename=filename, revision=rev, local_dir=tmp)
        shutil.move(got, dest)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=sorted(SOURCES))
    parser.add_argument("--out", default=None, help="default: the source's local folder (see above)")
    parser.add_argument("--report", default=None, help="default: data/reports/downloads.md (one section each)")
    args = parser.parse_args()
    repo, repo_type, rev, folder, default_out = SOURCES[args.what]
    out = Path(args.out or default_out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = Path("data/manifests") / f"{args.what}.txt"
    prefix = f"{folder}/" if folder else ""
    base = f"https://huggingface.co/{'datasets/' if repo_type == 'dataset' else ''}{repo}/resolve/{rev}/{prefix}"
    t0, lines = time.time(), manifest.read_text().splitlines()
    for line in lines:
        expected, name, size = line.split()
        dest = out / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists() and dest.stat().st_size == int(size) and checksum(dest, expected) == expected:
            print(f"ok (cached)  {name}")
            continue
        if not (int(size) > 1e8 and fast_download(repo, repo_type, rev, prefix + name, dest)):
            download(base + name, dest, int(size))
        got = checksum(dest, expected)
        if got != expected:
            dest.unlink()
            raise SystemExit(f"checksum mismatch for {name}: expected {expected}, got {got}; run again")
        print(f"ok           {name}")
    report = Path(args.report or "data/reports/downloads.md")
    write_section(report, "Downloads", args.what, [f"- {repo} at `{rev}`: {len(lines)} files verified against "
                  f"`{manifest}`; {sum(int(x.split()[2]) for x in lines) / 1e9:.1f} GB in `{out}`; "
                  f"took {(time.time() - t0) / 60:.0f} min"])
    print(f"{repo} at {rev} in {out}; report: {report}")


if __name__ == "__main__":
    main()
