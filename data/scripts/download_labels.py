"""Download the VGGSounder labels (v1.0) and the HF media index, pinned and checksummed.

Standard library only, so it also runs with the system python3 on the cluster's data transfer node.

    python data/scripts/download_labels.py                 # -> data/raw/vggsounder/labels/
    python data/scripts/download_labels.py --out <dir>

Files:
  classes.csv                        309 classes (index, mid, display_name)
  vggsounder+background-music.csv    all labeled clips, one row per (clip, label); the one we use
  vggsounder.csv                     same, but clips with background music removed
  hf_metadata.csv                    the 15,446 clips with media on HuggingFace (11hu83/vggsound),
                                     with their original single VGGSound label
"""
from __future__ import annotations

import argparse
import hashlib
import urllib.parse
import urllib.request
from pathlib import Path

# github.com/Bizilizi/VGGSounder, release 1.0 (2026-06-30, Dawid-Skene merged labels)
VGGSOUNDER_COMMIT = "5a91bf6851d8cbf830d85b00ba0953f1befaffa4"
# huggingface.co/datasets/11hu83/vggsound (the media source used by the vggsounder package)
HF_DATASET = "11hu83/vggsound"
HF_REVISION = "dc7815aa65132c48f070686e0004180f03b5abcf"

FILES = {
    "classes.csv": (
        f"https://raw.githubusercontent.com/Bizilizi/VGGSounder/{VGGSOUNDER_COMMIT}/vggsounder/data/classes.csv",
        "90a5cd19345019f50d0c3540629c1f4cde33266f00c57ce0cf67cd69835993c2",
    ),
    "vggsounder+background-music.csv": (
        f"https://raw.githubusercontent.com/Bizilizi/VGGSounder/{VGGSOUNDER_COMMIT}/vggsounder/data/"
        + urllib.parse.quote("vggsounder+background-music.csv"),
        "6279875ac93df11d90b1a9d60da7dee89073ce233b0843759856bc72e00396ba",
    ),
    "vggsounder.csv": (
        f"https://raw.githubusercontent.com/Bizilizi/VGGSounder/{VGGSOUNDER_COMMIT}/vggsounder/data/vggsounder.csv",
        "400979ea3dee34bed145d3fd96966e16689352df63b645c4730caf8eb2cacb06",
    ),
    "hf_metadata.csv": (
        f"https://huggingface.co/datasets/{HF_DATASET}/resolve/{HF_REVISION}/metadata.csv",
        "ee33aad8015c53d0fa028e37a4c1b24318c48a03d38e8235696bd590b8660682",
    ),
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="data/raw/vggsounder/labels")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    for name, (url, expected) in FILES.items():
        path = out / name
        if path.exists() and sha256(path) == expected:
            print(f"ok (cached)  {name}")
            continue
        tmp = path.with_suffix(path.suffix + ".part")
        urllib.request.urlretrieve(url, tmp)
        got = sha256(tmp)
        if got != expected:
            tmp.unlink()
            raise SystemExit(f"checksum mismatch for {name}: expected {expected}, got {got}")
        tmp.replace(path)
        print(f"ok           {name}")
    print(f"labels in {out}")


if __name__ == "__main__":
    main()
