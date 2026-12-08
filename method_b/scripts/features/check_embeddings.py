"""Check an embedding store and summarize it (after pipeline step 4).

    python method_b/scripts/features/check_embeddings.py --embeddings data/embeddings/pe-av-large \
        --out data/reports/embeddings.md

Counts per split, missing / failed clips, shapes, NaN/Inf on a sample, real lengths, extraction speed (from the
extraction logs when given), disk use.
"""
from __future__ import annotations

import argparse
import re
import subprocess
from pathlib import Path

import numpy as np
import yaml

from v2a_offscreen.data.embeddings import POOLED, TOKENS, EmbeddingStore
from v2a_offscreen.data.reports import write_section


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/data/vggsound.yaml")
    parser.add_argument("--embeddings", default="data/embeddings/pe-av-large")
    parser.add_argument("--logs", default=None, help="directory with the extraction logs (*.log)")
    parser.add_argument("--out", default="data/reports/embeddings.md", help="report; this store is one section")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    root = Path(args.embeddings)
    store = EmbeddingStore(root)

    lines = [f"Encoder `{store.meta['encoder']}`, created {store.meta['created']}, "
             f"transformers {store.meta['transformers']}, torch {store.meta['torch']}.", ""]
    lines += ["| Split | Clips in split | Extracted | Missing |", "|---|---|---|---|"]
    for s in ("train", "val", "test"):
        ids = Path(cfg["split_dir"], f"{s}.txt").read_text().split()
        have = sum(c in store for c in ids)
        lines.append(f"| {s} | {len(ids):,} | {have:,} | {len(ids) - have:,} |")
    failed = [c for f in sorted(root.glob("shard_*/failed.txt")) for c in f.read_text().split()]
    first = f" (first: {', '.join(failed[:5])})" if failed else ""
    lines += ["", f"- Clips that failed to decode: {len(failed)}{first}"]

    rng = np.random.default_rng(0)
    sample = list(rng.choice(store.ids, size=min(200, len(store)), replace=False))
    shapes, bad = {}, []
    for k in [*TOKENS, *POOLED]:
        x = store.get(k, sample).astype(np.float32)
        shapes[k] = x.shape[1:]
        if not np.isfinite(x).all():
            bad.append(k)
    lengths = store.get("lengths", store.ids)
    lines += [
        "- Shapes per clip: " + ", ".join(f"{k} {v}" for k, v in shapes.items()),
        f"- NaN/Inf in a 200-clip sample: {', '.join(bad) if bad else 'none'}",
        f"- Real audio tokens < 250: {int((lengths[:, 0] < 250).sum())} clips; real frames < 300: "
        f"{int((lengths[:, 1] < 300).sum())} clips (padded)",
        f"- Logit params: {store.meta['logit_params']}",
    ]
    try:
        du = subprocess.run(["du", "-sh", str(root)], capture_output=True, text=True).stdout.split()[0]
        lines.append(f"- Disk: {du}")
    except Exception:  # noqa: BLE001
        pass
    if args.logs:
        rates = [float(m) for f in Path(args.logs).glob("*.log")
                 for m in re.findall(r"([\d.]+) clips/s", f.read_text())[-1:]]
        gpus = sorted({ln.strip() for f in Path(args.logs).glob("*.log") for ln in f.read_text().splitlines()
                       if ln.startswith("GPU: ")})
        if rates:
            lines.append(f"- Speed per shard (last report): {', '.join(f'{r:.2f}' for r in rates)} clips/s; "
                         f"GPUs: {', '.join(g[5:] for g in gpus)}")
    write_section(args.out, "Embedding checks", root.name, lines)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
