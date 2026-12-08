"""Run the frozen AudioSet tagger AST once over the clips' audio and cache its outputs (v1 round 4, cluster step 8).

    python method_b/scripts/features/extract_ast.py  # all clips, one shard
    python method_b/scripts/features/extract_ast.py --ids val --limit 16 --out /tmp/ast_smoke  # smoke

The model is data/models/ast-audioset (bash method_b/cluster/03_download_model.sh ast-audioset; pinned). What
is kept per clip: method_b/v2a_offscreen/encoders/ast.py. Layout: the EmbeddingStore shards of
method_b/v2a_offscreen/data/embeddings.py,
with ast_tokens.npy (N, 102, 768) float16, ast_logits.npy (N, 527) float32, lengths.npy (N, 1) int32, done.npy.
Resumable: rows already marked done are skipped. Ends with a short report (clips written, failures, NaNs, and the
top AudioSet labels of a few val clips to check by eye) in method_b/cluster/reports/embeddings/ast-audioset.md.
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
from extract_embeddings import (
    select_ids,  # scripts/ is on the path when run as a script; same clip order as PE-AV
)
from torch.utils.data import DataLoader, Dataset

from v2a_offscreen.data.media import SECONDS, load_audio
from v2a_offscreen.encoders.ast import (
    AST,
    REPO,
    REVISION,
    SAMPLE_RATE,
    features,
    load_extractor,
    time_step_seconds,
)

CHECK_CLIPS = ["oRLzsvwP-0I_000030"]  # the notebooks' default val clip (wildfire + narrator): expect fire and speech


class Clips(Dataset):
    def __init__(self, clips_dir: Path, ids: list[str], extractor):
        self.dir, self.ids, self.extractor = clips_dir, ids, extractor

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, i: int):
        try:
            wav, real = load_audio(self.dir / self.ids[i] / "audio.wav", seconds=SECONDS, sample_rate=SAMPLE_RATE)
            ok = real > 0
        except Exception as e:  # noqa: BLE001 - a broken clip must not kill the job
            print(f"WARNING: {self.ids[i]}: {type(e).__name__}: {e}", flush=True)
            wav, real, ok = np.zeros(int(SECONDS * SAMPLE_RATE), np.float32), 0, False
        return i, torch.from_numpy(features(self.extractor, wav, real)), real, ok


def open_arrays(shard_dir: Path, n: int, n_tokens: int, hidden: int, n_labels: int) -> dict[str, np.ndarray]:
    specs = {"ast_tokens": ((n, n_tokens, hidden), np.float16), "ast_logits": ((n, n_labels), np.float32),
             "lengths": ((n, 1), np.int32)}
    out = {}
    for k, (shape, dtype) in specs.items():
        path = shard_dir / f"{k}.npy"
        out[k] = np.lib.format.open_memmap(path, mode="r+" if path.exists() else "w+", dtype=dtype, shape=shape)
    return out


def write_meta(out: Path, enc: AST, model: str) -> None:
    if (out / "meta.yaml").exists():
        return
    import transformers

    meta = {
        "encoder": model, "repo": REPO, "revision": REVISION,
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "transformers": str(transformers.__version__), "torch": str(torch.__version__),
        "audio": {"sample_rate": SAMPLE_RATE, "seconds": SECONDS, "input": "1024 log-mel frames x 128 (10 ms hop)"},
        "tokens": {"count": enc.n_tokens, "layout": "[pooled clip token; time steps]",
                   "time_step_seconds": time_step_seconds(enc.time_stride), "frequency_patches_averaged": enc.n_freq},
        "dims": {"ast_tokens": enc.hidden, "ast_logits": enc.num_labels},
    }
    tmp = out / f"meta.{os.getpid()}.yaml"
    tmp.write_text(yaml.safe_dump(meta, sort_keys=False))
    os.replace(tmp, out / "meta.yaml")


def extract(model: str, clips_dir: Path, ids: list[str], out: Path, shard: int = 0, num_shards: int = 1,
            batch_size: int = 32, workers: int = 4, report: Path | None = None) -> dict:
    """Extract one shard (resumable). Returns a small summary (also written to `report` if given)."""
    out.mkdir(parents=True, exist_ok=True)
    ids = ids[shard::num_shards]
    shard_dir = out / f"shard_{shard:03d}_of_{num_shards:03d}"
    shard_dir.mkdir(exist_ok=True)
    if (shard_dir / "ids.txt").exists() and (shard_dir / "ids.txt").read_text().split() != ids:
        raise SystemExit(f"{shard_dir} holds a different id list; use another --out")
    (shard_dir / "ids.txt").write_text("\n".join(ids) + "\n")

    t0 = time.time()
    enc = AST(model)
    print(f"loaded {model} on {enc.device} in {time.time() - t0:.0f}s", flush=True)
    write_meta(out, enc, model)
    arrays = open_arrays(shard_dir, len(ids), enc.n_tokens, enc.hidden, enc.num_labels)
    done_path = shard_dir / "done.npy"
    done = np.load(done_path) if done_path.exists() else np.zeros(len(ids), bool)
    todo = [i for i in range(len(ids)) if not done[i]]
    print(f"shard {shard}/{num_shards}: {len(ids)} clips, {len(todo)} to do", flush=True)

    def save_done() -> None:
        for a in arrays.values():
            a.flush()
        np.save(shard_dir / "done.tmp.npy", done)
        os.replace(shard_dir / "done.tmp.npy", done_path)

    loader = DataLoader(torch.utils.data.Subset(Clips(clips_dir, ids, load_extractor(model)), todo),
                        batch_size=batch_size, num_workers=workers, pin_memory=enc.device.type == "cuda")
    t0, n_done, failed = time.time(), 0, []
    for rows, x, real, ok in loader:
        res = enc.encode(x)
        rows, ok = rows.numpy(), ok.numpy().astype(bool)
        arrays["ast_tokens"][rows] = res["tokens"].astype(np.float16)
        arrays["ast_logits"][rows] = res["logits"]
        arrays["lengths"][rows, 0] = enc.lengths(real.numpy())
        failed += [ids[r] for r in rows[~ok]]
        done[rows[ok]] = True
        n_done += len(rows)
        if n_done % (20 * batch_size) < batch_size or n_done == len(todo):
            save_done()
            rate = n_done / (time.time() - t0)
            print(f"{n_done}/{len(todo)} clips, {rate:.1f} clips/s, eta {(len(todo) - n_done) / rate / 60:.0f} min",
                  flush=True)
    save_done()
    if failed:
        (shard_dir / "failed.txt").write_text("\n".join(failed) + "\n")

    written = np.flatnonzero(done)
    bad = [ids[i] for i in written if not np.isfinite(arrays["ast_tokens"][i].astype(np.float32)).all()]
    checks = [(c, enc.top_labels(arrays["ast_logits"][ids.index(c)])) for c in CHECK_CLIPS
              if c in ids and done[ids.index(c)]]
    summary = {"clips": len(ids), "written": int(done.sum()), "failed": failed, "non_finite": bad, "checks": checks}
    print(f"shard done: {summary['written']}/{len(ids)} clips written, {len(failed)} failed, {len(bad)} with NaN/inf",
          flush=True)
    if report is not None:
        lines = [
            "# AST (AudioSet tagger) embeddings",
            "",
            (f"- date: {datetime.datetime.now().isoformat(timespec='seconds')}; model: `{model}` ({REPO} at "
             f"`{REVISION[:7]}`); out: `{out}`"),
            (f"- shard {shard + 1} of {num_shards}: {summary['written']:,} / {len(ids):,} clips written; "
             f"{len(failed)} failed to load; {len(bad)} with NaN/inf tokens"),
            (f"- per clip: {enc.n_tokens} tokens x {enc.hidden} (pooled clip token + {enc.n_time} time steps of "
             f"{time_step_seconds(enc.time_stride):.1f} s) and {enc.num_labels} AudioSet logits"),
            "",
        ]
        for c, top in checks:
            lines += [f"Top AudioSet labels of `{c}` (val; check by eye):", "",
                      *[f"- {name}: {p:.2f}" for name, p in top], ""]
        if failed:
            more = " ..." if len(failed) > 20 else ""
            lines += ["Failed clips: " + ", ".join(f"`{c}`" for c in failed[:20]) + more,
                      ""]
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text("\n".join(lines))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/data/vggsound.yaml")
    parser.add_argument("--model", default="data/models/ast-audioset")
    parser.add_argument("--clips_dir", default=None, help="default: clips_dir from the config")
    parser.add_argument("--out", default=None, help="default: <embedding_dir>/ast-audioset")
    parser.add_argument("--ids", default="all", help="all | train | val | test | path to an id list")
    parser.add_argument("--limit", type=int, default=0, help="only the first N clips (smoke test)")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--report", default=None,
                        help="default: method_b/cluster/reports/embeddings/ast-audioset.md, "
                             "or <out>/report.md with --limit")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    ids = select_ids(cfg, args.ids)
    if args.limit:
        ids = ids[: args.limit]
    out = Path(args.out or Path(cfg["embedding_dir"]) / "ast-audioset")
    default_report = out / "report.md" if args.limit else "method_b/cluster/reports/embeddings/ast-audioset.md"
    report = Path(args.report or default_report)
    if args.num_shards > 1:
        report = report.with_name(f"{report.stem}_shard_{args.shard:03d}.md")
    extract(args.model, Path(args.clips_dir or cfg["clips_dir"]), ids, out, args.shard, args.num_shards,
            args.batch_size, args.workers, report)


if __name__ == "__main__":
    main()
