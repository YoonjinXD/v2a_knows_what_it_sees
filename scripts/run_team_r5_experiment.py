"""Run the team's pinned v1_r5_off_mixup trainer on DAC-VAE / PE-Core tokens."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import yaml

from run_dacvae_experiment import prepare_cache
from v2a_offscreen.data.embeddings import EmbeddingStore
from v2a_offscreen.data.vggsounder import load_classes
from v2a_offscreen.eval.report import split_ids

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", default="smoke", choices=("smoke", "full"))
    parser.add_argument("--no-augmentation", action="store_true", help="Train without token augmentation")
    parser.add_argument("--max-epochs", type=int, help="Stop earlier while keeping the original learning-rate schedule")
    parser.add_argument("--team-source", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--stage-root", type=Path)
    parser.add_argument("--text-queries", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()

    team = args.team_source.resolve()
    reference = json.loads((team / "run.json").read_text())
    if reference["name"] != "v1_r5_off_mixup":
        raise ValueError("Expected the pinned team recipe v1_r5_off_mixup.")
    cfg = reference["config"]
    if args.no_augmentation:
        cfg["augment"] = {}
    data_cfg = yaml.safe_load((team / "configs/data/vggsound.yaml").read_text())
    for key in ("split_dir", "exclude"):
        data_cfg[key] = str(team / data_cfg[key])
    data_cfg["labels_dir"] = str(Path(data_cfg["labels_dir"]).resolve())

    text_path = args.text_queries.resolve()
    classes = load_classes(Path(data_cfg["labels_dir"]) / data_cfg["classes_csv"])
    with np.load(text_path, allow_pickle=False) as text:
        if text["classes"].astype(str).tolist() != classes:
            raise ValueError("The class order in text.npz does not match classes.csv.")

    limit = 64 if args.mode == "smoke" else 0
    if limit:
        cfg["train"].update(epochs=1, warmup_epochs=0)
    elif args.max_epochs is not None:
        scheduled_epochs = cfg["train"]["epochs"]
        if not 1 <= args.max_epochs <= scheduled_epochs:
            parser.error(f"--max-epochs must be between 1 and {scheduled_epochs}.")
        cfg["train"]["max_epochs"] = args.max_epochs
        print(f"Stopping after {args.max_epochs} of {scheduled_epochs} scheduled epochs.", flush=True)
    cache = prepare_cache(args.cache, data_cfg, limit, args.stage_root).resolve()
    store = EmbeddingStore(cache, tokens_only=True)
    for split in ("train", "val"):
        expected = split_ids(data_cfg, split)
        if limit:
            expected = expected[:limit]
        missing = sum(clip not in store for clip in expected)
        if missing:
            raise ValueError(f"Missing {missing} required {split} clips in {cache}.")
    del store

    run_dir = args.run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=False)
    for name in ("checkpoints", "metrics"):
        (run_dir / name).mkdir()
    cfg.update(
        source_embedding_cache=str(args.cache.resolve()),
        source_text_queries=str(text_path),
        team_source_commit=reference["git"],
    )

    # The team trainer expects text.npz inside the cache and uses fixed output paths.
    # A temporary working directory provides that layout without copying embeddings.
    with TemporaryDirectory(prefix="v2a-team-r5-") as temp:
        work = Path(temp)
        view = work / "embeddings"
        view.mkdir()
        for source in [cache / "meta.yaml", *sorted(cache.glob("shard_*"))]:
            (view / source.name).symlink_to(source)
        (view / "text.npz").symlink_to(text_path)
        cfg["embeddings"] = str(view)
        requested_config = run_dir / "requested_config.yaml"
        requested_config.write_text(yaml.safe_dump(cfg, sort_keys=False))
        data_path = work / "data.yaml"
        data_path.write_text(yaml.safe_dump(data_cfg))

        for parent, target in (("outputs", "checkpoints"), ("results", "metrics")):
            stage1_dir = work / parent / "stage1"
            stage1_dir.mkdir(parents=True)
            (stage1_dir / run_dir.name).symlink_to(run_dir / target, target_is_directory=True)

        # Call train directly because the CLI refuses pre-existing output directories.
        entry = (
            "import sys, yaml; from pathlib import Path; from v2a_offscreen.training.train import train; "
            "config, data, name, limit = sys.argv[1:]; "
            "train(yaml.safe_load(Path(config).read_text()), yaml.safe_load(Path(data).read_text()), "
            "name, limit=int(limit), log=lambda line: print(line, flush=True))"
        )
        print(f"Run directory: {run_dir}", flush=True)
        completed = subprocess.run(
            [sys.executable, "-u", "-c", entry, str(requested_config), str(data_path), run_dir.name, str(limit)],
            cwd=work,
            env={**os.environ, "PYTHONPATH": str(team / "src")},
        )
        raise SystemExit(completed.returncode)


if __name__ == "__main__":
    main()
