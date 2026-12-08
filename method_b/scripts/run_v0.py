"""v0: zero-shot Stage 1 with no training (Section 9). Scores every class with PE-AV's own heads.

    python method_b/scripts/run_v0.py --embeddings data/embeddings/pe-av-large            # on val
    python method_b/scripts/run_v0.py --embeddings <dir> --split val --limit 64 --name smoke

z_a = audio_emb · text_audio(class prompt) * scale + bias   (PE-AV's audio-text match logit)
z_v = video_emb · text_video(class prompt) * scale + bias   (video-text)

The class prompt is the mean of the prompt templates' text embeddings (the queries v1 uses too). Two global
thresholds (one per head) are tuned on val and every metric of eval/metrics.py is computed. Writes
evaluation/results/v0/<name>/: summary.md, eval.json, per_class.csv, val_logits.npz. Test split only with --final.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import yaml

from v2a_offscreen.data.embeddings import EmbeddingStore
from v2a_offscreen.encoders.pe_av import match_logits
from v2a_offscreen.eval.report import AnswerKey, split_ids, v0_sanity, write_eval, write_v0_summary


def v0_logits(store: EmbeddingStore, clips: list[str], template: str = "mean") -> tuple[np.ndarray, np.ndarray]:
    """Raw v0 logits (z_a, z_v), each (N, C)."""
    text, p = store.text(), store.meta["logit_params"]
    pick = (lambda a: a.mean(0)) if template == "mean" else (lambda a: a[int(template)])
    return (match_logits(store.get("audio_emb", clips), pick(text["text_audio"]), p["audio_text_scale"],
                         p["audio_text_bias"]),
            match_logits(store.get("video_emb", clips), pick(text["text_video"]), p["video_text_scale"],
                         p["video_text_bias"]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/data/vggsound.yaml")
    parser.add_argument("--embeddings", default="data/embeddings/pe-av-large")
    parser.add_argument("--split", default="val")
    parser.add_argument("--template", default="mean", help="prompt template index into text.npz, or mean")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--name", default=None, help="evaluation/results/v0/<name> (default: encoder dir name)")
    parser.add_argument("--final", action="store_true", help="required to evaluate on the locked test split")
    args = parser.parse_args()
    if args.split == "test" and not args.final:
        raise SystemExit("the test split is locked; pass --final only for the final evaluation")

    cfg = yaml.safe_load(Path(args.config).read_text())
    store = EmbeddingStore(args.embeddings)
    clips = [c for c in split_ids(cfg, args.split) if c in store]
    if args.limit:
        clips = clips[: args.limit]
    if not clips:
        raise SystemExit(f"no {args.split} clips in {args.embeddings}")
    key = AnswerKey(cfg)
    z_a, z_v = v0_logits(store, clips, args.template)
    out = Path("evaluation/results/v0") / (args.name or Path(args.embeddings).name)
    m = write_eval(out, z_a, z_v, clips, key, extra={"template": args.template, **v0_sanity(z_a, z_v, clips, key)})
    write_v0_summary(out, m, Path(args.embeddings).name, args.split)
    print((out / "summary.md").read_text())


if __name__ == "__main__":
    main()
