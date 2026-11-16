"""v0: zero-shot Stage 1 with no training (Section 9). Scores every class with PE-AV's own heads.

    python scripts/run_v0.py --embeddings data/embeddings/pe-av-large            # on val
    python scripts/run_v0.py --embeddings <dir> --split val --limit 64 --name smoke

A = sigmoid(audio_emb · text_audio(class prompt) * scale + bias)   (PE-AV's audio-text match probability)
V = sigmoid(video_emb · text_video(class prompt) * scale + bias)   (video-text)

Evaluated once per prompt template and for the template average. Writes results/stage1/v0/<name>/:
summary.md, metrics.json, per_class.csv (best template). Test split only with --final.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from v2a_offscreen.data.embeddings import EmbeddingStore
from v2a_offscreen.encoders.pe_av import match_probability
from v2a_offscreen.eval.metrics import stage1_metrics
from v2a_offscreen.eval.report import MAIN_KEYS, SLICE_KEYS, AnswerKey, metrics_table, per_class_table, split_ids


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/data/vggsound.yaml")
    parser.add_argument("--embeddings", default="data/embeddings/pe-av-large")
    parser.add_argument("--split", default="val")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--name", default=None, help="results/stage1/v0/<name> (default: encoder dir name)")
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
    targets, slices = key.targets(clips), key.slices(clips)
    text, p = store.text(), store.meta["logit_params"]
    audio_emb, video_emb = store.get("audio_emb", clips), store.get("video_emb", clips)
    templates = [str(t) for t in text["templates"]]

    variants: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for i, tpl in enumerate(templates):
        variants[f'"{tpl}"'] = (text["text_audio"][i], text["text_video"][i])
    variants["template mean"] = (text["text_audio"].mean(0), text["text_video"].mean(0))

    results, probs = {}, {}
    for name, (ta, tv) in variants.items():
        prob_a = match_probability(audio_emb, ta, p["audio_text_scale"], p["audio_text_bias"])
        prob_v = match_probability(video_emb, tv, p["video_text_scale"], p["video_text_bias"])
        m = stage1_metrics(prob_a, prob_v, targets, slices)
        orig = key.original_label_index(clips)
        ok = orig >= 0
        m["top1_original_label_a"] = float((prob_a.argmax(1)[ok] == orig[ok]).mean())
        m["top1_original_label_v"] = float((prob_v.argmax(1)[ok] == orig[ok]).mean())
        m["mean_prob_a_positive"] = float(prob_a[targets[..., 0] > 0.5].mean())
        m["mean_prob_a_negative"] = float(prob_a[targets[..., 0] < 0.5].mean())
        results[name], probs[name] = m, (prob_a, prob_v)

    best = max(results, key=lambda k: results[k]["offscreen_ap"])
    out = Path("results/stage1/v0") / (args.name or Path(args.embeddings).name)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(results, indent=1))
    per_class_table(key.classes, *probs[best], targets).to_csv(out / "per_class.csv", index=False)

    b = results[best]
    lines = [
        f"# v0 zero-shot: {Path(args.embeddings).name} on {args.split} ({len(clips):,} clips)",
        "",
        "No training. A and V are PE-AV's own audio-text and video-text match probabilities for each class "
        "prompt. Thresholds for best F1 are tuned on this same split, so treat them as optimistic.",
        "",
        "## Main metrics",
        "",
        *metrics_table(results, MAIN_KEYS),
        "",
        "## Off-screen AP by clip slice",
        "",
        *metrics_table(results, SLICE_KEYS),
        "",
        "## Sanity checks",
        "",
        *metrics_table(results, ["top1_original_label_a", "top1_original_label_v", "mean_prob_a_positive",
                                 "mean_prob_a_negative"]),
        "",
        "Top-1 on the original single VGGSound label: the PE-AV paper reports 47.1% (A→T) and 48.0% (V→T) on "
        "VGGSound with its own prompts. Values far below that mean the encoder or preprocessing is broken.",
        "",
        f"Best template by off-screen AP: {best}: thresholds A ≥ {b['best_f1_audible_threshold']:.2f}, "
        f"V < {b['best_f1_visible_threshold']:.2f}. Per-class AP for it: `per_class.csv`.",
        "",
        f"Pairs: {b['audible_pairs']:,} audible, of which {b['offscreen_pairs']:,} off-screen.",
        "",
    ]
    (out / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
