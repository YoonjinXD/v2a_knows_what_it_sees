"""Oracle check for v3: what if the off-screen decoder got the true answer for A, V or both?

v3's decoder reads the A / V answers (logits) of the frozen v1 decoders. Here one or both of them are replaced with
the VGGSounder answer key on the val clips, the trained decoder (each seed's best.pt) is run again, and the
off-screen score is re-scored with the same metrics as every run (one threshold, tuned on val per condition).

A true answer has to be a logit. Two encodings, both kept a little above / below the model's own answers so the
order inside a label stays the model's (no ties):
    typical  label 1 -> median of the model's logits on true positives, 0 -> median on true negatives (per A / V):
             confident answers of the size the decoder saw in training
    hard     label 1 -> +6, 0 -> -6 (the decoder's answer features saturate at |z| = 6..12)

    python method_b/scripts/v3_oracle.py                     # runs v3, v3_s1 -> evaluation/results/v3_oracle/
    python method_b/scripts/v3_oracle.py --runs v3 --outputs outputs/stage1

Needs outputs/stage1/<run>/best.pt and evaluation/results/<run>/val_logits.npz. Val only; never test.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from v2a_offscreen.eval.metrics import evaluate
from v2a_offscreen.eval.report import AnswerKey
from v2a_offscreen.models.v3 import load_v3
from v2a_offscreen.training.common import pick_device
from v2a_offscreen.training.train_v3 import predict_off

CONDITIONS = [("model A, model V", False, False), ("model A, true V", False, True),
              ("true A, model V", True, False), ("true A, true V", True, True)]
EPS = 1e-3  # keeps the model's order inside each label


def true_logits(z: np.ndarray, y: np.ndarray, encoding: str) -> np.ndarray:
    """0/1 labels y (N, C) -> logits, with the model's z (N, C) as a tie-break."""
    if encoding == "typical":
        pos, neg = float(np.median(z[y == 1])), float(np.median(z[y == 0]))
    elif encoding == "hard":
        pos, neg = 6.0, -6.0
    else:
        raise ValueError(encoding)
    return (np.where(y == 1, pos, neg) + EPS * np.tanh(z)).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="+", default=["v3", "v3_s1"])
    parser.add_argument("--outputs", default="outputs/stage1", help="where <run>/best.pt is")
    parser.add_argument("--results", default="evaluation/results", help="where <run>/val_logits.npz is")
    parser.add_argument("--data_config", default="configs/data/vggsound.yaml")
    parser.add_argument("--out", default="evaluation/results/v3_oracle")
    parser.add_argument("--batch_size", type=int, default=16, help="clips per forward pass (memory: ~25 MB per clip)")
    args = parser.parse_args()

    key = AnswerKey(yaml.safe_load(Path(args.data_config).read_text()))
    device = pick_device()
    print(f"device {device}, batch size {args.batch_size}", flush=True)
    rows = []
    for run in args.runs:
        with np.load(Path(args.results, run, "val_logits.npz"), allow_pickle=False) as f:
            clips, z_a, z_v = [str(c) for c in f["clips"]], f["z_a"].astype(np.float32), f["z_v"].astype(np.float32)
        y = key.targets(clips)
        model, ckpt = load_v3(Path(args.outputs, run, "best.pt"), device)
        print(f"{run}: best epoch {ckpt['epoch']}, {len(clips)} val clips", flush=True)
        for enc in ["typical", "hard"]:
            ta, tv = true_logits(z_a, y[..., 0], enc), true_logits(z_v, y[..., 1], enc)
            for cond, use_a, use_v in CONDITIONS:
                za, zv = (ta if use_a else z_a), (tv if use_v else z_v)
                z_off = predict_off(model, torch.from_numpy(za), torch.from_numpy(zv), device, args.batch_size)
                dec = evaluate(za, zv, y, z_off=z_off)
                prod = evaluate(za, zv, y)  # the product rule σ(z_A)(1 − σ(z_V)) on the same answers
                rows.append({"run": run, "encoding": enc, "condition": cond,
                             "f1_off": dec["f1_off"], "map_off": dec["map_off"], "t_o": dec["t_o"],
                             "f1_off_product": prod["f1_off"], "map_off_product": prod["map_off"]})
                print(f"  {enc:7s} {cond:17s} decoder F1 {dec['f1_off']:.3f} mAP {dec['map_off']:.3f} | "
                      f"product F1 {prod['f1_off']:.3f} mAP {prod['map_off']:.3f}", flush=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "oracle.json").write_text(json.dumps(rows, indent=1))
    lines = ["# v3 oracle: true answers fed to the off-screen decoder (val)", "",
             f"Runs {', '.join(args.runs)}; mean ± std over runs. F1 at the best threshold for each condition; "
             "mAP = off-screen Macro AP. Product = σ(z_A)(1 − σ(z_V)) on the same answers.", ""]
    for enc in ["typical", "hard"]:
        lines += [f"## true answers encoded as `{enc}`", "",
                  "| Answers | Decoder F1 | Decoder mAP | Product F1 | Product mAP |", "|---|---|---|---|---|"]
        for cond, _, _ in CONDITIONS:
            r = [x for x in rows if x["encoding"] == enc and x["condition"] == cond]
            cells = [f"{np.mean([x[k] for x in r]):.3f} ± {np.std([x[k] for x in r]):.3f}"
                     for k in ("f1_off", "map_off", "f1_off_product", "map_off_product")]
            lines.append(f"| {cond} | " + " | ".join(cells) + " |")
        lines.append("")
    (out / "summary.md").write_text("\n".join(lines))
    print(f"wrote {out}/summary.md")


if __name__ == "__main__":
    main()
