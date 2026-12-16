"""How many off-screen sounds does a V2A model generate? The trained off-screen classifier (v3) on generated audio.

The video stays the original val clip; only the audio changes. Three conditions, same 765 val clips (never test):

    real10s   the clip's own audio, 10 s: the saved val logits (evaluation/results/v3*/val_logits.npz)
    real8s    the clip's own audio cut to its first 8 s (the control: V2A outputs are 8 s long)
    <model>   the audio a V2A model generated for the clip, 8 s (MMAudio's public VGGSound test results)

VGGSounder labels the VGGSound test set, and V2A models train on VGGSound train, so these clips are unseen by them.

    python method_b/scripts/v2a_gen_offscreen.py fetch            # stream the MMAudio tar, keep the val clips only
    python method_b/scripts/v2a_gen_offscreen.py extract          # PE-AV over real8s and the generated audio
    python method_b/scripts/v2a_gen_offscreen.py score            # 4 cross-fit v1 runs -> A, V; v3 -> off-screen
    python method_b/scripts/v2a_gen_offscreen.py all              # the three in order

fetch streams the whole archive (12.9 GB for mmaudio_large_44k) through memory and writes only the val clips
(~0.4 GB). Outputs: data/raw/v2a_gen/<cond>/<clip>/{audio.wav, video.mp4 -> original},
data/embeddings/v2a_gen/<cond>/ (PE-AV store), evaluation/results/v2a_gen/<cond>.npz (clips, z_a, z_v, z_off_<v3 run>).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

import av
import numpy as np
import yaml
from scipy.io import wavfile

HF = "https://huggingface.co/datasets/hkchengrex/MMAudio-precomputed-results/resolve/main/{}_vggsound.tar"
RAW, EMB, RES = Path("data/raw/v2a_gen"), Path("data/embeddings/v2a_gen"), Path("evaluation/results/v2a_gen")
CROSSFIT = ["v1_r5_fold0", "v1_r5_fold1", "v1_r5_fold2", "v1_r5_fold3"]
V3_RUNS = ["v3", "v3_s1"]
SECONDS = 8.0


def val_ids(cfg: dict) -> list[str]:
    from v2a_offscreen.eval.report import split_ids

    return split_ids(cfg, "val")  # never test: the test split is locked


def decode(data: bytes) -> tuple[np.ndarray, int]:
    """Any audio file's bytes -> float32 mono waveform at its own rate."""
    import io

    with av.open(io.BytesIO(data)) as c:
        sr = c.streams.audio[0].codec_context.sample_rate
        rs = av.AudioResampler(format="flt", layout="mono", rate=sr)
        x = [f.to_ndarray().reshape(-1) for fr in c.decode(audio=0) for f in rs.resample(fr)]
        x += [f.to_ndarray().reshape(-1) for f in rs.resample(None)]
    return np.concatenate(x).astype(np.float32), sr


def write_clip(cond: str, clip: str, wav: np.ndarray, sr: int, clips_dir: Path) -> float:
    d = RAW / cond / clip
    d.mkdir(parents=True, exist_ok=True)
    wavfile.write(d / "audio.wav", sr, wav)
    link = d / "video.mp4"
    if not link.exists():
        link.symlink_to((clips_dir / clip / "video.mp4").resolve())
    return len(wav) / sr


def fetch(cfg: dict, model: str, limit: int) -> None:
    clips_dir = Path(cfg["clips_dir"])
    want = set(val_ids(cfg))
    have = {p.parent.name for p in (RAW / model).glob("*/audio.wav")}
    todo = want - have
    print(f"{model}: {len(have)} val clips already here, {len(todo)} to find", flush=True)
    durations = {}
    if todo:
        t0, seen = time.time(), 0
        with urllib.request.urlopen(HF.format(model)) as resp, tarfile.open(fileobj=resp, mode="r|") as tf:
            for m in tf:
                seen += 1
                clip = Path(m.name).stem
                if m.isfile() and clip in todo:
                    wav, sr = decode(tf.extractfile(m).read())
                    durations[clip] = write_clip(model, clip, wav, sr, clips_dir)
                    todo.discard(clip)
                    if limit and len(durations) >= limit:
                        break
                if seen % 1000 == 0:
                    print(f"  {seen} archive members read, {len(durations)} val clips kept, "
                          f"{time.time() - t0:.0f}s", flush=True)
                if not todo:
                    break
        left = "stopped at --limit" if limit and len(durations) >= limit else "not in the archive"
        print(f"{model}: kept {len(durations)} val clips; {len(todo)} val clips left ({left})", flush=True)
    # the control: each kept clip's real audio, cut to its first SECONDS
    for clip in sorted(p.parent.name for p in (RAW / model).glob("*/audio.wav")):
        if (RAW / "real8s" / clip / "audio.wav").exists():
            continue
        sr, x = wavfile.read(clips_dir / clip / "audio.wav")
        x = x.astype(np.float32) / (32768.0 if x.dtype == np.int16 else 1.0)
        write_clip("real8s", clip, x[: int(SECONDS * sr)], sr, clips_dir)
    if durations:
        d = np.array(list(durations.values()))
        print(f"generated length: min {d.min():.2f}s, median {np.median(d):.2f}s, max {d.max():.2f}s", flush=True)


def extract(cond: str, pe_av: str, workers: int) -> None:
    clips = sorted(p.parent.name for p in (RAW / cond).glob("*/audio.wav"))
    if not clips:
        raise SystemExit(f"no clips under {RAW / cond}: run fetch first")
    EMB.mkdir(parents=True, exist_ok=True)
    ids = EMB / f"{cond}.ids.txt"
    ids.write_text("\n".join(clips) + "\n")
    subprocess.run([sys.executable, "method_b/scripts/features/extract_embeddings.py", "--model", pe_av,
                    "--clips_dir", str(RAW / cond), "--ids", str(ids), "--out", str(EMB / cond),
                    "--workers", str(workers)], check=True)


def score(cond: str, runs: list[str], v3_runs: list[str]) -> None:
    import torch

    from v2a_offscreen.data.embeddings import EmbeddingStore
    from v2a_offscreen.eval.report import load_logits
    from v2a_offscreen.models.v1 import load_stage1
    from v2a_offscreen.models.v3 import load_v3
    from v2a_offscreen.training.common import load_lengths, load_tokens, pick_device
    from v2a_offscreen.training.train_v1 import predict_logits
    from v2a_offscreen.training.train_v3 import predict_off

    device = pick_device()
    store = EmbeddingStore(EMB / cond)
    clips = store.ids
    za, zv = [], []
    for run in runs:
        model, ckpt = load_stage1(Path("outputs/stage1") / run / "best.pt", device)
        pool = ckpt["config"]["pool"]
        data = {"audio": load_tokens(store, clips, "audio_tokens", pool["audio"]),
                "video": load_tokens(store, clips, "video_tokens", pool["video"])}
        data["audio_len"], data["video_len"] = load_lengths(store, clips, pool, data["audio"].shape[1],
                                                            data["video"].shape[1])
        z = predict_logits(model, data, device, amp=device.type == "cuda")
        za.append(z["a"])
        zv.append(z["v"])
        print(f"{cond}: {run} answered {len(clips)} clips", flush=True)
    out = {"clips": np.array(clips), "z_a": np.mean(za, 0).astype(np.float32), "z_v": np.mean(zv, 0).astype(np.float32)}
    for r in v3_runs:
        path = Path("outputs/stage1") / r / "best.pt"
        if not path.exists():
            print(f"WARNING: {path} is missing; no z_off_{r}", flush=True)
            continue
        m, _ = load_v3(path, device)
        out[f"z_off_{r}"] = predict_off(m, torch.from_numpy(out["z_a"]), torch.from_numpy(out["z_v"]), device,
                                        amp=device.type == "cuda")
    # sanity: the video is the original, so V should match the saved val answers of the same runs
    check = {}
    saved = Path("evaluation/results") / runs[0] / "val_logits.npz"
    if all((Path("evaluation/results") / r / "val_logits.npz").exists() for r in runs):
        sv = [load_logits(Path("evaluation/results") / r / "val_logits.npz") for r in runs]
        idx = [sv[0][0].index(c) for c in clips]
        ref_v = np.mean([s[2] for s in sv], 0)[idx]
        check["V_max_abs_diff_vs_saved"] = float(np.abs(out["z_v"] - ref_v).max())
        check["V_median_abs_diff_vs_saved"] = float(np.median(np.abs(out["z_v"] - ref_v)))
    elif saved.exists():
        check["note"] = "saved val logits of some runs missing; no V check"
    RES.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(RES / f"{cond}.npz", **out)
    (RES / f"{cond}.json").write_text(json.dumps({"cond": cond, "clips": len(clips), "runs": runs,
                                                  "v3_runs": v3_runs, **check}, indent=1))
    print(f"wrote {RES / cond}.npz; {check}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["fetch", "extract", "score", "all"])
    p.add_argument("--model", default="mmaudio_large_44k", help="MMAudio variant (the tar's name prefix)")
    p.add_argument("--config", default="configs/data/vggsound.yaml")
    p.add_argument("--pe_av", default="data/models/pe-av-large")
    p.add_argument("--limit", type=int, default=0, help="fetch: stop after N val clips (a smoke test)")
    p.add_argument("--runs", nargs="+", default=CROSSFIT, help="v1 runs whose A / V answers are averaged")
    p.add_argument("--v3_runs", nargs="+", default=V3_RUNS)
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    if a.step in ("fetch", "all"):
        fetch(cfg, a.model, a.limit)
    if a.step in ("extract", "all"):
        for cond in ("real8s", a.model):
            extract(cond, a.pe_av, a.workers)
    if a.step in ("score", "all"):
        for cond in ("real8s", a.model):
            score(cond, a.runs, a.v3_runs)


if __name__ == "__main__":
    main()
