"""Module 1 — Audio tagger.

PANNs (Cnn14_DecisionLevelMax, frame-wise SED @ 32 kHz) + BEATs (iter3+ AS2M,
sliding-window clip classification @ 16 kHz) -> ensemble on a shared time grid
-> thresholding + temporal smoothing -> timestamped AudioSet events (JSON).

Usage (on Colab, after running setup_colab.ipynb):
    python audio_tagger.py clip.wav \
        --beats-ckpt /content/models/BEATs_iter3_plus_AS2M_finetuned_on_AS2M_cpt2.pt \
        --beats-code /content/beats \
        --out clip.events.json
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from dataclasses import asdict, dataclass

import numpy as np

PANNS_SR = 32000
PANNS_FPS = 100  # Cnn14_DecisionLevelMax: hop 320 samples @ 32 kHz
BEATS_SR = 16000
EPS = 1e-9


@dataclass
class TaggerConfig:
    grid_step: float = 0.05   # shared time grid (s)
    beats_win: float = 1.0    # BEATs sliding-window length (s)
    beats_hop: float = 0.25   # BEATs sliding-window hop (s)
    beats_batch: int = 32
    ensemble: str = "mean"    # mean | max | min ("min" = both models must agree)
    threshold: float = 0.3    # on the ensembled probability
    min_gap: float = 0.15     # merge same-class segments closer than this (s)
    min_dur: float = 0.20     # drop segments shorter than this (s)


# --------------------------------------------------------------------------
# Pure-numpy post-processing (no model dependencies; unit-testable locally)
# --------------------------------------------------------------------------

def grid_times(duration: float, step: float) -> np.ndarray:
    """Centers of the shared time-grid bins covering [0, duration]."""
    n = max(1, int(np.ceil(duration / step - EPS)))
    return (np.arange(n) + 0.5) * step


def interp_to_grid(probs: np.ndarray, src_times: np.ndarray, dst_times: np.ndarray) -> np.ndarray:
    """Linearly interpolate (T_src, C) probabilities onto dst_times (clamped at the ends)."""
    if len(src_times) == 1:
        return np.repeat(probs, len(dst_times), axis=0)
    pos = np.interp(dst_times, src_times, np.arange(len(src_times)))
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, len(src_times) - 1)
    w = (pos - lo)[:, None]
    return probs[lo] * (1.0 - w) + probs[hi] * w


def ensemble_probs(panns: np.ndarray, beats: np.ndarray, mode: str) -> np.ndarray:
    if mode == "mean":
        return 0.5 * (panns + beats)
    if mode == "max":
        return np.maximum(panns, beats)
    if mode == "min":
        return np.minimum(panns, beats)
    raise ValueError(f"unknown ensemble mode: {mode!r}")


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """[start, end) index pairs of consecutive True runs in a 1-D bool array."""
    d = np.diff(np.concatenate(([0], mask.astype(np.int8), [0])))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def smooth_segments(segs, step: float, min_gap: float, min_dur: float):
    """Merge segments separated by < min_gap, then drop those shorter than min_dur."""
    merged: list[list[int]] = []
    for s, e in segs:
        if merged and (s - merged[-1][1]) * step < min_gap - EPS:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    return [(s, e) for s, e in merged if (e - s) * step >= min_dur - EPS]


def extract_events(ens, panns, beats, labels, mids, duration: float, cfg: TaggerConfig) -> list[dict]:
    """Threshold + smooth each class of the (T, C) ensemble into timestamped events."""
    events = []
    active = ens >= cfg.threshold
    for c in np.flatnonzero(active.any(axis=0)):
        segs = smooth_segments(_runs(active[:, c]), cfg.grid_step, cfg.min_gap, cfg.min_dur)
        for s, e in segs:
            events.append({
                "label": labels[c],
                "mid": mids[c],
                "start": round(float(s * cfg.grid_step), 3),
                "end": round(float(min(e * cfg.grid_step, duration)), 3),
                "confidence": round(float(ens[s:e, c].mean()), 4),
                "peak": round(float(ens[s:e, c].max()), 4),
                "panns_conf": round(float(panns[s:e, c].mean()), 4),
                "beats_conf": round(float(beats[s:e, c].mean()), 4),
            })
    events.sort(key=lambda ev: (ev["start"], -ev["confidence"]))
    return events


def sliding_windows(wav: np.ndarray, sr: int, win: float, hop: float):
    """Zero-pad by win/2 on both sides and cut windows centred at 0, hop, 2*hop, ...

    Returns (windows (N, win_samples) float32, centre times (N,) in seconds).
    """
    win_n, hop_n = int(round(win * sr)), int(round(hop * sr))
    padded = np.pad(wav, (win_n // 2, win_n - win_n // 2))
    n = len(wav) // hop_n + 1
    windows = np.stack([padded[i * hop_n: i * hop_n + win_n] for i in range(n)])
    return windows.astype(np.float32), np.arange(n) * hop_n / sr


def load_audioset_labels(csv_path: str):
    """Read AudioSet class_labels_indices.csv -> (display_names, mids), in PANNs index order."""
    with open(csv_path, newline="") as f:
        rows = list(csv.DictReader(f))
    return [r["display_name"] for r in rows], [r["mid"] for r in rows]


# --------------------------------------------------------------------------
# Model wrappers
# --------------------------------------------------------------------------

class AudioTagger:
    def __init__(self, beats_ckpt: str, beats_code_dir: str, panns_ckpt: str | None = None,
                 device: str | None = None, config: TaggerConfig | None = None):
        import torch

        self.cfg = config or TaggerConfig()
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        # --- PANNs SED (downloads the checkpoint to panns_ckpt if it is missing) ---
        from panns_inference import SoundEventDetection  # also fetches the labels csv
        self.sed = SoundEventDetection(checkpoint_path=panns_ckpt, device=self.device)
        labels_csv = os.path.join(os.path.expanduser("~"), "panns_data", "class_labels_indices.csv")
        self.labels, self.mids = load_audioset_labels(labels_csv)

        # --- BEATs (official code uses flat imports, so its folder goes on sys.path) ---
        if beats_code_dir not in sys.path:
            sys.path.insert(0, beats_code_dir)
        from BEATs import BEATs, BEATsConfig

        ckpt = torch.load(beats_ckpt, map_location="cpu", weights_only=False)
        self.beats = BEATs(BEATsConfig(ckpt["cfg"]))
        self.beats.load_state_dict(ckpt["model"])
        self.beats.eval().to(self.device)

        # BEATs has its own class order (index -> AudioSet MID); map it onto PANNs order.
        mid_to_beats = {mid: idx for idx, mid in ckpt["label_dict"].items()}
        missing = [m for m in self.mids if m not in mid_to_beats]
        if missing:
            raise RuntimeError(
                f"{len(missing)} AudioSet MIDs not found in the BEATs label_dict "
                f"(e.g. {missing[:3]}); is this an AS2M fine-tuned checkpoint?")
        self.beats_perm = np.array([mid_to_beats[m] for m in self.mids])

    def _panns_framewise(self, wav32k: np.ndarray) -> np.ndarray:
        return self.sed.inference(wav32k[None, :])[0]  # (T, 527) @ 100 fps

    def _beats_windowed(self, wav16k: np.ndarray):
        import torch

        windows, centres = sliding_windows(wav16k, BEATS_SR, self.cfg.beats_win, self.cfg.beats_hop)
        out = []
        with torch.no_grad():
            for b in range(0, len(windows), self.cfg.beats_batch):
                batch = torch.from_numpy(windows[b: b + self.cfg.beats_batch]).to(self.device)
                out.append(self.beats.extract_features(batch, padding_mask=None)[0].cpu().numpy())
        return np.concatenate(out)[:, self.beats_perm], centres

    def tag(self, audio_path: str) -> dict:
        import librosa

        wav, sr = librosa.load(audio_path, sr=None, mono=True)
        duration = len(wav) / sr
        wav32k = librosa.resample(wav, orig_sr=sr, target_sr=PANNS_SR)
        wav16k = librosa.resample(wav, orig_sr=sr, target_sr=BEATS_SR)

        t = grid_times(duration, self.cfg.grid_step)

        panns_raw = self._panns_framewise(wav32k)
        panns_t = (np.arange(len(panns_raw)) + 0.5) / PANNS_FPS
        panns = interp_to_grid(panns_raw, panns_t, t)

        beats_raw, beats_t = self._beats_windowed(wav16k)
        beats = interp_to_grid(beats_raw, beats_t, t)

        ens = ensemble_probs(panns, beats, self.cfg.ensemble)
        # Same threshold + smoothing applied to the ensemble and to each model on its own.
        events, panns_events, beats_events = (
            extract_events(x, panns, beats, self.labels, self.mids, duration, self.cfg)
            for x in (ens, panns, beats))
        return {
            "audio_path": audio_path,
            "duration": round(duration, 3),
            "config": asdict(self.cfg),
            "events": events,              # ensemble (input for the LLM judge)
            "panns_events": panns_events,  # PANNs alone
            "beats_events": beats_events,  # BEATs alone
        }


def main():
    p = argparse.ArgumentParser(description="PANNs + BEATs audio event tagger")
    p.add_argument("audio")
    p.add_argument("--beats-ckpt", required=True)
    p.add_argument("--beats-code", required=True, help="folder containing the official BEATs.py")
    p.add_argument("--panns-ckpt", default=None, help="Cnn14_DecisionLevelMax checkpoint (auto-downloaded if missing)")
    p.add_argument("--out", default=None,
                   help="output JSON path (default: outputs/<audio name>.events.json next to this script)")
    p.add_argument("--threshold", type=float, default=TaggerConfig.threshold)
    p.add_argument("--ensemble", choices=["mean", "max", "min"], default=TaggerConfig.ensemble)
    p.add_argument("--beats-win", type=float, default=TaggerConfig.beats_win)
    p.add_argument("--beats-hop", type=float, default=TaggerConfig.beats_hop)
    args = p.parse_args()

    cfg = TaggerConfig(threshold=args.threshold, ensemble=args.ensemble,
                       beats_win=args.beats_win, beats_hop=args.beats_hop)
    tagger = AudioTagger(args.beats_ckpt, args.beats_code, panns_ckpt=args.panns_ckpt, config=cfg)
    result = tagger.tag(args.audio)

    out = args.out
    if out is None:
        stem = os.path.splitext(os.path.basename(args.audio))[0]
        if stem.lower() in {"video", "audio", "clip"}:  # e.g. data/vggsounder/<id>/audio.wav
            stem = os.path.basename(os.path.dirname(os.path.abspath(args.audio))) or stem
        out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs", f"{stem}.events.json")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"{len(result['events'])} ensemble / {len(result['panns_events'])} PANNs / "
          f"{len(result['beats_events'])} BEATs events -> {out}")


if __name__ == "__main__":
    main()
