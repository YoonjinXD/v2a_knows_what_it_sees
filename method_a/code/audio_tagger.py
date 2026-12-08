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
    ensemble: str = "mean"    # mean | max | min ("min" = both models must agree) | or (see below)
    threshold: float = 0.3    # on the ensembled probability
    min_gap: float = 0.15     # merge same-class segments closer than this (s)
    min_dur: float = 0.20     # drop segments shorter than this (s)
    # ensemble="or": a class is active where PANNs >= panns_threshold OR BEATs >= beats_threshold
    # (each model judged on its own scale); None falls back to `threshold`.
    panns_threshold: float | None = None
    beats_threshold: float | None = None
    clip_score_floor: float = 0.01  # clip_scores keeps classes whose best score reaches this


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
    if mode in ("mean", "or"):  # "or" thresholds each model separately; its reported score is the mean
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


def active_mask(ens, panns, beats, cfg: TaggerConfig) -> np.ndarray:
    """(T, C) bool: where each class counts as present before smoothing."""
    if cfg.ensemble == "or":
        tp = cfg.threshold if cfg.panns_threshold is None else cfg.panns_threshold
        tb = cfg.threshold if cfg.beats_threshold is None else cfg.beats_threshold
        return (panns >= tp) | (beats >= tb)
    return ens >= cfg.threshold


def sustained_max(probs: np.ndarray, n: int) -> np.ndarray:
    """Per class, the highest level held for n consecutive grid steps (max over time of a sliding minimum).

    A class has an event of at least n steps above threshold t exactly when this value is >= t,
    so it lets clip-level detection be re-scored at any threshold without rerunning the models.
    """
    n = max(1, min(n, len(probs)))
    return np.lib.stride_tricks.sliding_window_view(probs, n, axis=0).min(axis=-1).max(axis=0)


def clip_scores(ens, panns, beats, labels, mids, cfg: TaggerConfig) -> list[dict]:
    n = int(round(cfg.min_dur / cfg.grid_step))
    s_p, s_b, s_e = (sustained_max(x, n) for x in (panns, beats, ens))
    keep = np.flatnonzero(np.maximum(s_p, s_b) >= cfg.clip_score_floor)
    keep = keep[np.argsort(-np.maximum(s_p, s_b)[keep])]
    return [{"label": labels[c], "mid": mids[c], "panns": round(float(s_p[c]), 4),
             "beats": round(float(s_b[c]), 4), "mean": round(float(s_e[c]), 4)} for c in keep]


def extract_events(ens, panns, beats, labels, mids, duration: float, cfg: TaggerConfig,
                   active: np.ndarray | None = None) -> list[dict]:
    """Threshold + smooth each class of the (T, C) ensemble into timestamped events."""
    events = []
    if active is None:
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

        cfg = self.cfg
        ens = ensemble_probs(panns, beats, cfg.ensemble)
        # Same smoothing for the ensemble and for each model on its own. Each model alone uses its
        # own threshold in "or" mode, the shared threshold otherwise.
        tp = cfg.panns_threshold if cfg.ensemble == "or" and cfg.panns_threshold is not None else cfg.threshold
        tb = cfg.beats_threshold if cfg.ensemble == "or" and cfg.beats_threshold is not None else cfg.threshold
        args = (panns, beats, self.labels, self.mids, duration, cfg)
        events = extract_events(ens, *args, active=active_mask(ens, panns, beats, cfg))
        panns_events = extract_events(panns, *args, active=panns >= tp)
        beats_events = extract_events(beats, *args, active=beats >= tb)
        return {
            "audio_path": audio_path,
            "duration": round(duration, 3),
            "config": asdict(cfg),
            "events": events,              # ensemble (input for the LLM judge)
            "panns_events": panns_events,  # PANNs alone
            "beats_events": beats_events,  # BEATs alone
            # Per class, the best score held for min_dur (classes >= clip_score_floor only): lets the
            # threshold be re-tuned offline (tune_threshold.py) without rerunning the models.
            "clip_scores": clip_scores(ens, panns, beats, self.labels, self.mids, cfg),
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
    p.add_argument("--ensemble", choices=["mean", "max", "min", "or"], default=TaggerConfig.ensemble)
    p.add_argument("--panns-threshold", type=float, default=None, help='ensemble "or" only')
    p.add_argument("--beats-threshold", type=float, default=None, help='ensemble "or" only')
    p.add_argument("--beats-win", type=float, default=TaggerConfig.beats_win)
    p.add_argument("--beats-hop", type=float, default=TaggerConfig.beats_hop)
    args = p.parse_args()

    cfg = TaggerConfig(threshold=args.threshold, ensemble=args.ensemble,
                       panns_threshold=args.panns_threshold, beats_threshold=args.beats_threshold,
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
