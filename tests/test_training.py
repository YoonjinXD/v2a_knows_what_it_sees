"""Train v1 for a few epochs on a synthetic embedding store with a planted signal.

Audio tokens carry the prototypes of the audible classes, video tokens those of the visible classes, and the
class queries are the same prototypes, so a working pipeline must beat chance clearly.
"""
import numpy as np
import pandas as pd
import yaml

from v2a_offscreen.data.embeddings import POOLED
from v2a_offscreen.training.train import train

C, D, TA, TV = 309, 32, 10, 12


def _write_fixture(root, n_train=160, n_val=60, used_classes=12, seed=0):
    rng = np.random.default_rng(seed)
    classes = [f"class {i}" for i in range(C)]
    labels_dir = root / "labels"
    labels_dir.mkdir()
    pd.DataFrame({"index": range(C), "mid": [f"m{i}" for i in range(C)], "display_name": classes}).to_csv(
        labels_dir / "classes.csv", index=False)
    clips = [f"{i:011d}_000000" for i in range(n_train + n_val)]
    rows = []
    for clip in clips:
        flags = rng.random(3) < 0.2
        for k in rng.choice(used_classes, size=2, replace=False):
            rows.append([clip, classes[k], rng.choice(["A", "V", "AV"], p=[0.4, 0.1, 0.5]), *flags])
    pd.DataFrame(rows, columns=["video_id", "label", "modality", "background_music", "static_image",
                                "voice_over"]).to_csv(labels_dir / "labels.csv", index=False)
    pd.DataFrame({"file_name": [f"video/{c}/video.mp4" for c in clips], "text": classes[0]}).to_csv(
        labels_dir / "hf_metadata.csv", index=False)
    split_dir = root / "splits"
    split_dir.mkdir()
    (split_dir / "train.txt").write_text("\n".join(clips[:n_train]) + "\n")
    (split_dir / "val.txt").write_text("\n".join(clips[n_train:]) + "\n")

    proto = rng.standard_normal((C, D)).astype(np.float32)
    df = pd.DataFrame(rows, columns=["video_id", "label", "modality", "a", "b", "c"])
    emb = root / "emb"
    shard = emb / "shard_000_of_001"
    shard.mkdir(parents=True)
    audio = rng.standard_normal((len(clips), TA, D)).astype(np.float32) * 0.5
    video = rng.standard_normal((len(clips), TV, D)).astype(np.float32) * 0.5
    for i, clip in enumerate(clips):
        for label, mod in df[df.video_id == clip][["label", "modality"]].values:
            k = classes.index(label)
            if "A" in mod:
                audio[i] += proto[k]
            if "V" in mod:
                video[i] += proto[k]
    (shard / "ids.txt").write_text("\n".join(clips) + "\n")
    np.save(shard / "audio_tokens.npy", audio.astype(np.float16))
    np.save(shard / "video_tokens.npy", video.astype(np.float16))
    for k in POOLED:
        np.save(shard / f"{k}.npy", np.zeros((len(clips), D), np.float32))
    np.save(shard / "lengths.npy", np.tile([TA, TV], (len(clips), 1)).astype(np.int32))
    np.save(shard / "done.npy", np.ones(len(clips), bool))
    t = np.stack([proto])
    np.savez(emb / "text.npz", classes=np.array(classes), templates=np.array(["{}"]), text_cls=t, text_audio=t,
             text_video=t, text_av=t)
    (emb / "meta.yaml").write_text(yaml.safe_dump({"logit_params": {}, "dims": {}}))
    data_cfg = {"labels_dir": str(labels_dir), "labels_csv": "labels.csv", "classes_csv": "classes.csv",
                "split_dir": str(split_dir)}
    return emb, data_cfg


def test_v1_learns_planted_signal(tmp_path, monkeypatch):
    emb, data_cfg = _write_fixture(tmp_path)
    monkeypatch.chdir(tmp_path)
    cfg = {
        "version": "v1", "embeddings": str(emb), "queries": "head", "template": "mean",
        "pool": {"audio": 1, "video": 2},
        "model": {"kind": "decoder", "d_model": 32, "layers": 1, "heads": 2, "dropout": 0.0},
        "train": {"epochs": 12, "batch_size": 32, "lr": 3e-3, "weight_decay": 0.0, "warmup_epochs": 1,
                  "grad_clip": 1.0, "seed": 0},
        "select_metric": "map_a",
    }
    best = train(cfg, data_cfg, "test_run", log=lambda s: None)
    # predicting class priors only gives mAP ~0.2 here; with ~2,000 clips the decoder reaches 1.0 (slow for a test)
    assert best["map_a"] > 0.5 and best["map_v"] > 0.35, best
    assert (tmp_path / "results/stage1/test_run/summary.md").exists()
    assert (tmp_path / "outputs/stage1/test_run/best.pt").exists()
    assert len((tmp_path / "results/stage1/test_run/metrics.jsonl").read_text().splitlines()) == 12


def test_linear_baseline_runs(tmp_path, monkeypatch):
    emb, data_cfg = _write_fixture(tmp_path)
    monkeypatch.chdir(tmp_path)
    cfg = {
        "version": "v1", "embeddings": str(emb), "queries": "cls", "template": 0, "pool": {"audio": 1, "video": 1},
        "model": {"kind": "linear", "d_model": 32, "layers": 1, "heads": 2, "dropout": 0.0},
        "train": {"epochs": 3, "batch_size": 32, "lr": 1e-2, "weight_decay": 0.0, "warmup_epochs": 0,
                  "grad_clip": 1.0, "seed": 0},
        "select_metric": "map_a",
    }
    best = train(cfg, data_cfg, "linear", log=lambda s: None)
    assert best["map_a"] > 0.3
