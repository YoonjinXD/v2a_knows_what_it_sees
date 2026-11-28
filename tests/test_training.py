"""Train v1 for a few epochs on a synthetic embedding store with a planted signal.

Audio tokens carry the prototypes of the audible classes, video tokens those of the visible classes, and the
class queries are the same prototypes, so a working pipeline must beat chance clearly.
"""
import json

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from v2a_offscreen import calibration as cb
from v2a_offscreen.data.embeddings import POOLED
from v2a_offscreen.data.splits import holdout_split
from v2a_offscreen.data.vggsounder import youtube_id
from v2a_offscreen.models.query_decoder import QueryDecoder
from v2a_offscreen.models.stage1 import load_stage1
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
        "track": {"clips": [], "extra": 4},
    }
    best = train(cfg, data_cfg, "test_run", log=lambda s: None)
    # predicting class priors only gives mAP ~0.2 here; with ~2,000 clips the decoder reaches 1.0 (slow for a test)
    assert best["map_a"] > 0.5 and best["map_v"] > 0.35, best
    res = tmp_path / "results/stage1/test_run"
    assert (res / "summary.md").exists()
    assert (tmp_path / "outputs/stage1/test_run/best.pt").exists()
    lines = [json.loads(x) for x in (res / "metrics.jsonl").read_text().splitlines()]
    assert [m["epoch"] for m in lines] == list(range(13))         # epoch 0 = the untrained decoders
    assert lines[0]["train_loss"] is None and lines[-1]["val_loss"] < lines[0]["val_loss"]
    assert all(len(m["losses"]) == len(m["steps"]) > 0 for m in lines[1:])

    run = json.loads((res / "run.json").read_text())
    assert run["best_epoch"] == best["epoch"] and run["calibration_fit_on"] == "train"
    t = np.load(res / "tracked.npz")
    assert t["z_a"].shape == (13, 4, C) and int(t["best_epoch"]) == best["epoch"]

    # calibrations of the best epoch's logits, fit on the training clips here (no hold-out in this config)
    R = cb.load_results(res / "calib")
    assert set(cb.METHODS) <= set(R) and R["raw"]["title"] == "v1 σ(z)"
    assert R["meta"]["train_clips"] == run["clips"]["train"] == 160
    # the checkpoint rebuilds the model: same val logits as the run itself
    model, ckpt = load_stage1(tmp_path / "outputs/stage1/test_run/best.pt")
    assert ckpt["epoch"] == best["epoch"]
    i = R["val"]["clips"].index(str(t["clips"][0]))
    store_audio = np.load(emb / "shard_000_of_001/audio_tokens.npy")[160 + i]
    store_video = np.load(emb / "shard_000_of_001/video_tokens.npy")[160 + i]
    v = torch.from_numpy(store_video.astype(np.float32))
    v = v[: v.shape[0] // 2 * 2].reshape(-1, 2, v.shape[1]).mean(1)  # pool video by 2, as in this config
    out = model(torch.from_numpy(store_audio.astype(np.float32))[None], v[None])
    np.testing.assert_allclose(out["audible"][0].detach().numpy(), R["val"]["z_a"][i], atol=2e-3)
    np.testing.assert_allclose(out["visible"][0].detach().numpy(), R["val"]["z_v"][i], atol=2e-3)


def test_linear_baseline_runs(tmp_path, monkeypatch):
    emb, data_cfg = _write_fixture(tmp_path)
    monkeypatch.chdir(tmp_path)
    cfg = {
        "version": "v1", "embeddings": str(emb), "queries": "cls", "template": 0, "pool": {"audio": 1, "video": 1},
        "model": {"kind": "linear", "d_model": 32, "layers": 1, "heads": 2, "dropout": 0.0},
        "train": {"epochs": 3, "batch_size": 32, "lr": 1e-2, "weight_decay": 0.0, "warmup_epochs": 0,
                  "grad_clip": 1.0, "seed": 0},
        "select_metric": "map_a",
        "calibration": {"holdout": 0.25},
    }
    best = train(cfg, data_cfg, "linear", log=lambda s: None)
    assert best["map_a"] > 0.3
    run = json.loads((tmp_path / "results/stage1/linear/run.json").read_text())
    assert run["calibration_fit_on"] == "calib" and run["clips"]["train"] + run["clips"]["calib"] == 160
    R = cb.load_results(tmp_path / "results/stage1/linear/calib")
    assert R["meta"]["train_clips"] == run["clips"]["calib"] and "held-out" in R["meta"]["fit_on"]


def test_holdout_keeps_videos_whole():
    rng = np.random.default_rng(0)
    clips = {f"{v:011d}_{k:06d}": {f"class {c}" for c in rng.choice(20, 2, replace=False)}
             for v in range(300) for k in range(int(rng.integers(1, 4)))}
    kept, held = holdout_split(clips, 0.1, seed=0)
    assert sorted(kept + held) == sorted(clips)
    assert not {youtube_id(c) for c in kept} & {youtube_id(c) for c in held}
    assert 0.07 < len(held) / len(clips) < 0.13
    assert holdout_split(clips, 0.0) == (sorted(clips), [])


@pytest.mark.parametrize("padded", [False, True])
def test_attention_forward_matches_forward(padded):
    torch.manual_seed(0)
    dec = QueryDecoder(d_query=16, d_memory=24, num_classes=7, d_model=32, layers=2, heads=4, dropout=0.1).eval()
    with torch.no_grad():
        dec.class_offset.normal_()
    q, mem = torch.randn(7, 16), torch.randn(3, 11, 24)
    pad = torch.arange(11)[None] >= torch.tensor([11, 6, 9])[:, None] if padded else None
    logits, maps = dec.forward_with_attention(q, mem, pad)
    np.testing.assert_allclose(logits.numpy(), dec(q, mem, pad).detach().numpy(), atol=1e-5)
    assert len(maps) == 2 and maps[-1].shape == (3, 7, 11)
    np.testing.assert_allclose(maps[-1].sum(-1).numpy(), 1.0, atol=1e-5)  # a distribution over time
    if padded:
        assert float(maps[-1][1, :, 6:].abs().max()) == 0.0  # padding gets no attention
