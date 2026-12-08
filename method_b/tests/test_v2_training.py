"""Train v2's Sync decoder on a synthetic store with a planted sync signal.

Every clip has one AV class whose prototype appears in its audio AND its video following the same random burst
pattern in time, plus an A-only class with its own pattern in the audio. Matching windows line the two patterns
up; shifted windows do not; swapped audio (another clip with the same class) has another pattern. Only a model that
compares the two streams time step by time step can tell them apart, so the shifted AUC tests the whole pipeline.
"""
import json

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from v2a_offscreen.data.embeddings import POOLED
from v2a_offscreen.encoders.pe_av import align_video_to_audio
from v2a_offscreen.models.v2 import load_sync
from v2a_offscreen.training.train_v2 import train_sync

C, TA, TV, USED = 309, 250, 300, 6


def _bursts(rng, n=4):
    e = np.zeros(TA, np.float32)
    for s in rng.integers(0, TA - 15, n):
        e[s : s + rng.integers(5, 15)] = 1.0
    return e


def _write_fixture(root, d=16, n_train=200, n_val=60, seed=0):
    rng = np.random.default_rng(seed)
    classes = [f"class {i}" for i in range(C)]
    labels_dir = root / "labels"
    labels_dir.mkdir()
    pd.DataFrame({"index": range(C), "mid": [f"m{i}" for i in range(C)], "display_name": classes}).to_csv(
        labels_dir / "classes.csv", index=False)
    n = n_train + n_val
    # the first 40 train clips and the first 10 val clips come in pairs from one YouTube video, 30 s apart
    clips = []
    for i in range(n):
        j = i if i < n_train else i - n_train
        pair = j < (40 if i < n_train else 10)
        clips.append(f"{'v' if pair else 's'}{(i // 2 if pair else i):010d}_{(j % 2) * 30 if pair else 0:06d}")
    proto = rng.standard_normal((C, d)).astype(np.float32)
    audio = rng.standard_normal((n, TA, d)).astype(np.float32) * 0.5
    video = rng.standard_normal((n, TV, d)).astype(np.float32) * 0.5
    frame_to_token = np.arange(TV) * TA // TV
    rows = []
    for i, clip in enumerate(clips):
        pair_mate = clips[i - 1] if clip[0] == "v" and i % 2 else None
        k_av = rows[-2][1] if pair_mate else classes[rng.integers(USED)]   # pairs share their AV class
        k_a = classes[(classes.index(k_av) + 1 + rng.integers(USED - 1)) % USED]
        static = bool(rng.random() < 0.1)
        rows += [[clip, k_av, "AV", False, static, False], [clip, k_a, "A", False, static, False]]
        e, e2 = _bursts(rng), _bursts(rng)
        audio[i] += 2.0 * e[:, None] * proto[classes.index(k_av)] + 2.0 * e2[:, None] * proto[classes.index(k_a)]
        video[i] += 2.0 * e[frame_to_token][:, None] * proto[classes.index(k_av)]
    pd.DataFrame(rows, columns=["video_id", "label", "modality", "background_music", "static_image",
                                "voice_over"]).to_csv(labels_dir / "labels.csv", index=False)
    pd.DataFrame({"file_name": [f"video/{c}/video.mp4" for c in clips], "text": classes[0]}).to_csv(
        labels_dir / "hf_metadata.csv", index=False)
    split_dir = root / "splits"
    split_dir.mkdir()
    (split_dir / "train.txt").write_text("\n".join(clips[:n_train]) + "\n")
    (split_dir / "val.txt").write_text("\n".join(clips[n_train:]) + "\n")

    emb = root / "emb"
    shard = emb / "shard_000_of_001"
    shard.mkdir(parents=True)
    (shard / "ids.txt").write_text("\n".join(clips) + "\n")
    np.save(shard / "audio_tokens.npy", audio.astype(np.float16))
    np.save(shard / "video_tokens.npy", video.astype(np.float16))
    for k in POOLED:
        np.save(shard / f"{k}.npy", np.zeros((n, 8), np.float32))
    np.save(shard / "lengths.npy", np.tile([TA, TV], (n, 1)).astype(np.int32))
    np.save(shard / "done.npy", np.ones(n, bool))
    t = proto[None]
    np.savez(emb / "text.npz", classes=np.array(classes), templates=np.array(["{}"]), text_cls=t, text_audio=t,
             text_video=t, text_av=t)
    (emb / "meta.yaml").write_text(yaml.safe_dump({"logit_params": {}, "dims": {}}))
    data_cfg = {"labels_dir": str(labels_dir), "labels_csv": "labels.csv", "classes_csv": "classes.csv",
                "split_dir": str(split_dir)}

    # the base v1 run: noisy but informative A and V logits for the val clips
    df = pd.DataFrame(rows, columns=["video_id", "label", "modality", "a", "s", "b"])
    val = clips[n_train:]
    z_a, z_v = np.full((n_val, C), -6.0), np.full((n_val, C), -6.0)
    for r, clip in enumerate(val):
        for label, mod in df[df.video_id == clip][["label", "modality"]].values:
            z_a[r, classes.index(label)] = 2.0
            z_v[r, classes.index(label)] = 2.0 if "V" in mod else -6.0
    z_a += rng.normal(0, 1, z_a.shape)
    z_v += rng.normal(0, 1, z_v.shape)
    base = root / "evaluation/results/base"
    base.mkdir(parents=True)
    np.savez(base / "val_logits.npz", clips=np.array(val), z_a=z_a.astype(np.float32), z_v=z_v.astype(np.float32))
    return emb, data_cfg


def _cfg(emb, **kw):
    cfg = {
        "version": "v2", "embeddings": str(emb), "model_dir": "unused", "base_run": "base", "input": "learned",
        "template": "mean",
        "model": {"d_model": 32, "layers": 1, "heads": 2, "dropout": 0.0, "fusion_layers": 1},
        "sync": {"window_seconds": 6.0, "shift_seconds": [1.0, 2.0],
                 "mix": {"matching": 0.5, "shifted": 0.25, "swapped": 0.25}, "same_video_swap": 0.5,
                 "stationary_quantile": 0.95, "val_seed": 0},
        "train": {"epochs": 12, "batch_size": 32, "lr": 2e-3, "weight_decay": 0.0, "warmup_epochs": 1,
                  "grad_clip": 1.0, "seed": 0},
        "select_metric": "sync_auc",
    }
    cfg.update(kw)
    return cfg


def test_sync_decoder_learns_planted_timing(tmp_path, monkeypatch):
    emb, data_cfg = _write_fixture(tmp_path)
    monkeypatch.chdir(tmp_path)
    cfg = _cfg(emb)
    cfg["train"].update(epochs=16, lr=3e-3)
    best = train_sync(cfg, data_cfg, "sync_run", log=lambda s: None)
    # chance is 0.5; this small model reaches 0.82-0.91 here depending on the seed (a misaligned window or a wrong
    # label would keep it at chance)
    assert best["sync_auc[shifted]"] > 0.72 and best["sync_auc[swapped]"] > 0.72, best

    res = tmp_path / "evaluation/results/sync_run"
    lines = [json.loads(x) for x in (res / "metrics.jsonl").read_text().splitlines()]
    assert [m["epoch"] for m in lines] == list(range(17))
    assert abs(lines[0]["sync_auc[shifted]"] - 0.5) < 0.2  # untrained: about chance
    ev = json.loads((res / "eval.json").read_text())
    assert ev["epoch"] == best["epoch"] and ev["base_run"] == "base"
    assert {"sync_auc", "sync_auc[shifted]", "t_o", "f1_off", "hiV_off_pairs", "on_called_v2"} <= set(ev)
    val = np.load(res / "val_logits.npz")
    assert val["z_s"].shape == val["z_a"].shape == (60, C)
    sv = np.load(res / "sync_val.npz")
    assert set(sv["kinds"]) == {"matching", "shifted", "swapped", "swapped_same_video"}
    run = json.loads((res / "run.json").read_text())
    assert run["shift_rule"]["train"]["can_shift"] < run["shift_rule"]["train"]["clips_with_av"]  # static clips
    assert "Did S learn sync?" in (res / "summary.md").read_text()

    # the checkpoint rebuilds the model: the same z_s for a whole val clip
    model, ckpt = load_sync(tmp_path / "outputs/stage1/sync_run/best.pt")
    assert ckpt["epoch"] == best["epoch"]
    store = tmp_path / "emb/shard_000_of_001"
    a = torch.from_numpy(np.load(store / "audio_tokens.npy")[200 + 3].astype(np.float32))[None]
    v = torch.from_numpy(np.load(store / "video_tokens.npy")[200 + 3].astype(np.float32))[None]
    with torch.no_grad():
        z = model(audio=a, video=align_video_to_audio(v, TA))
    np.testing.assert_allclose(z[0].numpy(), val["z_s"][3], atol=2e-3)


def test_pe_fusion_input_runs(tmp_path, monkeypatch):
    """The default input: PE-AV's frozen fusion (here a tiny random PE-AV saved to disk) on the cached tokens."""
    pytest.importorskip("timm")
    from test_pe_av import _tiny_model

    emb, data_cfg = _write_fixture(tmp_path, d=48, n_train=60, n_val=20)
    _tiny_model().save_pretrained(tmp_path / "pe")
    monkeypatch.chdir(tmp_path)
    cfg = _cfg(emb, input="pe_fusion", model_dir=str(tmp_path / "pe"))
    cfg["train"]["epochs"] = 1
    best = train_sync(cfg, data_cfg, "fusion_run", log=lambda s: None)
    assert best["epoch"] == 1 and 0.0 <= best["sync_auc"] <= 1.0
    val = np.load(tmp_path / "evaluation/results/fusion_run/val_logits.npz")
    assert val["z_s"].shape == (20, C) and np.isfinite(val["z_s"]).all()
    model, _ = load_sync(tmp_path / "outputs/stage1/fusion_run/best.pt")
    assert model.input == "pe_fusion" and model.fusion is None
