"""v1 round 4: asymmetric loss, token augmentation, multi-stream decoder, learned off-screen head, AST features."""
import json
import struct
import sys
import wave
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
import yaml
from test_v1_training import C, D, _write_fixture

from v2a_offscreen.data.embeddings import EmbeddingStore
from v2a_offscreen.eval.metrics import evaluate, offscreen_score, sigmoid
from v2a_offscreen.models.query_decoder import QueryDecoder
from v2a_offscreen.models.v1 import load_stage1
from v2a_offscreen.training.augment import augment_batch, hide_tokens, mixup
from v2a_offscreen.training.losses import binary_loss
from v2a_offscreen.training.train_v1 import check_config, load_extra, train

ROOT = Path(__file__).resolve().parents[2]


# ----------------------------------------------------------------------------------------------------- loss

def test_asl_reduces_to_bce_and_fades_easy_negatives():
    z = torch.linspace(-8, 8, 41)
    for y in (torch.zeros_like(z), torch.ones_like(z), torch.full_like(z, 0.3)):
        bce = F.binary_cross_entropy_with_logits(z, y, reduction="none")
        torch.testing.assert_close(binary_loss(z, y), bce)
        torch.testing.assert_close(binary_loss(z, y, {"kind": "asl", "gamma_pos": 0, "gamma_neg": 0, "clip": 0}), bce)
    asl = {"kind": "asl", "gamma_pos": 0, "gamma_neg": 4, "clip": 0.05}
    neg = torch.zeros(3)
    easy, hard = binary_loss(torch.tensor([-6.0, -3.0, 4.0]), neg, asl), F.binary_cross_entropy_with_logits(
        torch.tensor([-6.0, -3.0, 4.0]), neg, reduction="none")
    assert easy[0] == 0 and easy[1] == 0          # p < clip: dropped
    assert 0 < easy[2] < hard[2]                  # a confident false positive still costs, less than with BCE
    pos = torch.ones(1)
    torch.testing.assert_close(binary_loss(torch.tensor([-2.0]), pos, asl),
                               F.binary_cross_entropy_with_logits(torch.tensor([-2.0]), pos, reduction="none"))
    z = torch.tensor([-40.0, 0.0, 40.0], requires_grad=True)
    binary_loss(z, torch.tensor([1.0, 0.0, 0.0]), asl).sum().backward()
    assert torch.isfinite(z.grad).all()
    with pytest.raises(ValueError):
        binary_loss(z, neg, {"kind": "focal"})


# ----------------------------------------------------------------------------------------------- augmentation

def test_hide_tokens_masks_spans_but_never_a_whole_clip():
    torch.manual_seed(0)
    pad = torch.arange(50)[None] >= torch.tensor([50, 30, 1, 50])[:, None]
    out = hide_tokens(pad, 4, 50, "cpu", time_mask=2, max_frac=0.2, token_drop=0.3)
    assert (out[pad]).all()                       # real padding stays padding
    assert not out.all(1).any()                   # every clip keeps a token
    assert not out[2, 0]                          # the one-token clip keeps its only real token
    hidden = (out & ~pad).float().sum() / (~pad).float().sum()
    assert 0.2 < float(hidden) < 0.7
    assert hide_tokens(pad, 4, 50, "cpu") is pad  # nothing asked: unchanged


def test_mixup_mixes_tokens_and_targets_alike():
    torch.manual_seed(0)
    b = 64
    inputs = {"audio_tokens": torch.randn(b, 5, 3), "video_tokens": torch.randn(b, 7, 3), "audio_pad": None,
              "video_pad": torch.zeros(b, 7, dtype=torch.bool)}
    targets = {"audible": (torch.rand(b, 4) < 0.5).float()}
    out, t = mixup(inputs, targets, alpha=0.4)
    kept = (out["audio_tokens"] == inputs["audio_tokens"]).all(-1).all(-1)
    assert 10 < int(kept.sum()) < 54               # about half the batch is mixed
    assert (t["audible"][kept] == targets["audible"][kept]).all()
    assert ((t["audible"] >= 0) & (t["audible"] <= 1)).all() and out["audio_pad"] is None
    same, _ = augment_batch(inputs, targets, {})
    assert same is inputs
    with pytest.raises(ValueError):
        augment_batch(inputs, targets, {"timemask": 2})


# ------------------------------------------------------------------------------------- multi-stream decoder

def test_one_stream_decoder_is_unchanged_and_streams_join():
    single = QueryDecoder(16, 24, 7, d_model=32, layers=1, heads=4)
    assert not any(k.startswith(("extra_proj", "source_emb")) for k in single.state_dict())  # old checkpoints load
    torch.manual_seed(0)
    dec = QueryDecoder(16, [24, 8], 7, d_model=32, layers=2, heads=4, dropout=0.1).eval()
    q, a, x = torch.randn(7, 16), torch.randn(3, 11, 24), torch.randn(3, 5, 8)
    pads = [torch.arange(11)[None] >= torch.tensor([11, 6, 9])[:, None], None]
    logits, maps = dec.forward_with_attention(q, [a, x], pads)
    np.testing.assert_allclose(logits.numpy(), dec(q, [a, x], pads).detach().numpy(), atol=1e-5)
    assert maps[-1].shape == (3, 7, 16) and float(maps[-1][1, :, 6:11].abs().max()) == 0.0
    with pytest.raises(ValueError):
        dec(q, a)


# ------------------------------------------------------------------------------------------------- metrics

def test_learned_offscreen_score_replaces_the_product():
    rng = np.random.default_rng(0)
    t = np.zeros((40, 6, 2))
    t[:, :3, 0] = rng.random((40, 3)) < 0.5
    t[:, :3, 1] = t[:, :3, 0] * (rng.random((40, 3)) < 0.5)
    off = (t[..., 0] > 0) & (t[..., 1] == 0)
    z_noise = rng.standard_normal((40, 6))
    z_off = np.where(off, 5.0, -5.0)
    np.testing.assert_allclose(offscreen_score(z_noise, z_noise, z_off=z_off), sigmoid(z_off))
    m = evaluate(z_noise, z_noise, t, z_off=z_off)
    assert m["map_off"] == 1.0 and m["f1_off"] == 1.0
    assert evaluate(z_noise, z_noise, t)["map_off"] < 1.0


def test_untrained_offscreen_head_is_the_product_rule():
    from v2a_offscreen.models.v1 import Stage1Model

    torch.manual_seed(0)
    q = torch.randn(9, 16)
    model = Stage1Model(q, q, d_audio=12, d_video=10, d_model=32, layers=1, heads=2, offscreen_head=True).eval()
    with torch.no_grad():
        out = model(torch.randn(4, 7, 12), torch.randn(4, 5, 10))
    o = torch.sigmoid(out["audible"]) * (1 - torch.sigmoid(out["visible"]))
    torch.testing.assert_close(torch.sigmoid(out["offscreen"]), o, atol=1e-5, rtol=1e-4)


# ------------------------------------------------------------------------------------------------ training

def _write_ast_store(root: Path, emb: Path, n_tokens=6, d=24, seed=1) -> Path:
    """A second audio store for the same clips: the audible prototypes again, through another projection."""
    rng = np.random.default_rng(seed)
    shard = emb / "shard_000_of_001"
    clips = (shard / "ids.txt").read_text().split()
    audio = np.load(shard / "audio_tokens.npy").astype(np.float32).mean(1)  # (N, D): the planted audible prototypes
    proj = rng.standard_normal((D, d)).astype(np.float32) / np.sqrt(D)
    tokens = audio[:, None] @ proj + 0.3 * rng.standard_normal((len(clips), n_tokens, d)).astype(np.float32)
    out = root / "ast"
    s = out / "shard_000_of_001"
    s.mkdir(parents=True)
    (s / "ids.txt").write_text("\n".join(clips) + "\n")
    np.save(s / "ast_tokens.npy", tokens.astype(np.float16))
    np.save(s / "ast_logits.npy", np.zeros((len(clips), 527), np.float32))
    np.save(s / "lengths.npy", np.full((len(clips), 1), n_tokens, np.int32))
    np.save(s / "done.npy", np.ones(len(clips), bool))
    (out / "meta.yaml").write_text(yaml.safe_dump({"dims": {"ast_tokens": d}}))
    return out


def test_v1_options_options_train_and_reload(tmp_path, monkeypatch):
    emb, data_cfg = _write_fixture(tmp_path)
    ast = _write_ast_store(tmp_path, emb)
    monkeypatch.chdir(tmp_path)
    cfg = {
        "version": "v1", "embeddings": str(emb), "queries": "head", "template": "mean",
        "pool": {"audio": 1, "video": 1},
        "model": {"kind": "decoder", "d_model": 32, "layers": 1, "heads": 2, "dropout": 0.0},
        "train": {"epochs": 12, "batch_size": 32, "lr": 3e-3, "weight_decay": 0.0, "warmup_epochs": 1,
                  "grad_clip": 1.0, "seed": 0},
        "select_metric": "map_off",
        "track": {"clips": [], "extra": 3},
        "audio_extra": "ast", "ast_embeddings": str(ast), "offscreen_head": True,
        "loss": {"kind": "asl", "gamma_pos": 0.0, "gamma_neg": 4.0, "clip": 0.05},
        "augment": {"time_mask": 1, "max_mask_frac": 0.2, "token_drop": 0.1, "mixup": 0.4},
    }
    assert check_config(cfg) == []
    assert check_config({**cfg, "audio_extra": "beats"}) and check_config({**cfg, "loss": {"kind": "focal"}})
    best = train(cfg, data_cfg, "r4", log=lambda s: None)
    assert best["map_a"] > 0.4 and best["map_off"] > 0.3, best
    res = tmp_path / "evaluation/results/r4"
    ev = json.loads((res / "eval.json").read_text())
    assert ev["offscreen"] == "head" and {"map_off_product", "f1_off_product"} <= set(ev)
    assert "σ(z_off)" in (res / "summary.md").read_text()
    run = json.loads((res / "run.json").read_text())
    assert run["tokens"]["extra"] == [6, 24]
    lines = [json.loads(x) for x in (res / "metrics.jsonl").read_text().splitlines()]
    assert "train_loss_off" in lines[-1] and "val_loss_off" in lines[0]
    assert np.load(res / "tracked.npz")["z_off"].shape == (13, 3, C)

    # the checkpoint rebuilds the three decoders and the second audio stream: same val logits as the run
    val = np.load(res / "val_logits.npz")
    model, _ = load_stage1(tmp_path / "outputs/stage1/r4/best.pt")
    assert model.has_extra and model.has_offscreen
    i = 5
    shard = emb / "shard_000_of_001"
    a = torch.from_numpy(np.load(shard / "audio_tokens.npy")[160 + i].astype(np.float32))[None]
    v = torch.from_numpy(np.load(shard / "video_tokens.npy")[160 + i].astype(np.float32))[None]
    x = torch.from_numpy(np.load(ast / "shard_000_of_001/ast_tokens.npy")[160 + i].astype(np.float32))[None]
    with torch.no_grad():
        out = model(a, v, extra_tokens=x)
    np.testing.assert_allclose(out["audible"][0].numpy(), val["z_a"][i], atol=2e-3)
    np.testing.assert_allclose(out["offscreen"][0].numpy(), val["z_off"][i], atol=2e-3)
    tokens, lengths = load_extra(EmbeddingStore(ast), [str(val["clips"][i])], "ast_tokens")
    assert tokens.shape == (1, 6, 24) and int(lengths[0]) == 6


# ---------------------------------------------------------------------------------------------------- AST

@pytest.fixture(scope="module")
def tiny_ast(tmp_path_factory):
    from transformers import ASTConfig, ASTFeatureExtractor, ASTForAudioClassification

    torch.manual_seed(0)
    cfg = ASTConfig(hidden_size=32, num_hidden_layers=1, num_attention_heads=2, intermediate_size=64,
                    num_labels=527, id2label={i: f"label {i}" for i in range(527)},
                    label2id={f"label {i}": i for i in range(527)})
    d = tmp_path_factory.mktemp("ast")
    ASTForAudioClassification(cfg).eval().save_pretrained(d)
    ASTFeatureExtractor().save_pretrained(d)
    return d


def test_ast_patches_are_frequency_major_and_encode_matches_hf(tiny_ast):
    from v2a_offscreen.encoders.ast import AST

    enc = AST(tiny_ast, device="cpu")
    assert (enc.n_freq, enc.n_time, enc.n_tokens) == (12, 101, 102)
    patch = enc.model.audio_spectrogram_transformer.embeddings.patch_embeddings
    x0 = torch.zeros(1, 1024, 128)
    x1 = x0.clone()
    x1[0, 500:516] = 1.0  # frames 500-515: only the time patches starting at frames 490, 500, 510 see them
    with torch.no_grad():
        changed = ((patch(x1) - patch(x0)).abs().sum(-1)[0] > 1e-6).reshape(enc.n_freq, enc.n_time)
    assert changed[:, 49:52].all() and not changed[:, :49].any() and not changed[:, 52:].any()

    x = torch.randn(2, 1024, 128)
    res = enc.encode(x)
    assert res["tokens"].shape == (2, 102, 32) and res["logits"].shape == (2, 527)
    with torch.no_grad():
        hf = enc.model(x)
    np.testing.assert_allclose(res["logits"], hf.logits.numpy(), atol=1e-4)
    np.testing.assert_array_equal(enc.lengths([160_000, 80_000, 0]), [101, 51, 2])


def _write_wav(path: Path, seconds: float, freq: float = 440.0, sr: int = 16_000) -> None:
    path.parent.mkdir(parents=True)
    n = int(seconds * sr)
    samples = (0.3 * np.sin(2 * np.pi * freq * np.arange(n) / sr) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(struct.pack(f"<{n}h", *samples))


def test_extract_ast_writes_a_store(tiny_ast, tmp_path):
    sys.path.insert(0, str(ROOT / "method_b" / "scripts" / "features"))
    import extract_ast

    clips = tmp_path / "clips"
    _write_wav(clips / "aaaaaaaaaaa_000000/audio.wav", 10.0)
    _write_wav(clips / "bbbbbbbbbbb_000000/audio.wav", 5.0, freq=880.0)
    ids = ["aaaaaaaaaaa_000000", "bbbbbbbbbbb_000000", "ccccccccccc_000000"]  # the last has no audio file
    out = tmp_path / "emb"
    summary = extract_ast.extract(str(tiny_ast), clips, ids, out, batch_size=2, workers=0,
                                  report=tmp_path / "report.md")
    assert summary["written"] == 2 and summary["failed"] == ["ccccccccccc_000000"] and not summary["non_finite"]
    store = EmbeddingStore(out)
    assert store.ids == ids[:2]
    assert store.get("ast_tokens", ids[:2]).shape == (2, 102, 32)
    np.testing.assert_array_equal(store.get("lengths", ids[:2])[:, 0], [101, 51])
    assert (tmp_path / "report.md").exists()
    assert yaml.safe_load((out / "meta.yaml").read_text())["tokens"]["count"] == 102
    # resumable: a second call finds nothing to do and keeps the rows
    again = extract_ast.extract(str(tiny_ast), clips, ids, out, batch_size=2, workers=0)
    assert again["written"] == 2
