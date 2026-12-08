"""v3: cross-fit v1 runs answer their held-out fold; the off-screen decoder learns "heard and not seen" from answers."""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import torch
from test_v1_training import C, _write_fixture

from v2a_offscreen.data.splits import crossfit_folds
from v2a_offscreen.eval.report import AnswerKey, split_ids
from v2a_offscreen.models.v3 import AnswerDecoder, load_v3
from v2a_offscreen.training.answers import answer_split, check_answers, load_answers
from v2a_offscreen.training.train_v1 import train
from v2a_offscreen.training.train_v3 import check_config, train_v3

ROOT = Path(__file__).resolve().parents[2]

V1_CFG = {
    "version": "v1", "queries": "head", "template": "mean", "pool": {"audio": 1, "video": 1},
    "model": {"kind": "decoder", "d_model": 32, "layers": 1, "heads": 2, "dropout": 0.0},
    "train": {"epochs": 3, "batch_size": 32, "lr": 3e-3, "weight_decay": 0.0, "warmup_epochs": 1, "grad_clip": 1.0,
              "seed": 0},
    "select_metric": "map_off", "offscreen_head": True,
}


def test_crossfit_folds_keep_videos_together_and_cover():
    rng = np.random.default_rng(0)
    labels = {}
    for yt in range(200):                       # 200 YouTube videos, some with several clips
        for j in range(1 + (yt % 3 == 0) * 2):
            labels[f"{yt:011d}_{j:06d}"] = {f"class{int(k)}" for k in rng.integers(0, 15, size=2)}
    folds = crossfit_folds(labels, 4, seed=0)
    assert set(folds) == set(labels) and set(folds.values()) == {0, 1, 2, 3}
    by_video = {}
    for c, f in folds.items():
        by_video.setdefault(c[:11], set()).add(f)
    assert all(len(f) == 1 for f in by_video.values())          # a video never spans two folds
    sizes = Counter(folds.values())
    assert max(sizes.values()) - min(sizes.values()) <= 0.2 * len(labels) / 4, sizes
    assert crossfit_folds(labels, 4, seed=0) == folds             # the k runs agree on the folds
    with pytest.raises(ValueError):
        crossfit_folds(labels, 1)


def test_crossfit_folds_agree_across_processes():
    """The k fold runs are separate cluster jobs: the folds must not depend on Python's per-process hash seed (set
    order). On 2026-12-07 they did, and the 4 runs' held-out folds overlapped by 3,855 clips."""
    import subprocess

    code = ("from v2a_offscreen.data.splits import crossfit_folds\n"
            "labels = {f'{i:011d}_000000': {f'class {j}' for j in range(i % 7, i % 7 + 3)} for i in range(300)}\n"
            "print(sorted(crossfit_folds(labels, 4, 0).items()))")
    outs = {subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                           env={**__import__("os").environ, "PYTHONHASHSEED": str(s)}).stdout for s in (1, 2, 3)}
    assert len(outs) == 1


def test_crossfit_run_answers_its_heldout_fold(tmp_path, monkeypatch):
    emb, data_cfg = _write_fixture(tmp_path)
    monkeypatch.chdir(tmp_path)
    cfg = {**V1_CFG, "embeddings": str(emb), "crossfit": {"folds": 4, "index": 1, "seed": 0}}
    train(cfg, data_cfg, "fold1", log=lambda s: None)
    key = AnswerKey(data_cfg)
    train_clips = split_ids(data_cfg, "train")
    folds = crossfit_folds({c: set(key._by_clip[c]["label"]) for c in train_clips}, 4, 0)
    held = np.load(tmp_path / "outputs/stage1/fold1/heldout_logits.npz")
    assert sorted(map(str, held["clips"])) == sorted(c for c in train_clips if folds[c] == 1)
    assert held["z_a"].shape == held["z_v"].shape == held["z_off"].shape == (len(held["clips"]), C)
    run = json.loads((tmp_path / "evaluation/results/fold1/run.json").read_text())
    assert run["clips"]["train"] + run["clips"]["heldout"] == len(train_clips)
    assert run["crossfit"]["index"] == 1 and {"A", "V", "off"} <= set(run["heldout_eval"])
    assert "cross-fit for v3" in (tmp_path / "evaluation/results/fold1/summary.md").read_text()


def _planted_answers(tmp_path, data_cfg, runs, noise=1.5, seed=0):
    """Fake cross-fit answers: noisy logits of the true A / V labels, the train split dealt out over `runs`."""
    rng = np.random.default_rng(seed)
    key = AnswerKey(data_cfg)

    def answers(clips):
        y = key.targets(clips)
        return {f"z_{h}": (5.0 * (2 * y[..., i] - 1) - 3.0 + noise * rng.standard_normal(y.shape[:2])).astype(
            np.float32) for i, h in enumerate("av")}

    train_clips, val_clips = split_ids(data_cfg, "train"), split_ids(data_cfg, "val")
    for i, r in enumerate(runs):
        part = train_clips[i :: len(runs)]
        (tmp_path / "outputs/stage1" / r).mkdir(parents=True)
        np.savez(tmp_path / "outputs/stage1" / r / "heldout_logits.npz", clips=np.array(part), **answers(part))
        (tmp_path / "evaluation/results" / r).mkdir(parents=True)
        np.savez(tmp_path / "evaluation/results" / r / "val_logits.npz", clips=np.array(val_clips),
                 **answers(val_clips))


def test_v3_learns_heard_not_seen_from_answers(tmp_path, monkeypatch):
    emb, data_cfg = _write_fixture(tmp_path)
    monkeypatch.chdir(tmp_path)
    runs = [f"f{i}" for i in range(4)]
    cfg = {
        "version": "v3", "embeddings": str(emb), "template": "mean",
        "answers": {"source": "crossfit", "crossfit_runs": runs, "insample_run": "nope"},
        "model": {"d_model": 32, "layers": 1, "heads": 2, "dropout": 0.0},
        "train": {"epochs": 15, "batch_size": 16, "lr": 3e-3, "weight_decay": 0.0, "warmup_epochs": 1,
                  "grad_clip": 1.0, "seed": 0},
        "loss": {"kind": "bce"}, "select_metric": "map_off",
    }
    assert any("f0/heldout_logits.npz" in p for p in check_config(cfg))
    _planted_answers(tmp_path, data_cfg, runs)
    assert check_config(cfg) == []
    assert check_answers({**cfg["answers"], "source": "insample"})          # its files are missing

    best = train_v3(cfg, data_cfg, "v3", log=lambda s: None)
    res = tmp_path / "evaluation/results/v3"
    lines = [json.loads(x) for x in (res / "metrics.jsonl").read_text().splitlines()]
    assert lines[0]["epoch"] == 0 and len(lines) == 16
    # untrained: the class prior; trained: close to the product rule, which is right for these answers
    assert best["map_off"] > lines[0]["map_off"] + 0.3 and best["map_off"] > 0.7, (lines[0]["map_off"], best)
    ev = json.loads((res / "eval.json").read_text())
    assert ev["offscreen"] == "head" and ev["answers"] == "crossfit" and abs(ev["map_off"] - best["map_off"]) < 1e-9
    assert json.loads((res / "run.json").read_text())["clips"] == {"train": 160, "val": 60}
    assert "σ(z_off)" in (res / "summary.md").read_text()

    # the checkpoint rebuilds the decoder: same val logits as the run; attention runs over the 618 answers
    val = np.load(res / "val_logits.npz")
    model, ckpt = load_v3(tmp_path / "outputs/stage1/v3/best.pt")
    assert ckpt["epoch"] == best["epoch"]
    za, zv = torch.from_numpy(val["z_a"][:5]), torch.from_numpy(val["z_v"][:5])
    with torch.no_grad():
        np.testing.assert_allclose(model(za, zv).numpy(), val["z_off"][:5], atol=2e-3)
    logits, maps = model.forward_with_attention(za, zv)
    assert maps[0].shape == (5, C, 2 * C)
    np.testing.assert_allclose(logits.numpy(), val["z_off"][:5], atol=2e-3)

    # evaluation/evaluate.py re-scores a v3 run like a v1 run with the learned head
    sys.path.insert(0, str(ROOT / "evaluation"))
    import evaluate as evaluate_script

    m = evaluate_script.rescore(res, AnswerKey(data_cfg), set(split_ids(data_cfg, "val")))
    assert abs(m["map_off"] - best["map_off"]) < 1e-9 and m["answers"] == "crossfit"


def test_crossfit_answers_must_not_overlap(tmp_path, monkeypatch):
    emb, data_cfg = _write_fixture(tmp_path)
    monkeypatch.chdir(tmp_path)
    _planted_answers(tmp_path, data_cfg, ["f0", "f1"])
    ans = load_answers({"source": "crossfit", "crossfit_runs": ["f0", "f1"]}, data_cfg, log=lambda s: None)
    assert sorted(ans["train"]["clips"]) == sorted(split_ids(data_cfg, "train"))
    assert ans["val"]["z_a"].shape == (60, C)
    with pytest.raises(SystemExit, match="overlap"):
        load_answers({"source": "crossfit", "crossfit_runs": ["f0", "f0"]}, data_cfg, log=lambda s: None)


def test_insample_answers_match_the_runs_own_train_eval(tmp_path, monkeypatch):
    emb, data_cfg = _write_fixture(tmp_path)
    monkeypatch.chdir(tmp_path)
    train({**V1_CFG, "embeddings": str(emb)}, data_cfg, "full", log=lambda s: None)
    out = answer_split("full", "train", data_cfg, log=lambda s: None)
    z = np.load(out)
    assert len(z["clips"]) == 160 and {"z_a", "z_v", "z_off"} <= set(z.files)
    report = json.loads((tmp_path / "evaluation/results/v3_check/insample_full_train.json").read_text())
    for h in ("A", "V", "off"):
        assert abs(report["bce"][h] - report["run_json_train_eval"][h]) < 1e-3, report
    ans = load_answers({"source": "insample", "insample_run": "full"}, data_cfg, log=lambda s: None)
    assert len(ans["train"]["clips"]) == 160 and len(ans["val"]["clips"]) == 60
    with pytest.raises(SystemExit, match="locked"):
        answer_split("full", "test", data_cfg)


def test_answer_decoder_reads_other_classes():
    """Class 0's logit must depend on class 1's answers: the cross-class reading the design is for."""
    torch.manual_seed(0)
    t = torch.randn(4, 16)
    model = AnswerDecoder(t, t, t, d_model=16, layers=1, heads=2, dropout=0.0).eval()
    za, zv = torch.zeros(1, 4), torch.zeros(1, 4)
    zv2 = zv.clone()
    zv2[0, 1] = 8.0
    with torch.no_grad():
        assert not torch.allclose(model(za, zv)[0, 0], model(za, zv2)[0, 0])


def test_v3_mixup_trains_and_mixes_answers_and_targets_alike(tmp_path, monkeypatch):
    from v2a_offscreen.training.train_v3 import mix_answers

    torch.manual_seed(0)
    za, zv = torch.randn(8, C), torch.randn(8, C)
    y = (torch.rand(8, C) < 0.1).float()
    ma, mv, my = mix_answers(za, zv, y, 0.4, rate=1.0)
    assert ma.shape == za.shape and my.shape == y.shape
    assert not torch.equal(ma, za) and bool(((my >= 0) & (my <= 1)).all())   # mixed, targets stay in [0, 1]

    emb, data_cfg = _write_fixture(tmp_path)
    monkeypatch.chdir(tmp_path)
    runs = ["f0", "f1"]
    _planted_answers(tmp_path, data_cfg, runs)
    cfg = {
        "version": "v3", "embeddings": str(emb), "template": "mean",
        "answers": {"source": "crossfit", "crossfit_runs": runs, "insample_run": "-"},
        "model": {"d_model": 32, "layers": 1, "heads": 2, "dropout": 0.0},
        "train": {"epochs": 8, "batch_size": 16, "lr": 3e-3, "weight_decay": 0.0, "warmup_epochs": 1,
                  "grad_clip": 1.0, "seed": 0},
        "loss": {"kind": "bce"}, "augment": {"mixup": 0.4}, "select_metric": "map_off",
    }
    assert check_config(cfg) == [] and check_config({**cfg, "augment": {"time_mask": 2}})
    best = train_v3(cfg, data_cfg, "v3_mix", log=lambda s: None)
    assert best["map_off"] > 0.7, best["map_off"]
