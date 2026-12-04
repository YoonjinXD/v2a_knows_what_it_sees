"""inference/predict.py: checkpoints -> averaged logits -> calls, with thresholds from the runs' saved val logits."""
import numpy as np
import pandas as pd
import pytest
import torch

from v2a_offscreen.inference.decision import OFF_CODE
from v2a_offscreen.inference.predict import Predictor
from v2a_offscreen.models.stage1 import Stage1Model

C, N = 6, 40
CLIPS = [f"clip{i:02d}" for i in range(N)]


class FakeKey:
    def __init__(self, seed=0):
        rng = np.random.default_rng(seed)
        self.t = (rng.random((N, C, 2)) < 0.3).astype(np.float32)

    def targets(self, clips):
        return self.t[[CLIPS.index(c) for c in clips]]


def save_run(tmp, name, seed, head=True):
    torch.manual_seed(seed)
    q = torch.randn(C, 8)
    model = Stage1Model(q, q, d_audio=12, d_video=10, d_model=16, layers=1, heads=2, offscreen_head=head)
    cfg = {"model": {"kind": "decoder", "d_model": 16, "layers": 1, "heads": 2, "dropout": 0.1},
           "pool": {"audio": 1, "video": 1}}
    (tmp / "out" / name).mkdir(parents=True)
    torch.save({"model": model.state_dict(), "config": cfg, "epoch": 3, "metrics": {}}, tmp / "out" / name / "best.pt")
    rng = np.random.default_rng(seed)
    z = {k: rng.normal(size=(N, C)) for k in ("z_a", "z_v", "z_off")}
    if not head:
        z.pop("z_off")
    (tmp / "res" / name).mkdir(parents=True)
    np.savez(tmp / "res" / name / "val_logits.npz", clips=np.array(CLIPS), **z)
    return z


def enc(seed=0):
    rng = np.random.default_rng(seed)
    return {"audio_tokens": rng.normal(size=(7, 12)).astype(np.float16),
            "video_tokens": rng.normal(size=(5, 10)).astype(np.float16),
            "real_samples": np.array(5 * 1920), "real_frames": np.array(5)}


def test_two_runs_average_logits_and_thresholds(tmp_path):
    z1, z2 = save_run(tmp_path, "r1", 1), save_run(tmp_path, "r2", 2)
    one = Predictor(["r1"], FakeKey(), tmp_path / "out", tmp_path / "res")
    two = Predictor(["r1", "r2"], FakeKey(), tmp_path / "out", tmp_path / "res")
    assert one.has_head and two.epochs == [3, 3]
    np.testing.assert_allclose(two.val_z["off"], (z1["z_off"] + z2["z_off"]) / 2)
    np.testing.assert_allclose(two.saved_val_logits("clip05")["a"], (z1["z_a"][5] + z2["z_a"][5]) / 2)

    za, zb = one.logits(enc()), Predictor(["r2"], FakeKey(), tmp_path / "out", tmp_path / "res").logits(enc())
    z = two.logits(enc())
    np.testing.assert_allclose(z["off"], (za["off"] + zb["off"]) / 2, atol=1e-6)
    t = two.table(z, [f"class{i}" for i in range(C)])
    assert list(t["O (off-screen score)"]) == sorted(t["O (off-screen score)"], reverse=True)
    assert (t["call"] == "off_screen").sum() == (two.calls(z) == OFF_CODE).sum()
    assert two.saved_val_logits("not-a-val-clip") is None


def test_mixed_heads_and_missing_checkpoint_are_refused(tmp_path):
    save_run(tmp_path, "head", 1, head=True)
    save_run(tmp_path, "plain", 2, head=False)
    with pytest.raises(ValueError, match="mix of runs"):
        Predictor(["head", "plain"], FakeKey(), tmp_path / "out", tmp_path / "res")
    with pytest.raises(FileNotFoundError, match="copy it from the cluster"):
        Predictor(["nope"], FakeKey(), tmp_path / "out", tmp_path / "res")
    plain = Predictor(["plain"], FakeKey(), tmp_path / "out", tmp_path / "res")
    assert not plain.has_head and plain.logits(enc())["off"] is None


def test_val_counts_sum_to_the_val_metrics(tmp_path):
    save_run(tmp_path, "r1", 1)
    p = Predictor(["r1"], FakeKey(), tmp_path / "out", tmp_path / "res")
    tot = p.val_counts().sum()
    tp, fp, fn = tot["correct"], tot["false alarm"], tot["missed"]
    assert np.isclose(tp / (tp + fp), p.val["precision_off"]) and np.isclose(tp / (tp + fn), p.val["recall_off"])


def test_outcomes_label_each_answer_key_class_and_call():
    from v2a_offscreen.inference.predict import outcomes

    t = pd.DataFrame({"class": list("abcdef"), "answer key": ["A", "A", "AV", "", "V", ""],
                      "call": ["off_screen", "on_screen", "off_screen", "off_screen", "absent", "absent"]})
    o = outcomes(t).set_index("class")
    assert dict(o["outcome"]) == {"a": "correct", "b": "missed", "c": "false alarm", "d": "false alarm", "e": "fine"}
    assert o.loc["b", "why"] == "off-screen in the key; heard and judged visible"
