"""The PE-AV wrapper must read the same states and heads as the HF model's own forward pass.

Uses a tiny randomly initialised model (the real configs with 1 layer per tower and a tiny vision backbone), so
nothing large is downloaded. Real weights are checked on the cluster (cluster/04_extract.sh smoke).
"""
import numpy as np
import pytest
import torch

transformers = pytest.importorskip("transformers")
pytest.importorskip("timm")


def _tiny_model():
    from transformers import ModernBertConfig, PeAudioVideoConfig, PeAudioVideoModel

    text = ModernBertConfig(
        vocab_size=200, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=2,
        pad_token_id=0, bos_token_id=1, eos_token_id=2, cls_token_id=1, sep_token_id=2,
    )
    vision = {
        "model_type": "timm_wrapper", "architecture": "vit_pe_core_tiny_patch16_384", "num_labels": 32,
        "model_args": {"img_size": 64},
    }
    audio = {
        "model_type": "pe_audio_encoder", "hidden_size": 48, "intermediate_size": 96, "num_hidden_layers": 1,
        "num_attention_heads": 2, "head_dim": 24,
        "dac_config": {"model_type": "dac", "encoder_hidden_size": 8, "hidden_size": 64, "codebook_dim": 16,
                       "downsampling_ratios": [2, 4, 5, 8, 6], "hop_length": 1920, "sampling_rate": 48000},
    }
    video = {"model_type": "pe_video_encoder", "hidden_size": 48, "intermediate_size": 96, "num_hidden_layers": 1,
             "num_attention_heads": 2, "head_dim": 24, "vision_config": vision}
    av = {"hidden_size": 48, "intermediate_size": 96, "num_hidden_layers": 1, "num_attention_heads": 2,
          "head_dim": 24, "audio_config": audio, "video_config": video}
    torch.manual_seed(0)
    model = PeAudioVideoModel(PeAudioVideoConfig(text_config=text.to_dict(), audio_video_config=av))
    # non-trivial logit scales so the comparison is meaningful
    for p in [model.audio_model.text_audio_logit_scale, model.video_model.text_video_logit_scale]:
        p.data.fill_(3.0)
    return model.eval()


class _Tok:
    def __call__(self, texts, padding=True, return_tensors="pt"):
        ids = [[1] + [3 + (ord(ch) % 150) for ch in t][:12] + [2] for t in texts]
        n = max(map(len, ids))
        input_ids = torch.tensor([x + [0] * (n - len(x)) for x in ids])
        return transformers.BatchEncoding({"input_ids": input_ids, "attention_mask": (input_ids != 0).long()})


def test_wrapper_matches_model_forward():
    from v2a_offscreen.encoders.pe_av import PEAV, match_probability

    model, tok = _tiny_model(), _Tok()
    enc = PEAV.from_model(model, tok)
    rng = np.random.default_rng(0)
    wav = torch.from_numpy(rng.standard_normal((2, 48000), dtype=np.float32) * 0.1)  # 1 s -> 25 tokens
    frames = torch.from_numpy(rng.integers(0, 255, (2, 6, 64, 64, 3), dtype=np.uint8))
    texts = ["goat bleating", "people laughing", "playing guitar"]

    clips = enc.encode_clips(wav, frames)
    text = enc.encode_text(texts)
    assert clips["audio_tokens"].shape == (2, 25, 48)
    assert clips["video_tokens"].shape == (2, 6, 48)
    assert text["text_audio"].shape == (3, 64)

    from v2a_offscreen.data.media import normalize_frames

    t = tok(texts)
    with torch.no_grad():  # reference: the audio-text and video-text sub-models' own forward passes
        ref_a = model.audio_model(input_ids=t["input_ids"], attention_mask=t["attention_mask"],
                                  input_values=wav[:, None, :])
        ref_v = model.video_model(input_ids=t["input_ids"], attention_mask=t["attention_mask"],
                                  pixel_values_videos=normalize_frames(frames))
    p = enc.logit_params()
    ours_a = match_probability(clips["audio_emb"], text["text_audio"], p["audio_text_scale"], p["audio_text_bias"])
    ours_v = match_probability(clips["video_emb"], text["text_video"], p["video_text_scale"], p["video_text_bias"])
    np.testing.assert_allclose(ours_a, torch.sigmoid(ref_a.logits_audio_text).numpy(), atol=1e-4)
    np.testing.assert_allclose(ours_v, torch.sigmoid(ref_v.logits_video_text).numpy(), atol=1e-4)
    # the encoders inside the fusion module are the same (tied) ones the sub-models use
    np.testing.assert_allclose(clips["audio_cls"], ref_a.audio_outputs.pooler_output.numpy(), atol=1e-4)


def test_padding_is_masked_out():
    """A short clip padded inside a batch must encode like the same clip on its own, unpadded."""
    from v2a_offscreen.encoders.pe_av import PEAV

    enc = PEAV.from_model(_tiny_model(), _Tok())
    rng = np.random.default_rng(1)
    wav = torch.from_numpy(rng.standard_normal((2, 48000), dtype=np.float32) * 0.1)
    frames = torch.from_numpy(rng.integers(0, 255, (2, 6, 64, 64, 3), dtype=np.uint8))
    # clip 1: only 0.6 s of audio (15 tokens) and 4 frames are real. Padding is zeros right after the boundary
    # (as in the real pipeline: the conv front-end sees a little past it), then scribbled to prove the mask works.
    wav[1, 28800:] = 0.0
    wav[1, 28800 + 9600 :] = 5.0
    frames[1, 4:] = 255
    batch = enc.encode_clips(wav, frames, torch.tensor([48000, 28800]), torch.tensor([6, 4]))
    alone = enc.encode_clips(wav[1:, :28800], frames[1:, :4])
    for k in ["audio_emb", "video_emb", "av_emb"]:
        np.testing.assert_allclose(batch[k][1], alone[k][0], atol=2e-4, err_msg=k)


def test_chunked_vision_matches_unchunked():
    """Feeding the vision backbone a few frames at a time (for the Mac) must not change any output."""
    from v2a_offscreen.encoders.pe_av import PEAV

    rng = np.random.default_rng(2)
    wav = torch.from_numpy(rng.standard_normal((2, 48000), dtype=np.float32) * 0.1)
    frames = torch.from_numpy(rng.integers(0, 255, (2, 6, 64, 64, 3), dtype=np.uint8))
    full = PEAV.from_model(_tiny_model(), _Tok()).encode_clips(wav, frames)
    chunked = PEAV.from_model(_tiny_model(), _Tok(), vision_chunk=4).encode_clips(wav, frames)
    for k in full:
        np.testing.assert_allclose(chunked[k], full[k], atol=1e-5, err_msg=k)


def test_load_config_restores_vision_head_size(tmp_path):
    """transformers 5.23 rebuilds the nested timm config from config.json with 2 outputs; real PE-AV checkpoints
    have 1024 (here 32). load_config must restore the real size so the checkpoint loads."""
    from transformers import PeAudioVideoConfig, PeAudioVideoModel

    from v2a_offscreen.encoders.pe_av import load_config

    model = _tiny_model()
    assert model.config.audio_video_config.video_config.vision_config.num_labels == 32
    model.save_pretrained(tmp_path)
    reloaded = PeAudioVideoConfig.from_pretrained(tmp_path).audio_video_config.video_config.vision_config
    if reloaded.num_labels != 32:  # the bug is present: plain loading fails
        with pytest.raises(RuntimeError, match="mismatch"):
            PeAudioVideoModel.from_pretrained(tmp_path)
    fixed = PeAudioVideoModel.from_pretrained(tmp_path, config=load_config(str(tmp_path)))
    head = fixed.video_model.video_encoder.embedder.vision_model.timm_model.head.weight
    assert head.shape[0] == 32
