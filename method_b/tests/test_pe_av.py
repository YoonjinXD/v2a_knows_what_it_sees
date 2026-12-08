"""The PE-AV wrapper must read the same states and heads as the HF model's own forward pass.

Uses a tiny randomly initialised model (the real configs with 1 layer per tower and a tiny vision backbone), so
nothing large is downloaded. Real weights are checked on the cluster (method_b/cluster/04_extract.sh smoke).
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


@pytest.mark.parametrize("padded", [False, True])
def test_fusion_on_cached_tokens_matches_model(padded, tmp_path):
    """Phase 4 re-runs only the fusion module on cached audio / video tokens; it must give the full model's fused
    tokens and CLS, also for a padded clip and after loading from disk."""
    from v2a_offscreen.data.media import normalize_frames
    from v2a_offscreen.encoders.pe_av import AVFusion

    model = _tiny_model()
    rng = np.random.default_rng(3)
    wav = torch.from_numpy(rng.standard_normal((2, 48000), dtype=np.float32) * 0.1)
    frames = torch.from_numpy(rng.integers(0, 255, (2, 6, 64, 64, 3), dtype=np.uint8))
    kw, a_len, v_len = {}, None, None
    if padded:  # clip 1: 0.6 s of audio (15 tokens) and 4 real frames
        wav[1, 28800:] = 0.0
        kw = {"padding_mask": (torch.arange(48000)[None] < torch.tensor([48000, 28800])[:, None]).long(),
              "padding_mask_videos": (torch.arange(6)[None] < torch.tensor([6, 4])[:, None]).long()}
        a_len, v_len = torch.tensor([25, 15]), torch.tensor([6, 4])
    with torch.no_grad():
        ref = model.audio_video_encoder(input_values=wav[:, None, :], pixel_values_videos=normalize_frames(frames),
                                        **kw)
    a, v = ref.audio_model_output.last_hidden_state, ref.video_model_output.last_hidden_state
    assert a.shape[1] == 25 and v.shape[1] == 6  # video gets resampled to the audio rate inside the fusion

    fusion = AVFusion(model)
    tok, cls = fusion(a, v, a_len, v_len)
    np.testing.assert_allclose(cls.numpy(), ref.pooler_output.numpy(), atol=1e-5)
    np.testing.assert_allclose(tok.numpy(), ref.last_hidden_state.numpy(), atol=1e-5)
    assert not any(p.requires_grad for p in fusion.parameters())

    model.save_pretrained(tmp_path)
    tok2, cls2 = AVFusion.from_pretrained(str(tmp_path))(a, v, a_len, v_len)
    np.testing.assert_allclose(cls2.numpy(), cls.numpy(), atol=1e-5)
    np.testing.assert_allclose(tok2.numpy(), tok.numpy(), atol=1e-5)


def test_masked_groupnorm_float16_has_no_nan():
    """A padded clip in float16 (the Mac) made all-NaN video tokens: the masked GroupNorm summed ~500k values in
    fp16. After fp32_masked_groupnorm it must match float32."""
    from transformers.models.pe_video.modeling_pe_video import PeVideoMaskedGroupNorm

    from v2a_offscreen.encoders.pe_av import fp32_masked_groupnorm

    torch.manual_seed(0)
    norm32 = PeVideoMaskedGroupNorm(num_groups=1, num_channels=1792)
    norm16 = PeVideoMaskedGroupNorm(num_groups=1, num_channels=1792).half()
    norm16.load_state_dict(norm32.state_dict())
    x = torch.randn(1, 1792, 300) + 3.0
    mask = (torch.arange(300) < 285).long()[None, None].expand(1, 1792, 300)   # 285 real frames of 300
    assert torch.isnan(norm16(x.half(), padding_mask=mask)).any()              # the bug, unpatched
    assert fp32_masked_groupnorm(torch.nn.Sequential(norm16)) == 1
    out = norm16(x.half(), padding_mask=mask)
    assert out.dtype == torch.float16 and not torch.isnan(out).any()
    torch.testing.assert_close(out.float(), norm32(x, padding_mask=mask), atol=1e-2, rtol=1e-2)
