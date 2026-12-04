"""Augmentation for training on cached encoder tokens (v1 round 4). Training only; val and test see clean clips.

The encoders are frozen and their outputs cached, so augmentation works on the token sequences themselves:

    time_mask      hide this many random spans per stream, each 1 to max_mask_frac of the clip long
    token_drop     hide each token with this probability
    mixup          blend a random half of the batch with other clips: tokens and targets alike,
                   lambda ~ Beta(alpha, alpha) per clip, folded so the clip's own share is >= 0.5

Hidden tokens are marked as padding in the attention mask, so the decoders skip them (masking, not zeroing:
a zero token would still be attended to). Every clip keeps at least one token. The streams are the model's
keyword inputs: audio, video and, with a second audio encoder, extra tokens (models/stage1.py).
"""
from __future__ import annotations

import torch

STREAMS = (("audio_tokens", "audio_pad"), ("video_tokens", "video_pad"), ("extra_tokens", "extra_pad"))
AUGMENT_KEYS = ("time_mask", "max_mask_frac", "token_drop", "mixup")
MIXUP_RATE = 0.5  # share of each batch that is mixed


def hide_tokens(pad: torch.Tensor | None, batch: int, t: int, device, time_mask: int = 0, max_frac: float = 0.1,
                token_drop: float = 0.0) -> torch.Tensor | None:
    """A key-padding mask (B, T), True = skip, with random spans and tokens hidden on top of `pad` (the real
    padding, or None). Returns `pad` unchanged when nothing is to be hidden."""
    if time_mask <= 0 and token_drop <= 0:
        return pad
    hidden = torch.zeros(batch, t, dtype=torch.bool, device=device)
    if time_mask > 0 and max_frac > 0:
        span = max(1, round(max_frac * t))
        pos = torch.arange(t, device=device)[None]
        for _ in range(time_mask):
            length = torch.randint(1, span + 1, (batch, 1), device=device)
            start = (torch.rand(batch, 1, device=device) * (t - length + 1)).long()
            hidden |= (pos >= start) & (pos < start + length)
    if token_drop > 0:
        hidden |= torch.rand(batch, t, device=device) < token_drop
    out = hidden if pad is None else pad | hidden
    empty = out.all(1)
    if bool(empty.any()):  # never hide a whole clip: give back its first real token
        first = torch.zeros(batch, dtype=torch.long, device=device) if pad is None else (~pad).long().argmax(1)
        out[empty, first[empty]] = False
    return out


def mixup(inputs: dict, targets: dict[str, torch.Tensor], alpha: float, rate: float = MIXUP_RATE
          ) -> tuple[dict, dict[str, torch.Tensor]]:
    """Mix a random `rate` of the clips with a random partner from the same batch. Tokens and targets get the same
    weight lambda (the clip's own share, >= 0.5); a token position is padding if it is padding in either clip."""
    x0 = inputs["audio_tokens"]
    b, device = x0.shape[0], x0.device
    lam = torch.distributions.Beta(alpha, alpha).sample((b,)).to(device)
    lam = torch.maximum(lam, 1 - lam)
    lam = torch.where(torch.rand(b, device=device) < rate, lam, torch.ones_like(lam))
    perm = torch.randperm(b, device=device)
    out = dict(inputs)
    for tok, pad in STREAMS:
        if tok in inputs:
            w = lam.view(b, 1, 1).to(inputs[tok].dtype)
            out[tok] = w * inputs[tok] + (1 - w) * inputs[tok][perm]
            if inputs.get(pad) is not None:
                out[pad] = inputs[pad] | inputs[pad][perm]
    w = lam.view(b, 1)
    return out, {k: w * y + (1 - w) * y[perm] for k, y in targets.items()}


def augment_batch(inputs: dict, targets: dict[str, torch.Tensor], cfg: dict | None
                  ) -> tuple[dict, dict[str, torch.Tensor]]:
    """Apply the config's augmentations (all off by default) to one training batch: mixup first, then hiding."""
    cfg = cfg or {}
    unknown = set(cfg) - set(AUGMENT_KEYS)
    if unknown:
        raise ValueError(f"unknown augment keys {sorted(unknown)}, expected {AUGMENT_KEYS}")
    alpha = float(cfg.get("mixup") or 0.0)
    if alpha > 0:
        inputs, targets = mixup(inputs, targets, alpha)
    time_mask, token_drop = int(cfg.get("time_mask") or 0), float(cfg.get("token_drop") or 0.0)
    if time_mask > 0 or token_drop > 0:
        inputs = dict(inputs)
        for tok, pad in STREAMS:
            if tok in inputs:
                x = inputs[tok]
                inputs[pad] = hide_tokens(inputs.get(pad), x.shape[0], x.shape[1], x.device, time_mask,
                                          float(cfg.get("max_mask_frac", 0.1)), token_drop)
    return inputs, targets
