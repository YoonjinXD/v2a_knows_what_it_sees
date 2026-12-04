"""Per-class, per-head losses (Section 5): binary cross-entropy, or the asymmetric loss for rare positives.

Fewer than 1% of the (clip, class) pairs are positive, so plain BCE spends most of its gradient on easy
negatives. The asymmetric loss (ASL; Ridnik et al., ICCV 2021) down-weights them:

    p = sigmoid(z),  p_m = max(p - clip, 0)
    loss = -[ y (1 - p)^gamma_pos log p  +  (1 - y) p_m^gamma_neg log(1 - p_m) ]

gamma_neg > 0 fades out negatives the model already gets right, and `clip` drops the easiest ones entirely
(p < clip). Targets may be soft (mixup, training/augment.py): both terms are weighted by y and 1 - y.
"""
import torch
import torch.nn.functional as F

LOSS_KINDS = ("bce", "asl")


def binary_loss(logit: torch.Tensor, target: torch.Tensor, cfg: dict | None = None) -> torch.Tensor:
    """Elementwise loss of logits against targets in [0, 1]. cfg: {"kind": "bce"} (default) or
    {"kind": "asl", "gamma_pos": 0, "gamma_neg": 4, "clip": 0.05}."""
    cfg = cfg or {}
    kind = cfg.get("kind", "bce")
    if kind == "bce":
        return F.binary_cross_entropy_with_logits(logit, target, reduction="none")
    if kind != "asl":
        raise ValueError(f"unknown loss kind {kind!r}, expected one of {LOSS_KINDS}")
    gamma_pos, gamma_neg, clip = float(cfg.get("gamma_pos", 0.0)), float(cfg.get("gamma_neg", 4.0)), float(
        cfg.get("clip", 0.05))
    p = torch.sigmoid(logit)
    if clip > 0:
        p_neg = (p - clip).clamp(min=0.0)
        log_not = torch.log((torch.sigmoid(-logit) + clip).clamp(min=1e-8, max=1.0))  # log(1 - p_m)
    else:
        p_neg, log_not = p, F.logsigmoid(-logit)
    pos = target * F.logsigmoid(logit) * (1 - p).pow(gamma_pos)
    neg = (1 - target) * log_not * p_neg.pow(gamma_neg)
    return -(pos + neg)


def stage1_loss(
    logits: dict[str, torch.Tensor],
    targets: dict[str, torch.Tensor],
    masks: dict[str, torch.Tensor] | None = None,
    return_parts: bool = False,
    cfg: dict | None = None,
):
    """Sum over heads of the mean per-entry loss (`binary_loss` with `cfg`; BCE by default). masks[h] (B, C) selects
    entries with a known answer (e.g. S is only defined for classes that are audible and visible).

    return_parts=True also returns each head's mean loss (detached floats), for logging."""
    total, parts = 0.0, {}
    for head, logit in logits.items():
        if head not in targets:
            continue
        loss = binary_loss(logit, targets[head], cfg)
        if masks is not None and head in masks:
            m = masks[head].float()
            loss = (loss * m).sum() / m.sum().clamp(min=1.0)
        else:
            loss = loss.mean()
        total = total + loss
        parts[head] = float(loss.detach())
    return (total, parts) if return_parts else total
