"""Per-class, per-head binary cross-entropy (Section 5)."""
import torch
import torch.nn.functional as F


def stage1_loss(
    logits: dict[str, torch.Tensor],
    targets: dict[str, torch.Tensor],
    masks: dict[str, torch.Tensor] | None = None,
    return_parts: bool = False,
):
    """Sum of mean BCE over heads. masks[h] (B, C) selects entries with a known answer
    (e.g. S is only defined for classes that are audible and visible).

    return_parts=True also returns each head's mean BCE (detached floats), for logging."""
    total, parts = 0.0, {}
    for head, logit in logits.items():
        if head not in targets:
            continue
        loss = F.binary_cross_entropy_with_logits(logit, targets[head], reduction="none")
        if masks is not None and head in masks:
            m = masks[head].float()
            loss = (loss * m).sum() / m.sum().clamp(min=1.0)
        else:
            loss = loss.mean()
        total = total + loss
        parts[head] = float(loss.detach())
    return (total, parts) if return_parts else total
