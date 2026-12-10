import torch


def mask_logits(
    logits: torch.Tensor,
    action_mask: torch.Tensor,
) -> torch.Tensor:

    legal_actions = action_mask.bool()

    return logits.masked_fill(
        ~legal_actions,
        torch.finfo(logits.dtype).min,
    )