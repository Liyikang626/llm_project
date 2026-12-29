"""Fixed per-query-head ALiBi on the packed FlexAttention path."""

import torch

if __package__:
    from .kerple_packed import build_power_masks, packed_power_attention
else:
    from kerple_packed import build_power_masks, packed_power_attention


def linear_bias_table(slopes, length):
    """bias[h, d] = -slope[h] * d in FP32. Inactive heads have zero slope."""
    distances = torch.arange(length, device=slopes.device, dtype=torch.float32)
    return -slopes.float()[:, None] * distances


def packed_alibi_attention(q, k, v, cu_seqlens, max_seqlen, window, slopes):
    """Single-layer entry point. The full model shares both masks and the table across layers."""
    masks = build_power_masks(cu_seqlens, q.size(0), windows=(window,))
    table = linear_bias_table(slopes, q.size(0))
    return packed_power_attention(q, k, v, masks[window], table)
