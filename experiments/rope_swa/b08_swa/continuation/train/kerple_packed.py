"""Packed, differentiable causal power biases for the PyTorch 2.14 Triton backend."""

from functools import cache

import torch


_BLOCK_SIZE = 128


def power_bias_table(amplitude, exponent, length):
    """One FP32 entry per (query head, distance), shared by all documents."""
    distances = torch.arange(length, device=amplitude.device, dtype=torch.float32)
    # log(1) at distance zero is a finite placeholder. Masking that entry to
    # zero gives the correct value and the correct zero gradient for p and a.
    log_distance = distances.clamp_min(1).log()
    powers = (exponent.float()[:, None] * log_distance).exp()
    return (-amplitude.float()[:, None] * powers).masked_fill(distances == 0, 0)


def _ordered_blocks(tile_mask):
    # The first count entries in each row list its allowed key tiles in order.
    # Batch and head axes are both broadcast: all heads share document edges.
    tile_mask = tile_mask[None, None]
    counts = tile_mask.sum(dim=-1, dtype=torch.int32)
    indices = torch.argsort(tile_mask.to(torch.int32), dim=-1, descending=True, stable=True)
    return counts, indices.to(torch.int32).contiguous()


def _document_mask(doc_ids, left_window):
    length = doc_ids.numel()

    def mask_mod(batch, head, q, k):
        # Triton may evaluate a masked-off lane beyond the final partial tile.
        same_document = doc_ids[q.clamp(max=length - 1)] == doc_ids[k.clamp(max=length - 1)]
        allowed = (q < length) & (k < length) & (q >= k) & same_document
        if left_window >= 0:
            allowed = allowed & (q - k <= left_window)
        return allowed

    return mask_mod


def build_power_masks(cu_seqlens, total_tokens, windows=((-1, -1), (512, 0))):
    """Build both layers' masks once per batch using O((total_tokens/128)^2) tile metadata."""
    from torch.nn.attention.flex_attention import BlockMask

    if total_tokens < 1:
        raise ValueError("packed self-attention requires at least one token")
    tokens = torch.arange(total_tokens, device=cu_seqlens.device, dtype=cu_seqlens.dtype)
    doc_ids = torch.bucketize(tokens, cu_seqlens[1:], right=True, out_int32=True)
    starts = tokens[::_BLOCK_SIZE].long()
    ends = (starts + _BLOCK_SIZE - 1).clamp_max(total_tokens - 1)
    first_doc = doc_ids[starts]
    last_doc = doc_ids[ends]
    # A key tile strictly before the query tile can still be completely masked
    # by document boundaries. Classify interval overlap using sorted doc IDs.
    overlaps = (first_doc[:, None] <= last_doc[None, :]) & (last_doc[:, None] >= first_doc[None, :])
    possible = overlaps & (starts[None, :] <= ends[:, None])
    single_doc = first_doc == last_doc
    full = (single_doc[:, None] & single_doc[None, :]
            & (first_doc[:, None] == first_doc[None, :]) & (ends[None, :] <= starts[:, None]))

    masks = {}
    for window in windows:
        left, right = window
        if window != (-1, -1) and (left < 0 or right != 0):
            raise ValueError(f"unsupported causal window {window}")
        valid, unmasked = possible, full
        if left >= 0:
            valid = valid & (starts[:, None] - ends[None, :] <= left)
            unmasked = unmasked & (ends[:, None] - starts[None, :] <= left)
        # Full tiles skip all per-token mask checks. Partial tiles check the
        # actual query & key indices against their documents and the window.
        masks[window] = BlockMask.from_kv_blocks(
            *_ordered_blocks(valid & ~unmasked),
            *_ordered_blocks(unmasked),
            BLOCK_SIZE=_BLOCK_SIZE,
            mask_mod=_document_mask(doc_ids, left),
            seq_lengths=(total_tokens, total_tokens),
        )
    # Same IDs as the attention mask, reused in the 15 local backward passes.
    masks["b08_doc_ids"] = doc_ids
    return masks


def _power_attention(q, k, v, block_mask, bias_table):
    from torch.nn.attention.flex_attention import flex_attention

    def score_mod(score, batch, head, q_pos, k_pos):
        # Invalid lanes can reach this callback before the mask is applied.
        distance = (q_pos - k_pos).clamp(min=0, max=bias_table.shape[1] - 1)
        return score + bias_table[head, distance]

    # The Triton backward can scatter gradients into a captured tensor.
    # This produces a [heads, distances] gradient, including every document,
    # which autograd then propagates to each head's amplitude and exponent.
    return flex_attention(
        q, k, v, score_mod=score_mod, block_mask=block_mask, enable_gqa=True,
        kernel_options={"BACKEND": "TRITON"},
    )


@cache
def _compiled_power_attention():
    return torch.compile(_power_attention, fullgraph=True)


def packed_power_attention(q, k, v, block_mask, bias_table):
    """Attend on [total_tokens, heads, dim] with a batch's prepared mask and bias table."""
    # Transpose the packed storage as views; GQA maps 24 query heads to 4 KV heads.
    out = _compiled_power_attention()(
        q.transpose(0, 1).unsqueeze(0), k.transpose(0, 1).unsqueeze(0),
        v.transpose(0, 1).unsqueeze(0), block_mask, bias_table,
    )
    return out.squeeze(0).transpose(0, 1)
