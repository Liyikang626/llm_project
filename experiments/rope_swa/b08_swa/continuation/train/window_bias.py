"""SWA, with the original 16 frequencies truncated at index 7."""
import torch
from torch import nn

PAIRS = {"B08": 8}
W = 512
LAYERS = tuple(i for i in range(1, 21) if i % 4)
HEADS = 24

def parameters_for(mode, device):
    if mode is None:
        return None
    if mode not in PAIRS:
        raise ValueError(mode)
    return nn.Parameter(torch.zeros(len(LAYERS), HEADS, 1, device=device, dtype=torch.float32))

def tables(mode, params, slopes, length):
    # Replicate the 0.1B E branch including the padded distance lookup layout.
    assert mode == "B08" and params.shape == (15,24,1) and slopes.shape == (24,)
    d = torch.arange(min(length, W+1), device=slopes.device, dtype=torch.float32)
    bias = -(slopes[None,:] * params[:,:,0].exp()).unsqueeze(-1) * d
    if length > W+1:
        bias = torch.nn.functional.pad(bias, (0,length-W-1))
    return bias.contiguous().unbind(0)
