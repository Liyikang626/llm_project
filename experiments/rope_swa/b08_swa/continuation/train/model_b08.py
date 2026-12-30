"""0.8B Task 4 + truncated local RoPE with per-layer, per-head learned ALiBi."""
import torch
if __package__:
    from .model_08b_optimized import ModelArgs, Transformer
else:
    from model_08b_optimized import ModelArgs, Transformer

CHECKPOINT_FORMAT = "assignment3-b08-swa8-learned-v1"

def model_args_b08(mode="B08", *, dtype=torch.float32, pad_lm_head=False):
    if mode != "B08":
        raise ValueError("Only the B08 experiment is defined")
    return ModelArgs(
        vocab_size=32801, embed_dim=1536, inter_dim=4096,
        num_attention_heads=24, num_key_value_heads=4, head_dim=128,
        rope_dim=32, n_layers=20, rope_theta=100_000,
        param_dtype=dtype, pad_lm_head=pad_lm_head, bias_mode=mode,
    )
