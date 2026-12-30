"""0.1B full original RoPE, with ALiBi on half of global query heads only."""
import torch
from model_08b_optimized import ModelArgs, Transformer
CHECKPOINT_FORMAT = "rope01-global-half-alibi-v1"
ROPE_DIMS = {"fixed":32,"learned":32}
def model_args_01b(mode, *, dtype=torch.float32, pad_lm_head=False):
    if mode not in ROPE_DIMS: raise ValueError(mode)
    return ModelArgs(vocab_size=32801,embed_dim=768,inter_dim=2048,
        num_attention_heads=12,num_key_value_heads=4,head_dim=128,
        rope_dim=32,n_layers=6,rope_theta=100_000,param_dtype=dtype,
        pad_lm_head=pad_lm_head,global_half_alibi=mode)

def load_01b_checkpoint(path, device="cpu"):
    checkpoint=torch.load(path,map_location="cpu",weights_only=True)
    if checkpoint.get("format") != CHECKPOINT_FORMAT: raise ValueError("Not a global-half 0.1B checkpoint")
    device=torch.device(device)
    dtype=torch.bfloat16 if device.type=="cuda" else torch.float32
    with torch.device(device):
        model=Transformer(model_args_01b(checkpoint["rope_mode"],dtype=dtype,pad_lm_head=device.type=="cuda"))
    model.load_state_dict(checkpoint["model"],strict=True)
    return model.eval(), checkpoint["rope_mode"]
