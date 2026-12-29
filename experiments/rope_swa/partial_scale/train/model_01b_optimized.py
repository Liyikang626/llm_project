"""0.1B position-encoding experiments with the optimized transformer and Task 3 shapes."""

import torch

if __package__:
    from .model_08b_optimized import ModelArgs, Transformer
else:
    from model_08b_optimized import ModelArgs, Transformer


# 每连续 3 个 Q 头共用一个 KV 头。前四组逐步扩展，第五、六组取连续的完整 KV 组。
# 编号从 0 开始，每层相同。保留原有模式名，旧 checkpoint 仍按相同斜率加载。
PARTIAL_ALIBI_HEADS = {
    "alibi2": (9, 4),
    "alibi4": (9, 4, 2, 6),
    "alibi6": (9, 4, 2, 6, 0, 3),
    "alibi8": (9, 4, 2, 6, 0, 3, 7, 10),
    "alibi3_prefix": (0, 1, 2),
    "alibi6_prefix": (0, 1, 2, 3, 4, 5),
}
KERPLE_MODES = ("kerple4_fixed", "kerple4_learned")
ROPE_DIMS = {"swa16_nope": 32, "swa16_alibi": 32, "partial": 32, "full": 128, "nope": 0, "alibi": 0, "partial_rope_local": 32,
             **dict.fromkeys(KERPLE_MODES, 0),
             **dict.fromkeys(PARTIAL_ALIBI_HEADS, 0)}
CHECKPOINT_FORMAT = "assignment3-rope-01b-v1"
# The selected planes and gain now apply to every layer, including the global layer.
SWEEP = {f"p{d}": (tuple(range(16)),d) for d in (64,32,16)}
ROPE_DIMS.update(dict.fromkeys(SWEEP,32))


def model_args_01b(mode, *, dtype=torch.float32, pad_lm_head=False):
    if mode not in ROPE_DIMS:
        raise ValueError(f"Unknown position-encoding mode {mode!r}; choose from {tuple(ROPE_DIMS)}")
    kerple = mode in KERPLE_MODES
    planes, d = SWEEP.get(mode, (None,128))
    return ModelArgs(
        vocab_size=32801, embed_dim=768, inter_dim=2048,
        num_attention_heads=12, num_key_value_heads=4, head_dim=128,
        rope_dim=ROPE_DIMS[mode], n_layers=6, rope_theta=100_000,
        param_dtype=dtype, pad_lm_head=pad_lm_head,
        use_alibi=(mode == "alibi" or mode in PARTIAL_ALIBI_HEADS or kerple),
        alibi_head_ids=PARTIAL_ALIBI_HEADS["alibi4"] if kerple else PARTIAL_ALIBI_HEADS.get(mode),
        kerple_initial_powers=(0.25, 0.5, 1.0, 2.0) if kerple else None,
        kerple_learnable=(mode == "kerple4_learned"),
        rope_local_only=(mode == "partial_rope_local"),
        swa16=mode in ("swa16_nope","swa16_alibi"),
        local_linear_bias=mode == "swa16_alibi",
        local_planes=planes,local_divisor_squared=d,
    )


def load_01b_checkpoint(path, device="cpu"):
    """Load a research checkpoint or the original Task 3 baseline_0.1b_final.pt."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("format") == CHECKPOINT_FORMAT:
        mode = checkpoint["rope_mode"]
        weights = checkpoint["model"]
    elif "embed.weight" in checkpoint and "lm_head.weight" in checkpoint:
        # 历史 Task 3 baseline 是纯 state_dict。那次训练的配置是 partial 32/128。
        mode = "partial"
        weights = checkpoint
    else:
        raise ValueError("Expected a 0.1B RoPE experiment or the original Task 3 baseline state_dict")
    device = torch.device(device)
    # GPU 实验用训练时的 BF16 权重精度；CPU 上用 FP32，便于检查。
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    with torch.device(device):
        model = Transformer(model_args_01b(mode, dtype=dtype, pad_lm_head=device.type == "cuda"))
    model.load_state_dict(weights, strict=True)
    return model.eval(), mode
