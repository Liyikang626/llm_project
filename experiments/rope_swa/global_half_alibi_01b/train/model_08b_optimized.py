import os
if __package__:
    from .window_bias import PAIRS, parameters_for, tables
else:
    from window_bias import PAIRS, parameters_for, tables
from functools import lru_cache
import torch
from torch import nn
import torch.nn.functional as F
from dataclasses import dataclass
from typing import Dict, Optional, Literal, Tuple, Iterator

# 第十三轮优化：门控入口在 CPU 上也可导入，只有满足 GPU 快路径条件时才加载 Triton。
if __package__:
    from .gate_epilogue_optimized import attention_gate, gated_output_projection
else:
    from gate_epilogue_optimized import attention_gate, gated_output_projection

# 优化 1(第一次优化): 对同一输入的线性投影拼权重，只做一次 GEMM。
# 具体的拼接顺序和切分宽度见 MHA.forward 和 MLP.forward。
# 优化 2: 在课程 H100 上给合适的算子选快核。这两个开关只控制相应的前后向内核。
USE_TILE_KERNELS = os.environ.get("TASK4_TILE_KERNELS", "1") == "1"
USE_DEEP_GEMM = os.environ.get("TASK4_DEEP_GEMM", "1") == "1"
# 优化 5(第五轮优化): 在 H100 的 FA3 训练和验证路径融合 Q/K RMSNorm 与 partial RoPE。
USE_FUSED_QK_ROPE = os.environ.get("TASK4_FUSED_QK_ROPE", "1") == "1"
# 优化 6（第六轮优化）：在输出投影的反向矩阵乘法中计算注意力输出与门控的梯度。
USE_FUSED_GATE_EPILOGUE = os.environ.get("TASK4_FUSED_GATE_EPILOGUE", "1") == "1"


class _DeepGemmLinear(torch.autograd.Function):
    """优化 2: 对二维 BF16 输入和权重实现可训练的 Y = X @ W.T。"""

    @staticmethod
    def forward(ctx, x, weight):
        import deep_gemm

        # DeepGEMM 把结果写入第三个参数。X 是 [tokens, in]，W 是 [out, in]。
        y = x.new_empty((x.size(0), weight.size(0)))
        deep_gemm.bf16_gemm_nt(x, weight, y)
        ctx.save_for_backward(x, weight)
        return y

    @staticmethod
    def backward(ctx, grad_y):
        import deep_gemm

        x, weight = ctx.saved_tensors
        grad_y = grad_y.contiguous()
        grad_x = grad_weight = None
        if ctx.needs_input_grad[0]:
            grad_x = torch.empty_like(x)
            deep_gemm.bf16_gemm_nn(grad_y, weight, grad_x)  # dX = dY @ W
        if ctx.needs_input_grad[1]:
            grad_weight = torch.empty_like(weight)
            deep_gemm.bf16_gemm_tn(grad_y, x, grad_weight)  # dW = dY.T @ X
        return grad_x, grad_weight


def _packed_projection(x, weight):
    # 显式转换放在 autograd.Function 外面：反向经过 cast 和 cat 后，
    # 梯度会回到各自的模型参数，Muon 仍能分开更新各个矩阵。
    if not (USE_DEEP_GEMM and x.is_cuda and torch.is_autocast_enabled("cuda")):
        return F.linear(x, weight)
    in_dim = x.size(-1)
    out_dim = weight.size(0)
    # 只给前后向均对齐的大投影选 DeepGEMM。0.8B 每卡为 2 × 16384 个 token。
    if not (
        torch.get_autocast_dtype("cuda") == torch.bfloat16
        and torch.cuda.get_device_capability(x.device) == (9, 0)
        and x.dtype in (torch.bfloat16, torch.float32)
        and weight.dtype in (torch.bfloat16, torch.float32)
        and x.is_contiguous() and weight.is_contiguous()
        and x.numel() > 0 and in_dim % 128 == 0 and out_dim % 128 == 0
        and (x.numel() // in_dim) % 128 == 0
    ):
        return F.linear(x, weight)
    x2 = x.view(-1, in_dim).to(torch.bfloat16)
    y2 = _DeepGemmLinear.apply(x2, weight.to(torch.bfloat16))
    return y2.view(*x.shape[:-1], out_dim)


class _TileSwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate_up):
        from tile_kernels.quant import swiglu_forward

        # 输入左右两半依次为 gate、up。融合计算 SiLU(gate) * up，一次写出结果。
        ctx.save_for_backward(gate_up)
        return swiglu_forward(gate_up, "bf16")

    @staticmethod
    def backward(ctx, grad_y):
        from tile_kernels.quant import swiglu_backward

        (gate_up,) = ctx.saved_tensors
        # 返回同样打包的 [d_gate | d_up]，由上游的合并投影继续反传。
        (grad_gate_up,) = swiglu_backward(gate_up, grad_y.contiguous(), "bf16")
        return grad_gate_up


class _TileRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, eps):
        from tile_kernels.quant import norm_forward

        # rstd 是每个 token 的 1 / sqrt(mean(x²) + eps)，反向可直接复用。
        y, rstd, norm_input = norm_forward(x, weight, eps, with_rstd=True)
        ctx.save_for_backward(norm_input, weight, rstd)
        return y

    @staticmethod
    def backward(ctx, grad_y):
        from tile_kernels.quant import norm_backward

        x, weight, rstd = ctx.saved_tensors
        grad_x, grad_weight = norm_backward(grad_y.contiguous(), x, weight, rstd)
        return grad_x, grad_weight, None  # eps 是超参数


@dataclass
class ModelArgs:
    vocab_size: int
    embed_dim: int
    inter_dim: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int

    rope_dim: int

    n_layers: int
    rope_theta: float
    # 优化 4（第四轮优化）：在指定精度下直接初始化模型权重；RoPE 频率保持 FP32。
    param_dtype: torch.dtype = torch.float32
    # 第十一轮优化：训练入口可单独启用 LM head 对齐，vocab_size 始终是真实词表大小。
    pad_lm_head: bool = False
    use_alibi: bool = False
    # When ALiBi is enabled, None gives all query heads their original slopes.
    alibi_head_ids: Optional[Tuple[int, ...]] = None
    kerple_initial_powers: Optional[Tuple[float, ...]] = None
    kerple_learnable: bool = False
    rope_local_only: bool = False
    # Keep the original 32-coordinate layout and inverse frequency denominator.
    swa16: bool = False
    local_linear_bias: bool = False
    bias_mode: Optional[str] = None
    global_half_alibi: Optional[str] = None

class KVCache:
    def __init__(self):
        # 层号 -> (这一层的 K, 这一层的 V)
        self.cache = {}

    def get_seq_length(self, layer_idx=0):
        if layer_idx not in self.cache:
            return 0

        K, V = self.cache[layer_idx]
        return K.size(-2)

    def update(self, layer_idx, K_new, V_new):
        if layer_idx in self.cache:
            K_old, V_old = self.cache[layer_idx]

            # 沿序列长度维度拼接
            K = torch.cat([K_old, K_new], dim=-2)
            V = torch.cat([V_old, V_new], dim=-2)
        else:
            K = K_new
            V = V_new

        self.cache[layer_idx] = (K, V)
        return K, V

class Embedding(nn.Module):
    def __init__(self, vocab_size: int, dim: int, *, dtype: torch.dtype = torch.float32):
        super().__init__()
        weight = torch.empty(vocab_size, dim, dtype=dtype)
        nn.init.normal_(weight, mean=0.0, std=0.02)
        self.weight = nn.Parameter(weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        #embedding = torch.empty(x.size(0), x.size(1), self.weight.size(1))
        #for i in range(x.size(0)):
        #    for j in range(x.size(1)):
        #        embedding[i, j] = self.weight[x[i, j]]
        #return embedding
        return self.weight[x]

class Linear(nn.Module):
    def __init__(self, in_features: int, out_features: int, *, dtype: torch.dtype = torch.float32):
        super().__init__()
        weight = torch.empty(out_features, in_features, dtype=dtype)
        nn.init.normal_(weight, mean=0.0, std=0.02)
        self.weight = nn.Parameter(weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.weight.T


class PaddedLMHead(nn.Module):
    """第十一轮优化：输出投影使用对齐的矩阵，模型接口和 checkpoint 使用真实词表。"""

    def __init__(self, embed_dim, vocab_size, physical_rows, *, dtype):
        super().__init__()
        self.vocab_size = vocab_size
        weight = torch.empty(physical_rows, embed_dim, dtype=dtype)
        # 与原始 Linear 按相同形状抽样，从而可用同一个 seed 对照。补齐行的初值和梯度都是 0。
        nn.init.normal_(weight[:vocab_size], mean=0.0, std=0.02)
        weight[vocab_size:].zero_()
        self.weight = nn.Parameter(weight)

    def forward(self, x):
        # 三个 GEMM（前向、dX、dW）使用物理行数。只将真实列的视图交给 CE 或生成器。
        logits = x @ self.weight.T
        return logits[..., :self.vocab_size]

    def _save_to_state_dict(self, destination, prefix, keep_vars):
        super()._save_to_state_dict(destination, prefix, keep_vars)
        key = prefix + "weight"
        destination[key] = destination[key][:self.vocab_size]

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        # 新旧 checkpoint 都可以按逻辑形状保存。只在加载时补零，兼容 meta + assign=True。
        key = prefix + "weight"
        saved = state_dict.get(key)
        if torch.is_tensor(saved) and saved.shape == (self.vocab_size, self.weight.size(1)):
            state_dict[key] = F.pad(saved, (0, 0, 0, self.weight.size(0) - self.vocab_size))
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                      missing_keys, unexpected_keys, error_msgs)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6, *, dtype: torch.dtype = torch.float32):
        super().__init__()
        weight = torch.empty(dim, dtype=dtype)
        nn.init.ones_(weight)
        self.weight = nn.Parameter(weight)
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 优化 4（第四轮优化）：融合内核支持输入和权重同为 BF16 或 FP32。
        hidden = x.size(-1)
        if (USE_TILE_KERNELS and x.is_cuda and x.dtype == self.weight.dtype
                and x.dtype in (torch.bfloat16, torch.float32)
                and x.is_contiguous() and 0 < hidden <= 8192 and hidden % 32 == 0):
            y = _TileRMSNorm.apply(x.view(-1, hidden), self.weight, self.eps)
            return y.view_as(x)
        if x.dtype == self.weight.dtype == torch.bfloat16:
            # 转置后的 Q/K 也按最后一维算 FP32 统计，末尾一次舍入回 BF16。
            x_float = x.float()
            rstd = torch.rsqrt(x_float.square().mean(dim=-1, keepdim=True) + self.eps)
            return (x_float * rstd * self.weight.float()).to(x.dtype)
        mean_square = torch.mean(x ** 2, dim=-1, keepdim=True) #对最后一维做归一化
        norm = torch.sqrt(mean_square + self.eps)
        return x / norm * self.weight

class MLP(nn.Module):
    def __init__(self, embed_dim: int, inter_dim: int, *, dtype: torch.dtype = torch.float32):
        super().__init__()
        self.gate_proj = Linear(embed_dim, inter_dim, dtype=dtype)
        self.up_proj = Linear(embed_dim, inter_dim, dtype=dtype)
        self.down_proj = Linear(inter_dim, embed_dim, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 优化 1（第一次优化）：两个权重都是 [inter_dim, embed_dim]。按行上下拼接后，
        # 只需对同一份 x 做一次矩阵乘法，得到 [B, L, 2 * inter_dim]。
        packed_weight = torch.cat((self.gate_proj.weight, self.up_proj.weight), dim=0)
        gate_up = _packed_projection(x, packed_weight)
        # 前半段是原 gate_proj(x)，后半段是原 up_proj(x)，各占 4096 维（0.8B）。
        hidden = self.up_proj.weight.size(0)
        # 优化 2：TileKernels 直接读取上一步打包的 [gate | up]。展平 B、L 是视图，
        # 每一行仍是一个 token；融合后不用把 sigmoid 和两次乘法的中间结果分别写回显存。
        if (USE_TILE_KERNELS and gate_up.is_cuda and gate_up.dtype == torch.bfloat16
                and gate_up.is_contiguous() and hidden % 64 == 0):
            activated = _TileSwiGLU.apply(gate_up.view(-1, 2 * hidden))
            activated = activated.view(*gate_up.shape[:-1], hidden)
        else:
            z, up = gate_up.chunk(2, dim=-1)
            activated = (z * torch.sigmoid(z)) * up
        return self.down_proj(activated)

@lru_cache(maxsize=32)
def _alibi_slopes(num_heads, device, head_ids=None):
    """原版 ALiBi 的固定斜率，每个 query head 一个。所有层共享同设备的 FP32 常量。"""
    base_heads = 1 << (num_heads.bit_length() - 1)
    exponents = [-8 * i / base_heads for i in range(1, base_heads + 1)]
    # 非 2 的幂时，从两倍头数的序列中取第 1、3、5……个斜率补齐。
    exponents.extend(-4 * (2 * i + 1) / base_heads for i in range(num_heads - base_heads))
    # 先按完整 Q 头数取原版斜率。做 partial ALiBi 时只对未选中的头赋零。
    slopes = [2.0 ** e if head_ids is None or h in head_ids else 0.0
              for h, e in enumerate(exponents)]
    # 即使第一次调用是在推理时，缓存的常量也可以在以后的训练中供反向读取。
    with torch.inference_mode(False):
        return torch.tensor(slopes, dtype=torch.float32, device=device)


def scaled_dot_product_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                                 attention_mask: Optional[torch.Tensor] = None, *,
                                 output_dtype: Optional[torch.dtype] = None,
                                 alibi_slopes=None, alibi_positions=None, power_bias=None) -> torch.Tensor:
    MHA = q.new_empty(q.shape, dtype=output_dtype)
    K = q.size(1)//k.size(1)
    with_bias = alibi_slopes is not None or power_bias is not None
    if with_bias and alibi_positions is None:
        alibi_positions = torch.arange(k.size(-2), device=q.device).expand(q.size(0), -1)
    for i in range(q.size(0)):
        if with_bias:
            positions = alibi_positions[i]
            # KV cache 中 query 对应最新的一段；padding 已从有效 token 的位置计数中扣除。
            relative_position = positions[None, :] - positions[-q.size(-2):, None]
            if power_bias is not None:
                # Only causal keys survive the mask. Absolute distance is safe for future/padding rows too.
                distance = relative_position.abs()
            else:
                relative_position = relative_position.float()
        for j in range(q.size(1)):
            g = int(j/K)
            if output_dtype == torch.bfloat16:
                # RoPE 产生 FP32 的 Q/K。普通 attention 保留 FP32 分数和 softmax。
                with torch.autocast(device_type=q.device.type, enabled=False):
                    S = q[i, j].float() @ k[i, g].float().T
            else:
                S = q[i, j] @ k[i, g].T
            S = S / q.size(-1)**0.5
            if power_bias is not None:
                S = S.float() + power_bias[j, distance]
            elif alibi_slopes is not None:
                S = S.float() + alibi_slopes[j] * relative_position
            if attention_mask is not None:
                has_valid_key = attention_mask[i].any(dim=-1, keepdim=True)
                S = S.masked_fill(~attention_mask[i], float('-inf'))
                S = S.masked_fill(~has_valid_key, 0.0)

            A = torch.softmax(S, dim=-1)
            if attention_mask is not None:
                A = A.masked_fill(~has_valid_key, 0.0)
            MHA[i, j] = torch.matmul(A.to(v.dtype), v[i, g])
    return MHA

class RotaryEmbedding(nn.Module):
    def __init__(self, rope_dim: int, theta: float):
        super().__init__()
        self.rope_dim = rope_dim
        self.theta = theta
        freqs = torch.empty(rope_dim//2, dtype=torch.float32)
        for i in range(rope_dim//2):
            freqs[i] = 1.0 / (theta ** (2 * i / rope_dim))
        self.register_buffer("inv_freq", freqs, persistent=False) #register_buffer是从nn.Module继承来的方法，persistent=False指不放入state_dict()中

    @torch.no_grad()
    def forward(self, position_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        #C_pos = torch.empty(position_ids.size(0), position_ids.size(1), self.head_dim//2)
        #S_pos = torch.empty(position_ids.size(0), position_ids.size(1), self.head_dim//2)

        #for i in range(position_ids.size(0)):
        #    for t in range(position_ids.size(1)):
        #        for k in range(self.head_dim//2):
        #            C_pos[i, t, k] = torch.cos(position_ids[i, t] * self.inv_freq[k])
        #            S_pos[i, t, k] = torch.sin(position_ids[i, t] * self.inv_freq[k])
        #return C_pos, S_pos
        angles = position_ids.to(device=self.inv_freq.device, dtype=torch.float32).unsqueeze(-1) * self.inv_freq
        C_pos = torch.cos(angles)
        S_pos = torch.sin(angles)
        return C_pos, S_pos


def _is_full_attention_layer(layer_idx):
    return (layer_idx + 1) % 4 == 0


class MHA(nn.Module):
    def __init__(self, embed_dim: int, head_dim: int, rope_dim: int, num_attention_heads: int,
                 num_key_value_heads: int, layer_idx: int, *, dtype: torch.dtype = torch.float32,
                 use_alibi: bool = False, alibi_head_ids: Optional[Tuple[int, ...]] = None):
        super().__init__()
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.layer_idx = layer_idx

        if rope_dim < 0 or rope_dim > head_dim or rope_dim % 2:
            raise ValueError("rope_dim must be even and between 0 and head_dim")
        if use_alibi and rope_dim:
            raise ValueError("ALiBi requires rope_dim=0")
        self.rope_dim = rope_dim
        self.use_alibi = use_alibi
        if alibi_head_ids is not None:
            if not use_alibi:
                raise ValueError("Selecting ALiBi heads requires use_alibi=True")
            if len(set(alibi_head_ids)) != len(alibi_head_ids) or any(
                    h < 0 or h >= num_attention_heads for h in alibi_head_ids):
                raise ValueError("ALiBi head indices must be distinct and within the query-head range")
        self.alibi_head_ids = alibi_head_ids

        self.q_proj = Linear(embed_dim, head_dim * num_attention_heads, dtype=dtype)
        self.k_proj = Linear(embed_dim, head_dim * num_key_value_heads, dtype=dtype)
        self.v_proj = Linear(embed_dim, head_dim * num_key_value_heads, dtype=dtype)
        self.o_proj = Linear(head_dim * num_attention_heads, embed_dim, dtype=dtype)

        self.g_proj = Linear(embed_dim, head_dim * num_attention_heads, dtype=dtype)

        self.q_norm = RMSNorm(head_dim, dtype=dtype)
        self.k_norm = RMSNorm(head_dim, dtype=dtype)

    @property
    def alibi_slopes(self):
        if self.use_alibi:
            return _alibi_slopes(self.num_attention_heads, self.q_proj.weight.device, self.alibi_head_ids)
        return None

    def _eager_qk_norm_rope(self, qk, cos, sin):
        """普通 PyTorch 路径返回 [B, H, L, d]，供生成、KV cache 和 FA3 回退使用。"""
        q, k = qk.split((self.num_attention_heads * self.head_dim,
                         self.num_key_value_heads * self.head_dim), dim=-1)
        if self.rope_dim:
            cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)

        def normalize_and_rotate(projected, heads, norm):
            x = projected.unflatten(-1, (heads, self.head_dim)).transpose(1, 2)
            x = norm(x)
            if self.rope_dim == 0:
                return x  # NoPE 保留 Q/K RMSNorm，直接使用归一化结果。
            half = self.rope_dim // 2
            left, right = x[..., :half], x[..., half:self.rope_dim]
            return torch.cat((cos * left - sin * right, cos * right + sin * left,
                              x[..., self.rope_dim:]), dim=-1)

        return (normalize_and_rotate(q, self.num_attention_heads, self.q_norm),
                normalize_and_rotate(k, self.num_key_value_heads, self.k_norm))

    def _can_fuse_qk_rope(self, qk, cos, sin):
        if not USE_FUSED_QK_ROPE or not qk.is_cuda or qk.dtype != torch.bfloat16:
            return False
        # 融合反向用 FP32 原子加汇总 gamma 梯度。确定性模式沿用普通 PyTorch 路径。
        if torch.are_deterministic_algorithms_enabled() or torch.cuda.get_device_capability(qk.device) != (9, 0):
            return False
        if self.head_dim > 256:
            return False
        qw, kw = self.q_norm.weight, self.k_norm.weight
        supported_weight = qw.dtype == torch.bfloat16 or (
            qw.dtype == torch.float32 and torch.is_autocast_enabled("cuda")
            and torch.get_autocast_dtype("cuda") == torch.bfloat16
        )
        if not (supported_weight and kw.dtype == qw.dtype and self.q_norm.eps == self.k_norm.eps
                and qw.device == kw.device == qk.device and qw.is_contiguous() and kw.is_contiguous()
                and qw.shape == kw.shape == (self.head_dim,)):
            return False
        # QK 是 [B, L, (Hq+Hkv)*d] 视图。相邻 token 之间还隔着 V 和 gate。
        batch, length, width = qk.shape
        if not (qk.numel() > 0 and qk.stride(-1) == 1 and qk.stride(1) >= width
                and qk.stride(0) == length * qk.stride(1)):
            return False
        if self.rope_dim == 0:
            return cos is None and sin is None
        return (cos.shape == sin.shape == (batch, length, self.rope_dim // 2)
                and cos.dtype == sin.dtype == torch.float32 and cos.device == sin.device == qk.device
                and cos.is_contiguous() and sin.is_contiguous() and not (cos.requires_grad or sin.requires_grad))

    def _can_fuse_gate_epilogue(self, attention_out, gate_hat):
        if not (USE_FUSED_GATE_EPILOGUE and self.training and torch.is_grad_enabled()
                and attention_out.is_cuda and (attention_out.requires_grad or gate_hat.requires_grad)):
            return False
        weight = self.o_proj.weight
        autocast = torch.is_autocast_enabled("cuda")
        if autocast and torch.get_autocast_dtype("cuda") != torch.bfloat16:
            return False
        return (attention_out.dtype == gate_hat.dtype == torch.bfloat16
                and (weight.dtype == torch.bfloat16 or (weight.dtype == torch.float32 and autocast))
                and attention_out.device == gate_hat.device == weight.device
                and attention_out.shape == gate_hat.shape and attention_out.size(-1) == weight.size(1)
                and attention_out.numel() > 0 and attention_out.is_contiguous()
                and gate_hat.stride(-1) == 1 and weight.is_contiguous()
                and torch.cuda.get_device_capability(attention_out.device) == (9, 0))

    def forward(
        self, x: torch.Tensor, attention_mask: Optional[torch.Tensor],
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]],
        past_key_values: Optional[KVCache] = None,
        cu_seqlens: Optional[torch.Tensor] = None, max_seqlen: Optional[int] = None,
        alibi_positions: Optional[torch.Tensor] = None,
        num_real_tokens: Optional[int] = None,
        power_bias: Optional[torch.Tensor] = None, power_masks=None,
    ) -> torch.Tensor:
        # 优化 1（第一次优化）：四个投影的输入都是 x。Linear.weight 的布局是 [输出维, 输入维]，
        # 所以按 dim=0 拼权重，一次计算 x @ packed_weight.T。
        # 输出的四段依次等于原来的 q_proj(x)、k_proj(x)、v_proj(x)、g_proj(x)。
        packed_weight = torch.cat(
            (self.q_proj.weight, self.k_proj.weight, self.v_proj.weight, self.g_proj.weight),
            dim=0,
        )
        qkvg = _packed_projection(x, packed_weight)
        # 0.8B 的 Q 和 gate 各有 24 × 128 = 3072 维，K/V 各有 4 × 128 = 512 维。
        # 沿输出张量的最后一维按真实宽度拆开，随后各分支仍可独立做 QK Norm、RoPE 或门控。
        q_width = self.num_attention_heads * self.head_dim
        kv_width = self.num_key_value_heads * self.head_dim
        # 优化 5（第五轮优化）：一次切出 QK、V、gate 三个视图，梯度由同一个 split 汇合。
        qk, v_hat, gate_hat = qkvg.split((q_width + kv_width, kv_width, q_width), dim=-1)
        values = v_hat.unflatten(-1, (self.num_key_value_heads, self.head_dim))
        cos, sin = (None, None) if self.rope_dim == 0 else position_embeddings
        is_full_attention = _is_full_attention_layer(self.layer_idx)

        if cu_seqlens is not None:
            if self._can_fuse_qk_rope(qk, cos, sin):
                if __package__:
                    from .qk_rope_optimized import fused_qk_norm_rope
                else:
                    from qk_rope_optimized import fused_qk_norm_rope
                # 融合内核直接产出 FA3 所需的连续 [B*L, H, d] BF16 布局。
                q, k = fused_qk_norm_rope(qk, self.q_norm.weight, self.k_norm.weight, cos, sin,
                                          self.num_attention_heads, self.num_key_value_heads, self.q_norm.eps)
            else:
                rot_q, rot_k = self._eager_qk_norm_rope(qk, cos, sin)
                q = rot_q.transpose(1, 2).flatten(0, 1).to(torch.bfloat16)
                k = rot_k.transpose(1, 2).flatten(0, 1).to(torch.bfloat16)
            v = values.flatten(0, 1).to(torch.bfloat16)

            # SFT preserves the fixed outer shape of the projection kernels, but
            # the compact FA3 stream contains real conversations only. No query
            # or key for the trailing working-buffer padding enters attention.
            if num_real_tokens is not None:
                q, k, v = q[:num_real_tokens], k[:num_real_tokens], v[:num_real_tokens]
            window = (-1, -1) if is_full_attention else (512, 0)
            if power_bias is not None:
                if __package__:
                    from .kerple_packed import packed_power_attention
                else:
                    from kerple_packed import packed_power_attention
                if self.training and power_bias.requires_grad and "doc_ids" in power_masks:
                    if __package__:
                        from .linear_reduce import linear_reduce
                    else:
                        from linear_reduce import linear_reduce
                    out = linear_reduce(q, k, v, power_masks[window], power_bias,
                                        power_masks["doc_ids"], power_masks["doc_starts"])
                else:
                    out = packed_power_attention(q, k, v, power_masks[window], power_bias)
            elif self.use_alibi:
                if __package__:
                    from .alibi_packed import packed_alibi_attention
                else:
                    from alibi_packed import packed_alibi_attention
                out = packed_alibi_attention(q, k, v, cu_seqlens, max_seqlen, window, self.alibi_slopes)
            else:
                from flash_attn_interface import flash_attn_varlen_func
                out = flash_attn_varlen_func(
                    q, k, v,
                    cu_seqlens_q=cu_seqlens, cu_seqlens_k=cu_seqlens,
                    max_seqlen_q=max_seqlen, max_seqlen_k=max_seqlen,
                    seqused_q=None, seqused_k=None, causal=True, window_size=window,
                )

            if isinstance(out, tuple):
                out = out[0]

            if num_real_tokens is not None and num_real_tokens < x.size(0) * x.size(1):
                out = F.pad(out, (0, 0, 0, 0, 0, x.size(0) * x.size(1) - num_real_tokens))
            attention_out = out.reshape_as(gate_hat)
            if self._can_fuse_gate_epilogue(attention_out, gate_hat):
                # 优化 6（第六轮优化）：传入原始门控值，融合算子负责前向 sigmoid 和反向门控梯度。
                # 第九轮优化：训练入口仅为 o_proj 配置 FP32 梯度切片。
                return gated_output_projection(
                    attention_out, gate_hat, self.o_proj.weight,
                    direct_wgrad=getattr(self.o_proj, "direct_wgrad_target", None),
                )
            return self.o_proj(attention_gate(attention_out, gate_hat))
        Rot_Q, Rot_K = self._eager_qk_norm_rope(qk, cos, sin)
        V = values.transpose(1, 2)
        if past_key_values is not None:
            Rot_K, V = past_key_values.update(self.layer_idx, Rot_K, V,)
        if not is_full_attention:
            q_len = Rot_Q.size(-2)
            k_len = Rot_K.size(-2)

            # 每一行是一个 query 的位置，每一列是一个 key 的位置
            #k_len = 旧 token 数 + 本次新 token 数，因为 update 过
            #q_len = 本次新 token 数
            #k_len - q_len = 旧 token 数 = 第一个新 token 的位置
            q_pos = torch.arange(k_len - q_len, k_len, device=Rot_Q.device)[:, None]
            k_pos = torch.arange(k_len, device=Rot_Q.device)[None, :]

            distance = q_pos - k_pos
            window_mask = (distance >= 0) & (distance <= 512)
            attention_mask = attention_mask & window_mask

        Y = scaled_dot_product_attention(Rot_Q, Rot_K, V, attention_mask, output_dtype=self.o_proj.weight.dtype,
                                         alibi_slopes=self.alibi_slopes, alibi_positions=alibi_positions,
                                         power_bias=power_bias)
        Y_t = Y.transpose(1, 2)
        Y_hat = Y_t.reshape(Y_t.size(0), Y_t.size(1), self.num_attention_heads * self.head_dim)

        output = self.o_proj(attention_gate(Y_hat, gate_hat))

        return output

class Transformer(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.embed = Embedding(args.vocab_size, args.embed_dim, dtype=args.param_dtype)
        self.layers = torch.nn.ModuleList([Block(args, i) for i in range(args.n_layers)])
        self.norm = RMSNorm(args.embed_dim, dtype=args.param_dtype)
        # 第十一轮优化：只补输出矩阵。对 0.8B 是 32801 → 32896，输入 embedding 仍是 32801 行。
        head_rows = ((args.vocab_size + 127) // 128) * 128 if args.pad_lm_head else args.vocab_size
        if head_rows == args.vocab_size:
            self.lm_head = Linear(args.embed_dim, args.vocab_size, dtype=args.param_dtype)
        else:
            self.lm_head = PaddedLMHead(args.embed_dim, args.vocab_size, head_rows, dtype=args.param_dtype)
        self.rotary_emb = RotaryEmbedding(args.rope_dim, args.rope_theta) if args.rope_dim else None
        self.bias_mode = args.bias_mode
        self.bias_params = parameters_for(self.bias_mode, self.embed.weight.device)
        self.global_half_alibi = args.global_half_alibi
        self.global_log_slope = None
        if self.global_half_alibi:
            assert self.global_half_alibi in ("fixed", "learned")
            assert (args.rope_dim, args.n_layers, args.num_attention_heads) == (32, 6, 12)
            assert not (args.bias_mode or args.use_alibi or args.swa16 or args.rope_local_only)
            self.register_buffer("global_initial_slopes", _alibi_slopes(12, self.embed.weight.device, (0,1,2,3,4,5)), persistent=False)
            if self.global_half_alibi == "learned":
                self.global_log_slope = nn.Parameter(torch.zeros(6, device=self.embed.weight.device, dtype=torch.float32))
        self.local_pairs = PAIRS.get(self.bias_mode, 8)
        if self.bias_mode:
            assert (args.rope_dim, args.n_layers, args.num_attention_heads) == (32, 6, 12)
            assert not (args.use_alibi or args.local_linear_bias or args.swa16)
        self.swa16 = args.swa16
        self.local_linear_bias = args.local_linear_bias
        if self.swa16:
            assert args.rope_dim == 32 and not args.use_alibi and not args.rope_local_only
        if self.local_linear_bias:
            assert self.swa16
            for i,layer in enumerate(self.layers):
                layer.attn.use_alibi = not _is_full_attention_layer(i)
        self.use_alibi = args.use_alibi or self.local_linear_bias
        if args.kerple_initial_powers is None:
            if args.kerple_learnable:
                raise ValueError("Learnable KERPLE requires initial powers")
            self.kerple_powers = None
        else:
            powers = args.kerple_initial_powers
            heads = args.alibi_head_ids
            if not args.use_alibi or not heads or len(heads) != len(powers):
                raise ValueError("KERPLE requires one power for each selected ALiBi head")
            if not all(0 < p <= 2 for p in powers):
                raise ValueError("KERPLE powers must be in (0, 2]")
            self.register_buffer("_power_heads", torch.tensor(heads, dtype=torch.long), persistent=False)
            initial = torch.tensor(powers, dtype=torch.float32)
            if args.kerple_learnable:
                # One shared FP32 vector: the gradient from all six layers meets here.
                self.kerple_powers = nn.Parameter(initial)
            else:
                self.register_buffer("kerple_powers", initial, persistent=False)

    def global_bias_table(self, length):
        slopes = self.global_initial_slopes
        if self.global_log_slope is not None:
            slopes = torch.cat((slopes[:6] * self.global_log_slope.exp(), slopes[6:]))
        distance = torch.arange(length, device=slopes.device, dtype=torch.float32)
        return -slopes[:, None] * distance[None, :]

    def _power_bias(self, length):
        slopes = self.layers[0].attn.alibi_slopes
        if self.kerple_powers is None:
            if __package__:
                from .alibi_packed import linear_bias_table
            else:
                from alibi_packed import linear_bias_table
            return linear_bias_table(slopes, length)
        if __package__:
            from .kerple_packed import power_bias_table
        else:
            from kerple_packed import power_bias_table
        # The other eight query heads have zero slope, so their bias is exactly zero at all distances.
        exponents = torch.ones_like(slopes).index_copy(0, self._power_heads, self.kerple_powers.float())
        return power_bias_table(slopes, exponents, length)

    def forward(self, *, input_ids: torch.Tensor,
    attention_mask: Optional[torch.Tensor]=None,
    position_ids: Optional[torch.Tensor]=None,
    past_key_values: Optional[KVCache]=None,
    cu_seqlens: Optional[torch.Tensor] = None,
    max_seqlen: Optional[int] = None,
    last_token_only: bool = False,
    num_real_tokens: Optional[int] = None,
    ) -> torch.Tensor: # *后面的参数，调用时必须写参数名

        B, L = input_ids.shape
        if num_real_tokens is not None:
            if cu_seqlens is None or position_ids is None or not 0 < num_real_tokens <= B * L:
                raise ValueError("SFT padding requires real conversation bounds and explicit position_ids")
            if self.kerple_powers is not None:
                raise ValueError("The compact SFT attention path supports the Task 4 RoPE model")
        alibi_positions = None
        power_masks = power_bias = None

        if cu_seqlens is not None: # train/validate
            # 训练或验证：数据加载器提供了文档边界
            M = None
            if self.use_alibi or self.bias_mode or self.global_half_alibi:
                if __package__:
                    from .kerple_packed import build_power_masks
                else:
                    from kerple_packed import build_power_masks
                # One bias table and two masks per packed forward, shared by all six layers.
                # Use the packed extent so table shape stays stable when document lengths vary.
                packed_length = B * L if num_real_tokens is None else num_real_tokens
                windows = ((-1,-1),) if self.global_half_alibi else (((512, 0),) if (self.local_linear_bias or self.bias_mode) else ((-1, -1), (512, 0)))
                power_masks = build_power_masks(cu_seqlens, packed_length, windows=windows)
                if self.global_half_alibi:
                    token_ids = torch.arange(packed_length, device=input_ids.device)
                    doc_ids = torch.bucketize(token_ids, cu_seqlens[1:], right=True, out_int32=True)
                    power_masks["doc_ids"] = doc_ids
                    power_masks["doc_starts"] = cu_seqlens[doc_ids.long()].contiguous()
                    power_bias = self.global_bias_table(packed_length)
                elif not self.bias_mode:
                    power_bias = self._power_bias(packed_length)
            if self.rotary_emb is not None and position_ids is None:
                lengths = cu_seqlens.diff().long()
                starts = cu_seqlens[:-1].long().repeat_interleave(lengths)
                positions = torch.arange(B * L, device=input_ids.device)
                position_ids = (positions - starts).reshape(B, L)

        else: # generate

            past_len = 0
            if past_key_values is not None:
                past_len = past_key_values.get_seq_length()

            total_len = past_len + L
            if self.global_half_alibi:
                power_bias = self.global_bias_table(total_len)
            elif self.kerple_powers is not None:
                power_bias = self._power_bias(total_len)

            if attention_mask is None:
                attention_mask = torch.ones(B, total_len, device=input_ids.device, dtype=torch.bool)
            else:
                attention_mask = attention_mask.to(device=input_ids.device, dtype=torch.bool)
            if self.use_alibi:
                alibi_positions = attention_mask.long().cumsum(dim=-1) - 1
            if self.rotary_emb is not None and position_ids is None:
                # 按有效 token 计数。缓存前缀参与计数，padding 的位置编号为 0。
                positions = attention_mask.long().cumsum(dim=-1) - 1
                position_ids = positions.masked_fill(~attention_mask, 0)[:, past_len:total_len]

            query_index = torch.arange(past_len, total_len, device=input_ids.device)  # (L,)

            # 所有 key 在完整序列中的列位置
            key_index = torch.arange(total_len, device=input_ids.device)  # (total_len,)

            causal = (query_index.unsqueeze(1) >= key_index.unsqueeze(0))  # (L, total_len)

            query_valid = attention_mask[:, past_len:total_len]

            M = (query_valid.unsqueeze(2)       # (B, L, 1)
                & attention_mask.unsqueeze(1)     # (B, 1, total_len)
                & causal.unsqueeze(0)   # (1, L, total_len)
            )                           # (B, L, L)

        E_pos = self.rotary_emb(position_ids) if self.rotary_emb is not None else None
        local_pos = E_pos
        if self.swa16 or (self.bias_mode and self.local_pairs < 16):
            c,s = E_pos
            n = self.local_pairs
            local_pos = (torch.cat((c[..., :n], torch.ones_like(c[..., n:])), -1),
                         torch.cat((s[..., :n], torch.zeros_like(s[..., n:])), -1))
        if self.bias_mode:
            size = packed_length if cu_seqlens is not None else total_len
            table_iter = iter(tables(self.bias_mode, self.bias_params,
                                     _alibi_slopes(12, input_ids.device), size))
        X = self.embed(input_ids)
        for i in range(self.layers.__len__()):
            global_layer = _is_full_attention_layer(i)
            use_bias = global_layer if self.global_half_alibi else not ((self.local_linear_bias or self.bias_mode) and global_layer)
            if self.bias_mode:
                power_bias = next(table_iter) if use_bias else None
            X = self.layers[i](X,
                               attention_mask=M,
                               position_embeddings=E_pos if global_layer else local_pos,
                               past_key_values=past_key_values,
                               cu_seqlens=cu_seqlens,
                               max_seqlen=max_seqlen,
                               num_real_tokens=num_real_tokens,
                               alibi_positions=alibi_positions,
                               power_bias=power_bias if use_bias else None,
                               power_masks=power_masks if use_bias else None,
            )
        # 末尾单 token 检索题只需要一个预测；预训练和常规验证仍输出每个位置。
        if last_token_only:
            X = X[:, -1:]
        return self.lm_head(self.norm(X))

    @torch.inference_mode()
    def generate(self, *,
                input_ids: torch.Tensor,
                attention_mask: torch.Tensor,
                max_new_tokens: int=-1,
                temperature: float=1.0,
                top_k: int=0,
                eos_token_id: Optional[int]=None) -> Iterator[torch.Tensor]:
        generated = 0
        B = input_ids.size(0)
        attention_mask = attention_mask.to(device=input_ids.device, dtype=torch.bool)
        finished = torch.zeros(B, dtype=torch.bool, device=input_ids.device)

        past_key_values = KVCache()
        current_input_ids = input_ids

        while(max_new_tokens == -1 or generated < max_new_tokens):
            logits = self(input_ids=current_input_ids, attention_mask=attention_mask, past_key_values=past_key_values,) # (B, L, vocab_size)
            s = logits[:, -1, :] # (B, vocab_size)
            if top_k == 0:
                probs = torch.softmax(s / temperature, dim=-1)
                next_tokens = torch.multinomial(probs, num_samples=1)#按照概率随机给一个下标
                next_tokens = next_tokens.squeeze(-1)
            else:
                top_k = min(top_k, s.size(-1))
                top_k_values, top_k_indices = torch.topk(s, k=top_k, dim=-1)
                probs = torch.softmax(top_k_values / temperature, dim=-1)
                next_tokens = torch.multinomial(probs, num_samples=1)
                next_tokens = top_k_indices.gather(-1, next_tokens).squeeze(-1)
                #gather函数：根据每一行抽到的位置，从这一行的候选列表中取出真正的 token ID
            if eos_token_id is not None:
                finished |= (next_tokens == eos_token_id)
                for i in range(B):
                    if finished[i]:
                        next_tokens[i] = eos_token_id

            if eos_token_id is not None:
                if (next_tokens == eos_token_id).all():
                    break

            yield next_tokens

            current_input_ids = next_tokens.unsqueeze(-1)
            attention_mask = torch.cat([attention_mask, attention_mask.new_ones((B, 1))], dim=-1)

            generated += 1






class Block(nn.Module):
    def __init__(self, args: ModelArgs, layer_idx: int):
        super().__init__()
        # The full-attention layer retains its document-wide causal mask when its rotation is disabled.
        rope_dim = 0 if args.rope_local_only and _is_full_attention_layer(layer_idx) else args.rope_dim
        self.attn = MHA(args.embed_dim, args.head_dim, rope_dim, args.num_attention_heads,
                        args.num_key_value_heads, layer_idx, dtype=args.param_dtype,
                        use_alibi=args.use_alibi, alibi_head_ids=args.alibi_head_ids)
        self.mlp = MLP(args.embed_dim, args.inter_dim, dtype=args.param_dtype)
        self.attn_norm = RMSNorm(args.embed_dim, dtype=args.param_dtype)
        self.mlp_norm = RMSNorm(args.embed_dim, dtype=args.param_dtype)

    def forward(self, x: torch.Tensor, **attention_kwargs) -> torch.Tensor:
        x_prime = x + self.attn(self.attn_norm(x), **attention_kwargs)
        x_double_prime = x_prime + self.mlp(self.mlp_norm(x_prime))
        return x_double_prime
