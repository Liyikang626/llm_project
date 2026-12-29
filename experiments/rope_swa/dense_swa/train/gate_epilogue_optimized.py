"""注意力输出投影：第六轮反向 epilogue、第九轮直接累加权重梯度、第十三轮门控前向。"""

import os
import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable

if __package__:
    from . import wgrad_accum_optimized
else:
    import wgrad_accum_optimized


USE_FUSED_GATE_FORWARD = os.environ.get("TASK4_FUSED_GATE_FORWARD", "1") == "1"


def _can_fuse_gate_forward(attention, gate_hat):
    if not (USE_FUSED_GATE_FORWARD and attention.is_cuda and attention.device == gate_hat.device
            and attention.dtype == gate_hat.dtype == torch.bfloat16 and attention.is_contiguous()
            and attention.ndim in (2, 3) and attention.shape == gate_hat.shape
            and attention.numel() > 0 and gate_hat.stride(-1) == 1):
        return False
    # 只折叠能直接当成 [tokens, width] 的视图，避免为非标准布局额外拷贝整块 gate。
    if gate_hat.ndim == 3 and gate_hat.size(0) > 1 and gate_hat.size(1) > 1:
        if gate_hat.stride(0) != gate_hat.size(1) * gate_hat.stride(1):
            return False
    return torch.cuda.get_device_capability(attention.device) == (9, 0)


def _fused_gate_forward(u, h, *, save_gate):
    # 延迟加载 Triton，以便 CPU 或其它设备继续使用 PyTorch 的门控。
    if __package__:
        from .gate_dgrad_triton import gate_forward
    else:
        from gate_dgrad_triton import gate_forward
    return gate_forward(u, h, save_gate=save_gate)


class _AttentionGate(torch.autograd.Function):
    """关闭第六轮时，第十三轮的前向仍能单独使用，保留原有的逐元素一阶梯度。"""

    @staticmethod
    def forward(ctx, u, h):
        p, s = _fused_gate_forward(u, h, save_gate=True)
        ctx.save_for_backward(u if ctx.needs_input_grad[1] else None, s)
        return p

    @staticmethod
    @once_differentiable
    def backward(ctx, dp):
        u, s = ctx.saved_tensors
        du = dp * s if ctx.needs_input_grad[0] else None
        dh = torch.ops.aten.sigmoid_backward.default(dp * u, s) if ctx.needs_input_grad[1] else None
        return du, dh


def attention_gate(attention, gate_hat):
    """第十三轮优化：普通输出投影路径和验证均可用独立的融合门控。"""
    if not _can_fuse_gate_forward(attention, gate_hat):
        return attention * torch.sigmoid(gate_hat)
    width = attention.size(-1)
    u = attention.view(-1, width)
    h = gate_hat.view(-1, width)
    if torch.is_grad_enabled() and (u.requires_grad or h.requires_grad):
        p = _AttentionGate.apply(u, h)
    else:
        p, _ = _fused_gate_forward(u, h, save_gate=False)
    return p.view_as(attention)


class _GatedOutputProjection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, attention, gate_hat, weight, direct_wgrad):
        # U=attention, H=gate_hat, S=sigmoid(H), P=U*S, Y=P@W.T。
        # H 可以是打包 QKVG 后切出的视图；sigmoid 直接读它，只保留反向用到的张量。
        need_u, need_h, need_w, _ = ctx.needs_input_grad
        if _can_fuse_gate_forward(attention, gate_hat):
            p, s = _fused_gate_forward(attention, gate_hat, save_gate=need_u or need_h)
        else:
            s = torch.sigmoid(gate_hat).contiguous()
            p = attention * s
        ctx.direct_wgrad = direct_wgrad
        ctx.save_for_backward(
            attention if need_h else None,
            s if need_u or need_h else None,
            weight if need_u or need_h else None,
            p if need_w else None,
        )
        return F.linear(p, weight)

    @staticmethod
    def backward(ctx, grad_output):
        attention, s, weight, p = ctx.saved_tensors
        need_u, need_h, need_w, _ = ctx.needs_input_grad
        grad_u = grad_h = grad_w = None
        if need_u or need_h:
            if __package__:
                from .gate_dgrad_triton import gate_activation_grads
            else:
                from gate_dgrad_triton import gate_activation_grads
            grad_u, grad_h = gate_activation_grads(grad_output, weight, attention, s, need_u, need_h)
        if need_w:
            target = ctx.direct_wgrad
            if target is not None and target.active:
                # 第九轮优化：C 同时作为 GEMM 的输入和输出。BF16 的 dY、P 相乘，
                # 以 FP32 累加到第八轮的切片 C。这里已经写好本 microbatch 的贡献，
                # 因此对权重返回 None；保留原图中的参数边，让 DDP 按时启动归约。
                wgrad_accum_optimized.accumulate_weight_grad_(target.destination(), grad_output, p)
            else:
                grad_w = torch.mm(grad_output.T, p)
        return grad_u, grad_h, grad_w, None


def gated_output_projection(attention, gate_hat, weight, *, direct_wgrad=None):
    """H100 训练路径，输入 [B, L, N]，输出 [B, L, K]。调用方负责快路径选择。"""
    n = weight.size(1)
    # 在自定义 Function 外做形状变换和精度转换，以便梯度流回打包视图及原始权重。
    u = attention.reshape(-1, n).contiguous()
    h = gate_hat.reshape(-1, n)
    w = weight.to(torch.bfloat16).contiguous()
    output = _GatedOutputProjection.apply(u, h, w, direct_wgrad)
    return output.reshape(*attention.shape[:-1], weight.size(0))
