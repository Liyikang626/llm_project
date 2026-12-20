"""优化 5(第五轮优化): 融合 packed Q/K 的拆分、逐 head RMSNorm 和 partial RoPE。"""

import torch
import triton
import triton.language as tl


@triton.jit
def _rope_lanes(values, COS, SIN, token, lane, valid, HALF: tl.constexpr,
                ROWS: tl.constexpr, WIDTH: tl.constexpr):
    # 第 i 维与第 i + HALF 维配对；末尾未旋转的维度使用 cos=1、sin=0。
    coord = tl.where(lane < HALF, lane, lane - HALF)
    offsets = token[:, None] * HALF + coord[None, :]
    rotate = valid[:, None] & (lane[None, :] < 2 * HALF)
    cosine = tl.load(COS + offsets, mask=rotate, other=1.)
    sine = tl.load(SIN + offsets, mask=rotate, other=0.)
    partner = tl.where(lane < HALF, lane + HALF,
                       tl.where(lane < 2 * HALF, lane - HALF, lane))
    paired = tl.gather(values, tl.broadcast_to(partner[None, :], (ROWS, WIDTH)), 1)
    signed_sine = tl.where(lane[None, :] < HALF, -sine, sine)
    return values * cosine, paired * signed_sine


@triton.jit
def _qk_forward(X, WQ, WK, COS, SIN, Q, K, RSTD,
                T: tl.constexpr, HQ: tl.constexpr, HK: tl.constexpr, D: tl.constexpr,
                HALF: tl.constexpr, SX: tl.constexpr, EPS: tl.constexpr,
                BF16_WEIGHT: tl.constexpr, ROWS: tl.constexpr, WIDTH: tl.constexpr):
    token = (tl.program_id(0) * ROWS + tl.arange(0, ROWS)).to(tl.int64)
    head = tl.program_id(1)
    lane = tl.arange(0, WIDTH)
    valid = token < T
    mask = valid[:, None] & (lane[None, :] < D)
    # SX 是整份 QKVG 的实际 token 步幅。head 在 Q 段之后自然指向 K 段。
    x = tl.load(X + token[:, None] * SX + head * D + lane[None, :], mask=mask, other=0.).to(tl.float32)
    if head < HQ:
        w = tl.load(WQ + lane, mask=lane < D, other=0.).to(tl.float32)
        out = Q + (token * HQ + head) * D
    else:
        w = tl.load(WK + lane, mask=lane < D, other=0.).to(tl.float32)
        out = K + (token * HK + head - HQ) * D
    rstd = tl.rsqrt(tl.sum(x * x, axis=1) / D + EPS)
    z = (x * rstd[:, None]) * w[None, :]
    if BF16_WEIGHT:
        # 第四轮的 RMSNorm 先返回 BF16，RoPE 再用 FP32 的 sin/cos。
        z = z.to(tl.bfloat16).to(tl.float32)
    if HALF > 0:
        same, cross = _rope_lanes(z, COS, SIN, token, lane, valid, HALF, ROWS, WIDTH)
        z = same + cross
    tl.store(out[:, None] + lane[None, :], z, mask=mask)
    tl.store(RSTD + token * (HQ + HK) + head, rstd, mask=valid)


@triton.jit
def _qk_backward(X, WQ, WK, COS, SIN, RSTD, DQ, DK, DX, DW,
                 T: tl.constexpr, HQ: tl.constexpr, HK: tl.constexpr, D: tl.constexpr,
                 HALF: tl.constexpr, SX: tl.constexpr, SQ0: tl.constexpr, SQ1: tl.constexpr,
                 SQ2: tl.constexpr, SK0: tl.constexpr, SK1: tl.constexpr, SK2: tl.constexpr,
                 BF16_WEIGHT: tl.constexpr, ROWS: tl.constexpr, WIDTH: tl.constexpr):
    group = tl.program_id(1)  # 0 为 Q，1 为 K。两组有各自的共享 RMSNorm 权重。
    lane = tl.arange(0, WIDTH)
    if group == 0:
        heads, first = HQ, 0
        dy_ptr, s0, s1, s2 = DQ, SQ0, SQ1, SQ2
        w = tl.load(WQ + lane, mask=lane < D, other=0.).to(tl.float32)
    else:
        heads, first = HK, HQ
        dy_ptr, s0, s1, s2 = DK, SK0, SK1, SK2
        w = tl.load(WK + lane, mask=lane < D, other=0.).to(tl.float32)

    # 少量常驻程序轮流处理多组 token/head，在寄存器中累积 dγ。
    # 每个程序最后只对 D 个 FP32 数做一次原子加，避免为每行写出一整份 dγ。
    dw = tl.full((WIDTH,), 0, tl.float32)
    for start in range(tl.program_id(0) * ROWS, T * heads, tl.num_programs(0) * ROWS):
        row = start + tl.arange(0, ROWS)
        token = (row // heads).to(tl.int64)
        head = row % heads
        valid = row < T * heads
        mask = valid[:, None] & (lane[None, :] < D)
        col = (head + first)[:, None] * D + lane[None, :]
        x = tl.load(X + token[:, None] * SX + col, mask=mask, other=0.).to(tl.float32)
        rstd = tl.load(RSTD + token * (HQ + HK) + head + first, mask=valid, other=0.)
        dy = tl.load(dy_ptr + (token * s0 + head * s1)[:, None] + lane[None, :] * s2,
                     mask=mask, other=0.).to(tl.float32)

        # 反向乘旋转矩阵的转置，交叉项符号和前向相反。随后直接算 RMSNorm 导数。
        if HALF > 0:
            same, cross = _rope_lanes(dy, COS, SIN, token, lane, valid, HALF, ROWS, WIDTH)
            if BF16_WEIGHT:
                same = same.to(tl.bfloat16).to(tl.float32)
                cross = cross.to(tl.bfloat16).to(tl.float32)
                dz = (same - cross).to(tl.bfloat16).to(tl.float32)
            else:
                dz = same - cross
        else:
            dz = dy  # NoPE 只需 RMSNorm 反向；编译出的内核不会读取 cos/sin。
        xhat = x * rstd[:, None]
        dw += tl.sum(dz * xhat, axis=0)
        u = dz * w[None, :]
        projection = tl.sum(u * xhat, axis=1) / D
        if BF16_WEIGHT:
            dx = rstd[:, None] * (u - xhat * projection[:, None])
        else:
            # 原 FP32 权重路径中，分子与平方和两条支路分别回到 BF16 输入。
            direct = (rstd[:, None] * u).to(tl.bfloat16).to(tl.float32)
            via_norm = (-rstd[:, None] * xhat * projection[:, None]).to(tl.bfloat16).to(tl.float32)
            dx = direct + via_norm
        # DX 是紧凑的 QK 前缀。上游一次 split 的反向会把它与 dV、dGate 拼齐。
        tl.store(DX + token[:, None] * ((HQ + HK) * D) + col, dx, mask=mask)
    tl.atomic_add(DW + group * D + lane, dw, mask=lane < D, sem="relaxed")


def _num_sms(device):
    return torch.cuda.get_device_properties(device).multi_processor_count


class _FusedQKRope(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, wq, wk, cos, sin, hq, hk, eps, half):
        tokens, dim = x.size(0), wq.numel()
        q = x.new_empty((tokens, hq, dim))
        k = x.new_empty((tokens, hk, dim))
        rstd = x.new_empty((tokens, hq + hk), dtype=torch.float32)
        rows = 8
        with torch.cuda.device_of(x):
            _qk_forward[(triton.cdiv(tokens, rows), hq + hk)](
                x, wq, wk, cos, sin, q, k, rstd, tokens, hq, hk, dim, half,
                x.stride(0), eps, wq.dtype == torch.bfloat16, rows,
                triton.next_power_of_2(dim), num_warps=4, enable_fp_fusion=False)
        ctx.save_for_backward(x, wq, wk, cos, sin, rstd)
        ctx.heads = hq, hk
        ctx.half = half
        return q, k

    @staticmethod
    def backward(ctx, dq, dk):
        x, wq, wk, cos, sin, rstd = ctx.saved_tensors
        hq, hk = ctx.heads
        tokens, dim = x.size(0), wq.numel()
        dx = x.new_empty(x.shape)
        dw = x.new_zeros((2, dim), dtype=torch.float32)
        rows = 16
        with torch.cuda.device_of(x):
            programs = min(4 * _num_sms(x.device), triton.cdiv(tokens * max(hq, hk), rows))
            _qk_backward[(programs, 2)](
                x, wq, wk, cos, sin, rstd, dq, dk, dx, dw, tokens, hq, hk, dim, ctx.half,
                x.stride(0), *dq.stride(), *dk.stride(), wq.dtype == torch.bfloat16,
                rows, triton.next_power_of_2(dim), num_warps=4, enable_fp_fusion=False)
        dwq, dwk = dw.to(wq.dtype).unbind()
        return dx, dwq, dwk, None, None, None, None, None, None


def fused_qk_norm_rope(qk, q_weight, k_weight, cos, sin, num_q_heads, num_kv_heads, eps):
    """第五轮优化。从 [B,L,Q宽+K宽] 视图直接生成 FA3 所需的两个 [B*L,H,d] 张量。"""
    batch, length, width = qk.shape
    dim = q_weight.numel()
    if not (batch * length > 0 and num_q_heads > 0 and num_kv_heads > 0
            and width == (num_q_heads + num_kv_heads) * dim and 0 < dim <= 256
            and qk.dtype == torch.bfloat16 and qk.stride(-1) == 1
            and q_weight.shape == k_weight.shape == (dim,)
            and q_weight.dtype == k_weight.dtype and q_weight.dtype in (torch.float32, torch.bfloat16)
            and qk.device == q_weight.device == k_weight.device):
        raise ValueError("Invalid Q/K layout, RoPE tables or weights for fused_qk_norm_rope")
    if cos is None and sin is None:
        # NoPE 的 HALF=0 分支在编译时消除旋转运算。复用已有的有效设备地址；
        # 内核不会访问这两个占位指针，也不需要分配空的 CUDA 张量。
        half = 0
        cos_ptr, sin_ptr = q_weight, k_weight
    else:
        if cos is None or sin is None or cos.ndim != 3:
            raise ValueError("RoPE requires both cos and sin with shape [batch, length, half]")
        half = cos.size(-1)
        if not (0 < 2 * half <= dim and cos.shape == sin.shape == (batch, length, half)
                and cos.dtype == sin.dtype == torch.float32 and cos.device == sin.device == qk.device
                and not (cos.requires_grad or sin.requires_grad)):
            raise ValueError("Invalid RoPE tables for fused_qk_norm_rope")
        cos_ptr, sin_ptr = cos.reshape(-1, half).contiguous(), sin.reshape(-1, half).contiguous()
    return _FusedQKRope.apply(
        qk.view(batch * length, width), q_weight.contiguous(), k_weight.contiguous(),
        cos_ptr, sin_ptr, num_q_heads, num_kv_heads, eps, half)
