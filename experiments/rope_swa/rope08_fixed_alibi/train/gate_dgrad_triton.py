"""注意力门控：第十三轮的前向与第六轮的反向 GEMM epilogue。"""

import torch
import triton
import triton.language as tl


@triton.jit
def _gate_forward_kernel(U, H, P, S, N: tl.constexpr, H_ROW: tl.constexpr,
                         SAVE_GATE: tl.constexpr, BLOCK: tl.constexpr):
    # 每个 program 处理一个 token 的一段列。H 可直接指向 QKVG 输出的最后一段。
    pid = tl.program_id(0)
    tiles_per_row = tl.cdiv(N, BLOCK)
    row = (pid // tiles_per_row).to(tl.int64)
    col = (pid % tiles_per_row) * BLOCK + tl.arange(0, BLOCK)
    valid = col < N
    pos = row * N + col
    u = tl.load(U + pos, valid, other=0).to(tl.float32)
    h = tl.load(H + row * H_ROW + col, valid, other=0).to(tl.float32)
    # eager 的 sigmoid 先舍入 BF16，再与 U 相乘。导数沿用同一个舍入后的 S。
    s = tl.sigmoid(h).to(tl.bfloat16)
    tl.store(P + pos, u * s.to(tl.float32), valid)
    if SAVE_GATE:
        tl.store(S + pos, s, valid)


def gate_forward(attention, gate_hat, *, save_gate):
    """第十三轮优化：一次读取 U/H，写出 P，仅在反向会用到时额外写出 S。"""
    rows, width = attention.shape
    product = torch.empty_like(attention)
    s = torch.empty_like(attention) if save_gate else None
    block = min(1024, triton.next_power_of_2(width))
    grid = (rows * triton.cdiv(width, block),)
    with torch.cuda.device_of(attention):
        _gate_forward_kernel[grid](attention, gate_hat, product, s if save_gate else product,
                                  width, gate_hat.stride(0), save_gate, block, num_warps=4)
    return product, s


@triton.jit
def _gate_dgrad_kernel(
    DY, W, U, S, DU, DH,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    SY0: tl.constexpr, SY1: tl.constexpr,
    WRITE_U: tl.constexpr, WRITE_H: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GROUP_M: tl.constexpr,
):
    # 每个 program 负责 Z = dY @ W 的一个 [BM, BN] 块。
    # M 是本卡 microbatch 的 token 数，N 是注意力输出宽度，K 是模型宽度。
    # 按 token 块分组调度，让邻近 program 有机会复用二级缓存中的 W。
    pid = tl.program_id(0)
    num_m = tl.cdiv(M, BM)
    num_n = tl.cdiv(N, BN)
    group_size = GROUP_M * num_n
    first_m = (pid // group_size) * GROUP_M
    group_m = tl.minimum(num_m - first_m, GROUP_M)
    in_group = pid % group_size
    block_m = first_m + in_group % group_m
    block_n = in_group // group_m
    m = block_m * BM + tl.arange(0, BM)
    n = block_n * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)

    dy_ptrs = DY + m[:, None] * SY0 + k[None, :] * SY1
    w_ptrs = W + k[:, None] * N + n[None, :]
    acc = tl.full((BM, BN), 0, tl.float32)
    for tile in range(tl.cdiv(K, BK)):
        # 整除时省掉边界判断；末块不足时把无效位置补零。
        if M % BM == 0 and K % BK == 0:
            dy = tl.load(dy_ptrs)
        else:
            dy = tl.load(dy_ptrs, (m[:, None] < M) & (tile * BK + k[None, :] < K), other=0)
        if K % BK == 0 and N % BN == 0:
            w = tl.load(w_ptrs)
        else:
            w = tl.load(w_ptrs, (tile * BK + k[:, None] < K) & (n[None, :] < N), other=0)
        acc = tl.dot(dy, w, acc)
        dy_ptrs += BK * SY1
        w_ptrs += BK * N

    # 这里就是 GEMM 的 epilogue。Z 的块留在片上，两个分支直接写各自的最终梯度。
    # 第五轮中，GEMM 给出的 Z 和逐元素算子的输出都是 BF16。显式保留这些舍入点，
    # 其中 sigmoid_backward 按课程 PyTorch CUDA 的次序计算 (dS * (1 - S)) * S。
    z = acc.to(tl.bfloat16).to(tl.float32)
    offset = m[:, None] * N + n[None, :]
    valid = (m[:, None] < M) & (n[None, :] < N)
    s = tl.load(S + offset, valid, other=0).to(tl.float32)
    if WRITE_U:
        tl.store(DU + offset, z * s, valid)
    if WRITE_H:
        u = tl.load(U + offset, valid, other=0).to(tl.float32)
        ds = (z * u).to(tl.bfloat16).to(tl.float32)
        one_minus_s = (1.0 - s).to(tl.bfloat16).to(tl.float32)
        partial = (ds * one_minus_s).to(tl.bfloat16).to(tl.float32)
        tl.store(DH + offset, partial * s, valid)


def gate_activation_grads(grad_output, weight, attention, s, need_u, need_h):
    m, k = grad_output.shape
    n = weight.size(1)
    grad_u = torch.empty_like(s) if need_u else None
    grad_h = torch.empty_like(s) if need_h else None
    bm, bn, bk = 128, 128, 64
    grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn),)
    # 未请求的分支在编译时删去。传 s 作占位指针，该分支不读写它。
    with torch.cuda.device_of(grad_output):
        _gate_dgrad_kernel[grid](
            grad_output, weight, attention if need_h else s, s,
            grad_u if need_u else s, grad_h if need_h else s,
            m, n, k, grad_output.stride(0), grad_output.stride(1),
            need_u, need_h, bm, bn, bk, 8, num_warps=8, num_stages=3,
        )
    return grad_u, grad_h
