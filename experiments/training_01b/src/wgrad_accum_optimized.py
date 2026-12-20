"""第九轮优化：用一次混合精度 GEMM 把 o_proj 的权重梯度直接累加到 FP32 main_grad。"""

import torch


@torch.no_grad()
def accumulate_weight_grad_(main_grad, grad_output, projected_input):
    """计算 main_grad[K, N] += grad_output[T, K].T @ projected_input[T, N]。"""
    if grad_output.ndim != 2 or projected_input.ndim != 2:
        raise ValueError("expected two matrices with the tokens on dimension 0")
    if (grad_output.size(0) != projected_input.size(0)
            or main_grad.shape != (grad_output.size(1), projected_input.size(1))):
        raise ValueError("o_proj main_grad shape must match grad_output.T @ projected_input")
    if not (main_grad.is_cuda and grad_output.device == projected_input.device == main_grad.device):
        raise ValueError("all operands must be on the same CUDA device")
    if (main_grad.dtype != torch.float32 or not main_grad.is_contiguous()
            or grad_output.dtype != torch.bfloat16 or projected_input.dtype != torch.bfloat16):
        raise ValueError("expected BF16 inputs and a contiguous FP32 main_grad slice")

    # 第八轮分配的切片既是输入 C，也是输出 D。beta=1 会保留前几个 microbatch
    # 的梯度。课程 PyTorch 的 CUDA addmm 可用 BF16 乘数直接写 FP32 结果。
    # 显式 out 指定原切片；普通矩阵乘法会先生成整张 dW，这里省掉那次写出与回读。
    return torch.addmm(main_grad, grad_output.T, projected_input,
                       out_dtype=torch.float32, beta=1, out=main_grad)
