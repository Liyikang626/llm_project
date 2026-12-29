"""第十三轮优化：在 H100 上按词表分块计算交叉熵，保留 FP32 归约和有效 token 的 loss sum。"""

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


if triton is not None:
    @triton.jit
    def _chunk_stats(X, PARTIAL, ROW_STRIDE: tl.constexpr, V: tl.constexpr,
                     CHUNKS: tl.constexpr, BLOCK: tl.constexpr):
        # 每个程序只读一行的一段；X 可以是从物理词表截出的视图，ROW_STRIDE 可以大于 V。
        tile = tl.program_id(0).to(tl.int64)
        row, chunk = tile // CHUNKS, tile % CHUNKS
        col = chunk * BLOCK + tl.arange(0, BLOCK)
        x = tl.load(X + row * ROW_STRIDE + col, mask=col < V, other=-float("inf")).to(tl.float32)
        maximum = tl.max(x, axis=0)
        # 如果这一块全部是 -inf，它对包含其他有限值的行贡献 0。
        shift = tl.where(maximum == -float("inf"), 0., maximum)
        exp_sum = tl.sum(tl.exp(x - shift), axis=0)
        tl.store(PARTIAL + 2 * tile, maximum)
        tl.store(PARTIAL + 2 * tile + 1, exp_sum)

    @triton.jit
    def _finish_rows(X, TARGET, PARTIAL, STATS, LOSSES, LABELS_OK, ROWS,
                     ROW_STRIDE: tl.constexpr, TARGET_STRIDE: tl.constexpr, V: tl.constexpr,
                     CHUNKS: tl.constexpr, CHUNK_BLOCK: tl.constexpr, ROW_BLOCK: tl.constexpr):
        row = tl.program_id(0).to(tl.int64) * ROW_BLOCK + tl.arange(0, ROW_BLOCK)
        chunk = tl.arange(0, CHUNK_BLOCK)
        tile = row[:, None] * CHUNKS + chunk[None, :]
        mask = (row[:, None] < ROWS) & (chunk[None, :] < CHUNKS)
        maxima = tl.load(PARTIAL + 2 * tile, mask=mask, other=-float("inf"))
        sums = tl.load(PARTIAL + 2 * tile + 1, mask=mask, other=0.)
        maximum = tl.max(maxima, axis=1)
        denominator = tl.sum(sums * tl.exp(maxima - maximum[:, None]), axis=1)

        target = tl.load(TARGET + row * TARGET_STRIDE, mask=row < ROWS, other=-100)
        valid = (target >= 0) & (target < V)
        if tl.sum(((target != -100) & ~valid).to(tl.int32), axis=0) > 0:
            tl.atomic_xchg(LABELS_OK, 0)
        # 使用安全列号构造地址；错误的标签通过 GPU 上的检查报告，绝不越界读取。
        target_col = tl.where(valid, target, 0)
        z = tl.load(X + row * ROW_STRIDE + target_col, mask=(row < ROWS) & valid,
                    other=0.).to(tl.float32)
        # 先做 maximum-z，再加 log(denominator)；大常数偏移不会吞掉这个小差值。
        loss = tl.where(valid, (maximum - z) + tl.log(denominator), 0.)
        tl.store(LOSSES + row, loss, mask=row < ROWS)
        tl.store(STATS + 2 * row, maximum, mask=row < ROWS)
        tl.store(STATS + 2 * row + 1, 1. / denominator, mask=row < ROWS)

    @triton.jit
    def _backward_chunks(X, TARGET, STATS, UPSTREAM, DX, ROW_STRIDE: tl.constexpr,
                         TARGET_STRIDE: tl.constexpr, V: tl.constexpr,
                         CHUNKS: tl.constexpr, BLOCK: tl.constexpr):
        tile = tl.program_id(0).to(tl.int64)
        row, chunk = tile // CHUNKS, tile % CHUNKS
        col = chunk * BLOCK + tl.arange(0, BLOCK)
        x = tl.load(X + row * ROW_STRIDE + col, mask=col < V, other=0.).to(tl.float32)
        target = tl.load(TARGET + row * TARGET_STRIDE)
        maximum = tl.load(STATS + 2 * row)
        inv_sum = tl.load(STATS + 2 * row + 1)
        scale = tl.load(UPSTREAM)
        # 在同一 kernel 中重建 softmax、减 one-hot、乘上游梯度，忽略的行直接输出 0。
        probability = tl.exp(x - maximum) * inv_sum
        grad = tl.where(target == -100, 0., (probability - (col == target).to(tl.float32)) * scale)
        tl.store(DX + row * V + col, grad, mask=col < V)


class _FusedCrossEntropySum(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, targets):
        rows, vocab = logits.shape
        block = 4096
        chunks = triton.cdiv(vocab, block)
        partial = logits.new_empty((rows, chunks, 2), dtype=torch.float32)
        stats = logits.new_empty((rows, 2), dtype=torch.float32)
        losses = logits.new_empty((rows,), dtype=torch.float32)
        labels_ok = logits.new_ones((), dtype=torch.int32)
        with torch.cuda.device(logits.device):
            _chunk_stats[(rows * chunks,)](
                logits, partial, logits.stride(0), vocab, chunks, block, num_warps=4,
            )
            _finish_rows[(triton.cdiv(rows, 8),)](
                logits, targets, partial, stats, losses, labels_ok, rows,
                logits.stride(0), targets.stride(0), vocab, chunks,
                triton.next_power_of_2(chunks), 8, num_warps=4,
            )
        torch._assert_async(labels_ok, "target must be -100 or a valid vocabulary index")
        ctx.save_for_backward(logits, targets, stats)
        ctx.block = block
        return losses.sum()

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_output):
        logits, targets, stats = ctx.saved_tensors
        rows, vocab = logits.shape
        chunks = triton.cdiv(vocab, ctx.block)
        # 返回逻辑词表的梯度；第十一轮输出切片的 backward 会为额外物理列补零。
        grad = logits.new_empty((rows, vocab))
        with torch.cuda.device(logits.device):
            _backward_chunks[(rows * chunks,)](
                logits, targets, stats, grad_output, grad, logits.stride(0),
                targets.stride(0), vocab, chunks, ctx.block, num_warps=4,
            )
        return grad, None


def cross_entropy_sum(logits, targets, *, fused=True):
    """对 [..., vocab] 的真实类别求交叉熵和，忽略目标 -100。"""
    vocab = logits.size(-1)
    supported_dtype = logits.dtype == torch.float32 or (
        logits.dtype == torch.bfloat16 and torch.is_autocast_enabled("cuda")
    )
    if (fused and triton is not None and logits.is_cuda and targets.device == logits.device
            and targets.dtype == torch.long and logits.shape[:-1] == targets.shape
            and targets.numel() > 0 and 0 < vocab <= 131072 and supported_dtype
            and logits.stride(-1) == 1 and torch.cuda.get_device_capability(logits.device) == (9, 0)):
        try:
            flat = logits.view(-1, vocab)
        except RuntimeError:
            # 前导维不是可合并的视图时沿用框架路径，避免快路径隐式复制整张 logits。
            pass
        else:
            return _FusedCrossEntropySum.apply(flat, targets.reshape(-1))
    return F.cross_entropy(logits.reshape(-1, vocab), targets.reshape(-1),
                           ignore_index=-100, reduction="sum")
