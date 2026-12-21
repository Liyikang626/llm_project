"""Segmented normalized EMA for LSM-v3, in FP32 on CPU and GPU.

The transform at a document boundary drops only the carry. Its own weight
is still -expm1(log_a). Neither the forward nor the adjoint uses a cumsum
over the whole sequence, which could leak roundoff from another document.
"""
import torch
from torch.autograd.function import once_differentiable


def _prefix_(log, x):
    """Inclusive prefix of x[t] + exp(log[t]) * carry. Consumes both buffers.

    Reduce adjacent pairs onto their second entries, recursively compute the
    prefix at those entries, then fill the remaining even entries. All tensor
    views are disjoint within an update. Linear work, logarithmic depth.
    """
    n = x.size(1)
    if n < 2:
        return
    right = slice(1, None, 2)
    left = slice(0, n - 1, 2)
    x[:, right].addcmul_(x[:, left], log[:, right].exp().unsqueeze(-1))
    log[:, right].add_(log[:, left])
    _prefix_(log[:, right], x[:, right])
    if n > 2:
        x[:, 2::2].addcmul_(x[:, 1:n-1:2], log[:, 2::2].exp().unsqueeze(-1))


class _NormalizedEMA(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logs, values, starts):
        # Pack numerator and mass into a single, disposable scan buffer.
        prefix = values.new_empty((*logs.shape, values.size(-1) + 1))
        w = prefix[..., -1:]
        torch.expm1(logs.unsqueeze(-1), out=w)
        w.neg_()
        torch.mul(values, w, out=prefix[..., :-1])
        starts = starts.clone()
        starts[:, 0] = True
        _prefix_(logs.masked_fill(starts.unsqueeze(-1), -torch.inf), prefix)
        ctx.save_for_backward(logs, values, starts, prefix)
        y = prefix[..., :-1] / prefix[..., -1:].clamp_min(1e-12)
        # On a boundary, N/Z=(w*v)/w=v. Avoid dividing by a tiny initial
        # weight and subtracting nearly equal gradients in the backward.
        torch.where(starts[..., None, None], values, y, out=y)
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, dy):
        logs, values, starts, prefix = ctx.saved_tensors
        num, mass = prefix[..., :-1], prefix[..., -1:]
        z = mass.clamp_min(1e-12)
        # For P=(N,Z), y=N/Z, the total gradient satisfies
        # dP[t] = local[t] + carry[t+1] * dP[t+1].
        local = torch.empty_like(prefix)
        dn = local[..., :-1]
        torch.div(dy, z, out=dn)
        dz = -(dn * num).sum(-1, keepdim=True) / z
        local[..., -1:] = dz.masked_fill_(mass < 1e-12, 0)
        local.masked_fill_(starts[..., None, None], 0)
        del dn, dz, z
        adj = local.flip(1)
        del local
        rev = logs.masked_fill(starts.unsqueeze(-1), -torch.inf).flip(1)
        # The first item of a scan has no incoming state. A cyclic shift
        # therefore supplies exactly the carry of each original successor.
        _prefix_(rev.roll(1, 1), adj)
        del rev
        grad = adj.flip(1)
        del adj
        # dlog_a = a * dP dot (P_prev - [v,1]). P_prev=0 after a reset.
        prev = torch.roll(prefix, 1, 1)
        prev.masked_fill_(starts[..., None, None], 0)
        prev[..., :-1].sub_(values)
        prev[..., -1].sub_(1)
        dlog = prev.mul_(grad).sum(-1).mul_(logs.exp())
        del prev
        dvalues = grad[..., :-1] * (-torch.expm1(logs)).unsqueeze(-1)
        dvalues.addcmul_(dy, starts[..., None, None])
        return dlog, dvalues, None


def scan(logs, values, starts):
    """[B,T,G] log retentions, [B,T,G,H] content, [B,T] bool resets.

    Each row begins with empty memory. Input logs must be negative.
    The result is FP32 with the shape of values. Only first derivatives
    are needed for the language-model training loop.
    """
    if logs.ndim != 3 or values.ndim != 4 or logs.shape != values.shape[:-1]:
        raise ValueError("Expected logs [B,T,G] and values [B,T,G,H]")
    if starts.dtype != torch.bool or starts.shape != logs.shape[:2] or logs.size(1) == 0:
        raise ValueError("Expected bool starts [B,T] and positive sequence length")
    return _NormalizedEMA.apply(logs.float(), values.float(), starts)
