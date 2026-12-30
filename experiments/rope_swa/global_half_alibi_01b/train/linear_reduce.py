"""Global 0.1B ALiBi: Flex Q/K/V gradients, document-bounded FP32 slope reduction. Adapted from b08_swa/continuation/train/linear_reduce.py at b66884e."""
from functools import cache
import torch
import triton
import triton.language as tl


@triton.jit
def _ds(Q, K, V, O, DY, LSE, DOC, START, TABLE, PART,
        N: tl.constexpr, SQ: tl.constexpr, SK: tl.constexpr, SV: tl.constexpr,
        SO: tl.constexpr, SY: tl.constexpr, SL: tl.constexpr,
        G: tl.constexpr, D: tl.constexpr, W: tl.constexpr,
        BM: tl.constexpr, BN: tl.constexpr, SCALE: tl.constexpr):
    # One program per query tile and head. All five [N,H,D] tensors can have
    # different leading strides, including V sliced from the QKVG projection.
    b, h = tl.program_id(0), tl.program_id(1)
    m = b * BM + tl.arange(0, BM)
    d = tl.arange(0, D)
    off = h * D + d
    q = tl.load(Q + m[:,None] * SQ + off[None,:], m[:,None] < N, other=0.)
    dy = tl.load(DY + m[:,None] * SY + off[None,:], m[:,None] < N, other=0.)
    o = tl.load(O + m[:,None] * SO + off[None,:], m[:,None] < N, other=0.)
    lse = tl.load(LSE + h * SL + m, m < N, other=0.)
    doc = tl.load(DOC + m, m < N, other=-1)
    delta = tl.sum(o.to(tl.float32) * dy.to(tl.float32), 1)
    # The distance-one entry is exactly -s. No differentiated score lookup.
    neg_s = tl.load(TABLE + h * N + 1)
    kv = (h // G) * D + d
    partial = tl.full([BM], 0., tl.float32)
    first = tl.load(START + b * BM)
    first_tile = first // BN
    end_tile = tl.minimum(tl.cdiv(N,BN), tl.cdiv((b+1)*BM,BN))
    for t in tl.range(first_tile, end_tile):
        n = t * BN + tl.arange(0, BN)
        live = (n >= 0) & (n < N)
        k = tl.load(K + n[:,None] * SK + kv[None,:], live[:,None], other=0.)
        v = tl.load(V + n[:,None] * SV + kv[None,:], live[:,None], other=0.)
        doc_n = tl.load(DOC + n, live, other=-2)
        dist = m[:,None] - n[None,:]
        valid = (doc[:,None] == doc_n[None,:]) & (dist >= 0) & (dist <= W)
        scores = tl.dot(q, tl.trans(k)) * SCALE + neg_s * dist.to(tl.float32)
        prob = tl.exp(tl.where(valid, scores - lse[:,None], -float("inf")))
        dp = tl.dot(dy, tl.trans(v))
        partial += tl.sum((dp - delta[:,None]) * prob * dist.to(tl.float32), 1)
    tl.store(PART + h * tl.cdiv(N,BM) + b, tl.sum(partial,0))


class _LinearGrad(torch.autograd.Function):
    @staticmethod
    def forward(ctx, out, neg_s, q, k, v, lse, doc_ids, doc_starts, table):
        ctx.save_for_backward(q, k, v, out, lse, doc_ids, doc_starts, table)
        return out

    @staticmethod
    def backward(ctx, dy):
        q, k, v, out, lse, doc_ids, doc_starts, table = ctx.saved_tensors
        n, h, dim = q.shape
        if dy.stride(-2) != dim or dy.stride(-1) != 1:
            dy = dy.contiguous()
        for x in (q,k,v,out,dy):
            assert x.dtype == torch.bfloat16 and x.stride()[1:] == (dim,1), (x.dtype,x.stride())
        assert lse.dtype == torch.float32 and lse.shape == (h,n) and lse.stride(1)==1
        assert table.is_contiguous() and table.shape==(h,n) and table.dtype==torch.float32
        assert doc_ids.is_contiguous() and doc_ids.shape==(n,)
        bm = bn = 64
        nr = triton.cdiv(n,bm)
        partial = torch.zeros((h,nr),device=q.device,dtype=torch.float32)
        with torch.cuda.device_of(q):
            _ds[(nr,6)](q,k,v,out,dy,lse,doc_ids,doc_starts,table,partial,
                        n,q.stride(0),k.stride(0),v.stride(0),out.stride(0),dy.stride(0),
                        lse.stride(0),h//k.size(1),dim,n,bm,bn,dim**-.5,
                        num_warps=4,num_stages=2)
        # d(table[h,1])/d(eta_h) = -s_h, handled by original table construction.
        return dy, partial.sum(dim=1), None, None, None, None, None, None, None


def _forward(q, k, v, mask, table):
    from torch.nn.attention.flex_attention import flex_attention, AuxRequest
    def score_mod(score,b,h,m,n):
        return score + table[h,(m-n).clamp(min=0,max=table.shape[1]-1)]
    out, aux = flex_attention(q,k,v,score_mod=score_mod,block_mask=mask,enable_gqa=True,
                              kernel_options={"BACKEND":"TRITON"},return_aux=AuxRequest(lse=True))
    return out, aux.lse.detach()


@cache
def _compiled():
    return torch.compile(_forward,fullgraph=True)


def linear_reduce(q,k,v,mask,table,doc_ids,doc_starts):
    assert q.shape[1:]==(12,128) and k.shape[1:]==(4,128) and q.shape[0]>=2
    def pack(x):
        return x.transpose(0,1).unsqueeze(0)
    out,lse = _compiled()(pack(q),pack(k),pack(v),mask,table.detach())
    out = out[0].transpose(0,1)
    return _LinearGrad.apply(out, table[:,1], q.detach(), k.detach(), v.detach(),
                             lse[0].contiguous(), doc_ids, doc_starts, table.detach())
