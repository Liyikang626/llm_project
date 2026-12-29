"""Recompute Layer 6 attention after six alternative Layer 2 computations.

python -Bu path_test.py SHARD NSHARDS
python -Bu path_test.py --self-test

Output probabilities are per-query means. Weight rows by n. Only queries with
512 same-document predecessors and a valid next-token target are included.
Targets are used for the next and both labels only, never for model execution.
"""
import argparse
import csv
import os
from pathlib import Path
import time

import numpy as np
import torch

import intervene as iv
from intervene import EOD, PREFIX, finish, gated_heads, p

HERE = Path(__file__).resolve().parent
W = 512
MODES = ('baseline', 'zero20', 'zero12', 'no_i0', 'd1', 'd2')
TARGET = slice(20, 24)


def projections(block, h, ctx):
    z = block.attn_norm(h)
    a = block.attn
    q = a.q_norm(a.q_proj(z).reshape(-1, 24, 128))
    k = a.k_norm(a.k_proj(z).reshape(-1, 4, 128))
    return (p.rotate(q, *ctx[1:]), p.rotate(k, *ctx[1:]),
            a.v_proj(z).reshape(-1, 4, 128), a.g_proj(z).sigmoid().reshape(-1, 24, 128))


def check_output(actual, expected):
    err = float((actual-expected).norm()/expected.norm().clamp_min(1.e-12))
    if not 0 <= err < 5.e-5:
        raise ValueError(f'Gated output differs from original attention: {err}')
    return err


def edits(block, h, ctx, start, original):
    # Only Q20..23 consume the changed attention. Q18..19 share KV3 and stay intact.
    q, k, v, gate = projections(block, h, ctx)
    t = torch.arange(len(h))
    dist = t[:, None]-t
    allowed = (dist >= 0) & (dist <= W) & (t[None, :] >= start[:, None])
    score = (q[:, TARGET].transpose(0, 1) @ k[:, 3].T) / 128**.5

    def apply(mask):
        prob = score.masked_fill(~mask, -torch.inf).softmax(-1)
        return (prob @ v[:, 3]).transpose(0, 1) * gate[:, TARGET]

    err = check_output(apply(allowed), original[:, TARGET])
    for mode in MODES:
        gated = original.clone()
        if mode == 'zero20':
            gated[:, TARGET] = 0
        elif mode == 'zero12':
            gated[:, 12:16] = 0
        elif mode == 'no_i0':
            gated[:, TARGET] = gated_heads(block, h, 2, ctx, unrotate=0)[:, TARGET]
        elif mode in ('d1', 'd2'):
            removed = allowed & (dist == int(mode[1]))
            changed = removed.any(1)
            gated[changed, TARGET] = apply(allowed & ~removed)[changed]
        elif mode != 'baseline':
            raise ValueError(mode)
        yield mode, gated, err


def layer6_probs(net, h, ctx, queries, keys, check):
    # Shape [24, n, 513], in increasing distance order. Group the 6 queries
    # that share each key to avoid replicating a dense [n, 513, 128] key tensor.
    block = net.layers[5]
    q, k, v, gate = projections(block, h, ctx)
    probs = torch.empty(24, len(queries), W+1, dtype=torch.float64)
    err = 0.
    if not len(queries):
        return probs, err
    if check:
        reference = gated_heads(block, h, 6, ctx)[queries]
    for kv in range(4):
        group = slice(6*kv, 6*kv+6)
        idx = keys[None].expand(6, -1, -1)
        dot = q[queries, group].transpose(0, 1) @ k[:, kv].T
        prob = (dot.gather(2, idx)/128**.5).double().softmax(-1)
        probs[group] = prob
        if check:
            weights = torch.zeros_like(dot).scatter_(2, idx, prob.float())
            value = (weights @ v[:, kv]).transpose(0, 1)*gate[queries, group]
            err = max(err, check_output(value, reference[:, group]))
    return probs, err


def forward(net, ids):
    """No labels are passed into this function."""
    edges = p.segments(ids.numpy())
    start = torch.from_numpy(np.repeat(edges[:-1], np.diff(edges)))
    pos = torch.arange(len(ids)) - start
    queries = torch.where((pos >= W) & (ids != EOD))[0]
    keys = queries[:, None] - torch.arange(W+1)
    ctx = (edges, *net.rotary_emb(pos[:, None]))
    h = net.embed(ids)
    first, second = net.layers[:2]
    h = finish(first, h, gated_heads(first, h, 1, ctx))
    original = gated_heads(second, h, 2, ctx)
    for mode, gated, err2 in edits(second, h, ctx, start, original):
        x = finish(second, h, gated)
        for l in (3, 4, 5):
            block = net.layers[l-1]
            x = finish(block, x, gated_heads(block, x, l, ctx))
        prob, err6 = layer6_probs(net, x, ctx, queries, keys, mode == 'baseline')
        if not torch.isfinite(prob).all() or not torch.allclose(prob.sum(-1), torch.ones_like(prob[..., 0])):
            raise ValueError('Invalid attention probabilities')
        yield mode, prob, queries, keys, start, err2, err6


def labels(ids, targets, queries, keys, start):
    previous = keys < queries[:, None]
    same = previous & (ids[keys] == ids[queries, None])
    # The predecessor can be 513 positions back, but it must belong to this document.
    after = (previous & (keys > start[queries, None])
             & (ids[(keys-1).clamp_min(0)] == ids[queries, None]))
    nxt = previous & (ids[keys] == targets[queries, None])
    return dict(after=after, both=after & nxt, same=same, next=nxt)


def evaluate(net, tokens):
    ids = torch.tensor(tokens[:-1], dtype=torch.long)
    targets = torch.tensor(tokens[1:], dtype=torch.long)
    rows = []
    for mode, prob, queries, keys, start, err2, err6 in forward(net, ids):
        n = len(queries)
        if mode == 'baseline':
            events = labels(ids, targets, queries, keys, start)
            baseline = prob
            base_error = err6
        # Keep a row even if this prefix contains no eligible queries.
        pm = prob.sum(1)/max(n, 1)
        values = dict(self=pm[:, 0], d1=pm[:, 1], d2=pm[:, 2],
                      mean_distance=pm @ torch.arange(W+1, dtype=torch.float64),
                      tv_vs_baseline=(prob-baseline).abs().sum((1, 2))/(2*max(n, 1)))
        top = prob.argmax(-1)
        for name, mask in events.items():
            values[name] = (prob*mask).sum((1, 2))/max(n, 1)
            values[name+'_top'] = mask.gather(1, top.T).sum(0).double()/max(n, 1)
            values[name+'_matched'] = pm @ (mask.sum(0).double()/max(n, 1))
        for head in range(24):
            rows.append(dict(mode=mode, label=f'L06Q{head:02d}', head=head, n=n,
                             n_after=int(events['after'].any(1).sum()),
                             n_both=int(events['both'].any(1).sum()),
                             l2_rel_error=err2, l6_baseline_rel_error=base_error,
                             **{key: float(val[head]) for key, val in values.items()}))
    return rows


def self_test():
    """Independent dense reference, one document at a time, on a narrow 6-layer net."""
    from unittest.mock import patch
    torch.manual_seed(5)
    net = p.ref.Transformer(p.ref.ModelArgs(EOD+1, 32, 80, 24, 4, 128, 32, 6, 100000)).eval()
    ids = torch.randint(0, 16, (W+22,))
    ids[9] = EOD
    ids[-1] = EOD
    ids[10:12] = ids[W+10:W+12]  # predecessor at d=512 and a known continuation
    plain = p.ref.scaled_dot_product_attention
    maxerr = 0.
    for mode, got, qs, keys, start, _, _ in forward(net, ids):
        assert torch.equal(qs, torch.arange(10+W, len(ids)-1))
        layer = 0
        expected = []

        def dense(q, k, v, mask):
            nonlocal layer
            layer += 1
            out = plain(q, k, v, mask)
            if layer == 2:
                if mode.startswith('zero'):
                    first = int(mode[-2:])
                    out[:, first:first+4] = 0.
                elif mode == 'no_i0':
                    q = q.clone()
                    k = k.repeat_interleave(6, 1)
                    angle = torch.arange(q.shape[-2]).float()
                    for z in (q, k):
                        a = torch.complex(z[:, TARGET, :, 0], z[:, TARGET, :, 16])
                        unrot = a * torch.exp(-1j*angle)
                        z[:, TARGET, :, 0], z[:, TARGET, :, 16] = unrot.real, unrot.imag
                    out = plain(q, k, v.repeat_interleave(6, 1), mask)
                elif mode in ('d1', 'd2'):
                    m = mask.clone()
                    m.diagonal(-int(mode[1]), dim1=-2, dim2=-1).fill_(False)
                    out[:, TARGET] = plain(q[:, TARGET], k[:, 3:], v[:, 3:], m)
            if layer == 6:
                score = q[0, :, qs-10] @ k[0].repeat_interleave(6, 0).transpose(1, 2)
                prob = (score/128**.5).masked_fill(~mask[:, qs-10], -torch.inf).softmax(-1)
                expected.append(prob.gather(2, (keys-10)[None].expand(24, -1, -1)))
            return out

        with patch.object(p.ref, 'scaled_dot_product_attention', dense):
            net(input_ids=ids[None, 10:], position_ids=torch.arange(len(ids)-10)[None])
        torch.testing.assert_close(got.float(), expected[0], rtol=3e-5, atol=3e-6)
        maxerr = max(maxerr, float((got-expected[0]).abs().max()))
        tags = labels(ids, ids.roll(-1), qs, keys, start)
        assert tags['both'][0, W-1] and not tags['after'][0, W]
        assert not any(tag[:, 0].any() for tag in tags.values())
    print('6 methods × 24 heads, max_abs_probability_error', maxerr, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('shard', type=int, nargs='?')
    parser.add_argument('nshards', type=int, nargs='?')
    parser.add_argument('--self-test', action='store_true')
    a = parser.parse_args()
    torch.set_num_threads(int(os.getenv('OMP_NUM_THREADS', '12')))
    torch.set_num_interop_threads(1)
    if a.self_test:
        self_test()
        return
    if a.shard is None or a.nshards is None or not 0 <= a.shard < a.nshards <= 12:
        parser.error('Expected 0 <= SHARD < NSHARDS <= 12')
    net, data, rows, meta = iv.inputs()
    dest = HERE/'path'
    dest.mkdir(exist_ok=True)
    for j in range(a.shard, len(rows), a.nshards):
        start = time.monotonic()
        order, source, row = rows[j]
        records = evaluate(net, data[source][row, :PREFIX+1])
        fields = dict(order=order, source=source, row=row, input_tokens=PREFIX,
                      checkpoint_sha256=meta['sha256'], validation_sha256=meta['validation_sha256'][source],
                      script_sha256=iv.digest(Path(__file__)), torch_version=str(torch.__version__))
        file = dest/f'row_{j:03d}.csv'
        tmp = file.with_suffix(f'.tmp.{os.getpid()}.csv')
        with tmp.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=[*fields, *records[0]])
            writer.writeheader()
            writer.writerows({**fields, **r} for r in records)
        tmp.replace(file)
        print(file, source, row, records[0]['n'], 'queries', round(time.monotonic()-start, 2), 's', flush=True)


if __name__ == '__main__':
    with torch.inference_mode():
        main()
