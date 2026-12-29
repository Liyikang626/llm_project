"""CPU measurements for the 0.1B sliding-window RoPE variants.

Run from the experiment directory, with src/{samples,collect,reference_model}.py:
    g++ -O3 -march=x86-64-v3 -fopenmp -fPIC -shared -fno-math-errno probe_reduce.cpp -o probe_reduce.so
    python probe.py --self-test
    python probe.py --mode swa16_nope --checkpoint FILE
    python probe.py --mode swa16_alibi --checkpoint FILE
For disjoint jobs, add --start A --stop B --collect-only, then after all rows
finish, run "python probe.py --mode MODE --export-only". Raw arrays stay on the
cluster. Only data/MODE/ contains the tables and requested fixed measurements.
"""
from __future__ import annotations
import argparse
import csv
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'src'))
from samples import L, dataset, samples, schedule, segments

MODES = ('swa16_nope', 'swa16_alibi', 'partial', 'baseline')
THETA = np.array([100_000.0 ** (-i / 16) for i in range(16)])
D = 128
SCALE = 1 / math.sqrt(D)
W = 512
# 16 A, 16 B, 16 |C|, 128 signed products, 128 absolute products
WIDTH = 48 + 2 * D
RELEASED = np.r_[8:16, 24:32]
REDUCER = None


def digest(path):
    with Path(path).open('rb') as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
        return h.hexdigest()


def groups(mode):
    nf = np.array([16 if mode in ('partial', 'baseline') or l == 3 else 8 for l in range(6)])
    rope = np.arange(16)[None, :] < nf[:, None]
    unrot = np.ones((6, D), dtype=bool)
    unrot[:, :32] = ~np.tile(rope, (1, 2))
    alibi = np.zeros_like(unrot)
    if mode == 'swa16_alibi':
        alibi[:, RELEASED] = True
        alibi[3] = False
    nope = unrot & ~alibi
    assert (nope.sum(1) + alibi.sum(1) + 2 * nf == 128).all()
    return nf, rope, nope, alibi


def layer_slopes(mode, training):
    slopes = np.zeros((6, 12))
    if mode == 'swa16_alibi':
        s = np.asarray(training['alibi_slopes'], dtype=np.float64)
        if s.shape != (12,) or not np.isfinite(s).all() or np.min(s) < 0 or np.max(s) <= 0:
            raise ValueError(f'Expected 12 nonnegative ALiBi slopes, got {s}')
        slopes[:] = s
        slopes[3] = 0
    return slopes


def rolling(q, k, low, nf):
    """q, k are contiguous CPU FP32 arrays. Accumulate with doubles."""
    global REDUCER
    if REDUCER is None:
        REDUCER = ctypes.CDLL(str(HERE / 'probe_reduce.so')).reduce_swa16
        REDUCER.argtypes = [ctypes.c_int] * 2 + [ctypes.c_void_p] * 4
        REDUCER.restype = None
    assert nf in (8, 16)
    assert q.shape == (len(low), 12, D) and k.shape == (len(low), 4, D)
    assert q.dtype == k.dtype == np.float32 and low.dtype == np.int64
    assert all(x.flags.c_contiguous for x in (q, k, low))
    result = np.empty((12, WIDTH), dtype=np.float64)
    REDUCER(len(q), int(nf), q.ctypes.data, k.ctypes.data, low.ctypes.data, result.ctypes.data)
    return result


def dense_test():
    """Check the rolling window independently, including d=512 and a reset."""
    rng = np.random.default_rng(42)
    T = 553
    q = rng.standard_normal((T, 12, D), dtype=np.float32)
    k = rng.standard_normal((T, 4, D), dtype=np.float32)
    t = np.arange(T)
    start = np.where(t < 15, 0, 15)
    errs = []
    for wide, nf in [(False, 8), (True, 16)]:
        low = start if wide else np.maximum(start, t - W)
        vis = ((t[:, None] >= t) & (low[:, None] <= t)).astype(float)
        res = rolling(q, k, low, nf)
        for h in (0, 5, 11):
            u = q[:, h].astype(float)
            w = k[:, h // 3].astype(float)
            sk = vis @ w
            ref = np.zeros(WIDTH)
            x, y = u[:, :nf], u[:, 16:16+nf]
            a, b = sk[:, :nf], sk[:, 16:16+nf]
            ref[:nf] = (x*a + y*b).sum(0)
            ref[16:16+nf] = (x*b - y*a).sum(0)
            ref[32:32+nf] = (np.hypot(x, y) * (vis @ np.hypot(w[:, :nf], w[:, 16:16+nf]))).sum(0)
            ref[48:176] = (u * sk).sum(0)
            ref[176:] = (np.abs(u) * (vis @ np.abs(w))).sum(0)
            errs.append(float(np.max(abs(ref - res[h])) / vis.sum()))
    assert max(errs) < 1e-10
    return max(errs)


def rotate(x, c, s, nf):
    # Keep the checkpoint's physical (i, i+16) pairing and original frequencies.
    y = x.clone()
    c, s = c[..., :nf], s[..., :nf]
    u, v = x[..., :nf], x[..., 16:16+nf]
    y[..., :nf] = u*c - v*s
    y[..., 16:16+nf] = u*s + v*c
    return y


def attention(q, k, v, edges, wide, slopes):
    """ALiBi is an additive logit bias, only once and after 1/sqrt(128)."""
    from collect import attention as plain_attention
    if wide or slopes is None:
        return plain_attention(q, k, v, edges, wide)
    T = len(q)
    q = q.transpose(0, 1).unsqueeze(0)
    k = k.transpose(0, 1).repeat_interleave(3, dim=0).unsqueeze(0)
    v = v.transpose(0, 1).repeat_interleave(3, dim=0).unsqueeze(0)
    out = torch.empty_like(q)
    t = torch.arange(T)
    doc = torch.from_numpy(np.repeat(np.arange(len(edges)-1), np.diff(edges)))
    for a in range(0, T, W):
        b, n = min(a+W, T), max(a-W, 0)
        d = t[a:b, None] - t[None, n:b]
        mask = (d >= 0) & (d <= W) & (doc[a:b, None] == doc[None, n:b])
        bias = -slopes.view(1, 12, 1, 1) * d.float()
        bias.masked_fill_(~mask, -torch.inf)
        out[:, :, a:b] = torch.nn.functional.scaled_dot_product_attention(
            q[:, :, a:b], k[:, :, n:b], v[:, :, n:b], attn_mask=bias)
    return out[0].transpose(0, 1).reshape(T, -1)


def attention_test():
    """Compare against complex rotations and full, explicitly masked scores."""
    T = 553
    gen = torch.Generator().manual_seed(42)
    q, k, v = [torch.randn(T, h, D, generator=gen) for h in (12, 4, 4)]
    edges = np.array([0, 15, T])
    t = torch.arange(T)
    doc = (t >= 15).long()
    angles = (t - doc*15)[:, None, None] * torch.tensor(THETA, dtype=torch.float32)
    dist = t[:, None] - t
    slopes = torch.tensor([2**(-(h+1)*8/12) for h in range(12)])
    errors = []
    for wide, nf, sl in [(True, 16, None), (False, 8, None), (False, 8, slopes)]:
        mask = (doc[:, None] == doc) & (dist >= 0)
        if not wide:
            mask &= dist <= W
        c, s = angles.cos(), angles.sin()
        qr, kr = rotate(q, c, s, nf), rotate(k, c, s, nf)
        out = attention(qr, kr, v, edges, wide, sl).reshape(T, 12, D)
        def reference(x):
            z = torch.complex(x[:, :16], x[:, 16:32])
            phase = angles[:, 0].clone()
            phase[:, nf:] = 0
            w = z * torch.polar(torch.ones_like(phase), phase)
            return torch.cat([w.real, w.imag, x[:, 32:]], dim=1)
        for h in [0, 5, 11]:
            scores = reference(q[:, h]) @ reference(k[:, h//3]).T / math.sqrt(128)
            if sl is not None:
                scores -= sl[h] * dist
            ref = scores.masked_fill(~mask, -torch.inf).softmax(1) @ v[:, h//3]
            errors.append(float((out[:, h]-ref).abs().max()))
    assert max(errors) < 1e-4, errors
    return max(errors)


def counts(edges):
    """Independent count and distance sum over each packed segment."""
    d = np.diff(edges)
    n = np.minimum(d-1, W)
    local = (d*(n+1)-n*(n+1)//2).sum()
    global_ = (d*(d+1)//2).sum()
    dl = (d*n*(n+1)//2-n*(n+1)*(2*n+1)//6).sum()
    dg = ((d-1)*d*(d+1)//6).sum()
    return np.array([[global_, dg] if l == 3 else [local, dl] for l in range(6)], dtype=np.int64)


def row_pass(net, x, chosen, nf, slopes):
    edges = segments(x)
    t = np.arange(len(x), dtype=np.int64)
    start = np.repeat(edges[:-1], np.diff(edges))
    local = np.maximum(start, t-W)
    pos = torch.from_numpy(t-start)
    h = net.embed(torch.tensor(x.astype(np.int64)))
    c, s = net.rotary_emb(pos[:, None])
    qm = torch.tensor([p['m'] for p in chosen], dtype=torch.long)
    kn = torch.tensor([p['n'] for p in chosen], dtype=torch.long)
    count = counts(edges)
    Q, K, S = [], [], []
    for l, block in enumerate(net.layers):
        z = block.attn_norm(h)
        att = block.attn
        q = att.q_norm(att.q_proj(z).reshape(-1, 12, D)).contiguous()
        k = att.k_norm(att.k_proj(z).reshape(-1, 4, D)).contiguous()
        wide = l == 3
        low = start if wide else local
        offset = t-low
        assert (offset+1).sum() == count[l, 0]
        assert (offset*(offset+1)//2).sum() == count[l, 1]
        S.append(rolling(q.numpy(), k.numpy(), low, nf[l]))
        Q.append(q[qm].numpy())
        K.append(k[kn].numpy())
        if l == 5:
            break
        sl = torch.tensor(slopes[l], dtype=torch.float32) if np.any(slopes[l]) else None
        a = attention(rotate(q,c,s,nf[l]), rotate(k,c,s,nf[l]), att.v_proj(z).reshape(-1,4,D), edges, wide, sl)
        h = h + att.o_proj(a * torch.sigmoid(att.g_proj(z)))
        h = h + block.mlp(block.mlp_norm(h))
    assert np.isfinite(S).all()
    return dict(q=np.stack(Q,1), k=np.stack(K,1), sums=np.stack(S), count=count, edges=edges)


def load_checkpoint(mode, path):
    import reference_model as ref
    ckpt = torch.load(path, weights_only=True, map_location='cpu')
    if mode == 'baseline':
        if 'embed.weight' not in ckpt or 'model' in ckpt:
            raise ValueError('Expected the original baseline state_dict')
        ckpt = {'model': ckpt, 'training': {}, 'rope_mode': mode}
    train = ckpt['training']
    declared = ckpt.get('rope_mode', train.get('rope_mode', mode))
    if declared != mode:
        raise ValueError(f'Checkpoint declares {declared}, requested {mode}')
    assert train.get('rope_theta', 100000) == 100000
    with torch.device('meta'):
        net = ref.Transformer(ref.ModelArgs(32801, 768, 2048, 12, 4, D, 32, 6, 100000))
    net.load_state_dict(ckpt['model'], strict=True, assign=True)
    net.rotary_emb = ref.RotaryEmbedding(32, 100000)
    net = net.float().eval()
    np.testing.assert_array_equal(net.rotary_emb.inv_freq.numpy(), THETA.astype('float32'))
    info = dict(model=mode, file=path.name, sha256=digest(path),
                training={k:train[k] for k in ('seed','steps','seq_len','rope_theta','data_seed','global_batch') if k in train},
                torch_version=str(torch.__version__), frequencies=THETA.tolist(),
                slopes=layer_slopes(mode, train).tolist(), nfreq=groups(mode)[0].tolist(),
                local_max_distance=W, full_layer=4, qk_precision='FP32', aggregation_precision='FP64')
    return net, info


def dump(path, payload):
    tmp = path.with_suffix(f'.tmp.{os.getpid()}.json')
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    tmp.replace(path)


def collect_rows(opt, raw, tests):
    net, info = load_checkpoint(opt.mode, opt.checkpoint)
    info.update(tests)
    xs, _ = dataset(opt.val)
    probes = samples(xs, opt.tokenizer)
    raw.mkdir(parents=True, exist_ok=True)
    if (raw/'model.json').exists():
        if json.loads((raw/'model.json').read_text())['sha256'] != info['sha256']:
            raise RuntimeError(f'Choose a new --raw directory for changed checkpoint ({raw})')
    dump(raw/'model.json', info)
    dump(raw/'pairs.json', probes)
    nf, slopes = np.asarray(info['nfreq']), np.asarray(info['slopes'])
    for j in range(opt.start, opt.stop):
        source, row = schedule()[j]
        dest = raw/f'row_{j:03d}.npz'
        if dest.exists():
            with np.load(dest, allow_pickle=False) as f:
                assert str(f['sha256']) == info['sha256']
            continue
        t0 = time.perf_counter()
        chosen = [p for p in probes if p['source'] == source and p['row'] == row]
        data = row_pass(net, xs[source][row], chosen, nf, slopes)
        tmp = dest.with_suffix(f'.tmp.{os.getpid()}.npz')
        np.savez(tmp, **data, ids=np.array([p['pair_id'] for p in chosen], dtype='U4'),
                 source=source, row=row, sha256=info['sha256'])
        tmp.replace(dest)
        print(opt.mode, j, source, row, len(chosen), data['count'][[0,3],0],
              f'{time.perf_counter()-t0:.2f}s', flush=True)


def phase(A, B):
    C = np.hypot(A, B)
    phi = np.arctan2(B, A)
    a = np.where(C == 0, np.nan, np.where(phi > 0, phi, phi+math.tau)/THETA)
    assert np.all((C == 0) | ((a > 0) & (a <= math.tau/THETA)))
    return C, a


def fixed_measurements(mode, q, k, probes, slopes):
    """Compute each requested parameter. Raw vectors are excluded from the return payload."""
    nf, rope, nope, alibi = groups(mode)
    q = q.astype(float)
    k = k[:, :, np.arange(12)//3, :].astype(float)
    assert q.shape == k.shape == (len(probes),6,12,D)
    m = np.array([p['m_in_segment'] for p in probes])
    n = np.array([p['n_in_segment'] for p in probes])
    distance = m-n
    assert np.array_equal(distance, [p['distance'] for p in probes])
    assert np.all((distance>=0)&(distance<=W))
    q1, q2 = q[..., :16], q[..., 16:32]
    k1, k2 = k[..., :16], k[..., 16:32]
    A, B = q1*k1 + q2*k2, q1*k2 - q2*k1
    C, a = phase(A, B)
    np.testing.assert_allclose(C, np.hypot(q1,q2)*np.hypot(k1,k2), atol=1e-11, rtol=1e-12)
    C = np.where(rope[None,:,None,:], C, np.nan)
    a = np.where(rope[None,:,None,:], a, np.nan)
    prod = q*k
    qk = np.where((nope|alibi)[None,:,None,:], prod, np.nan)
    ns = (prod*nope[None,:,None,:]).sum(-1)
    als = (prod*alibi[None,:,None,:]).sum(-1)
    bias = -slopes[None,:,:] * distance[:,None,None]
    rot = np.nansum(C*np.cos(THETA*(distance[:,None,None,None]-np.nan_to_num(a))), axis=-1)
    dot = ns+als+rot
    logit = dot*SCALE + bias
    # Compare with direct independent rotations at each segment-relative position.
    def direct(u, v, pos):
        ang = pos[:,None,None,None]*THETA*rope[None,:,None,:]
        return u*np.cos(ang)-v*np.sin(ang), v*np.cos(ang)+u*np.sin(ang)
    rq1,rq2 = direct(q1,q2,m)
    rk1,rk2 = direct(k1,k2,n)
    direct_dot = (rq1*rk1+rq2*rk2).sum(-1) + prod[...,32:].sum(-1)
    direct_score = direct_dot/math.sqrt(D)-slopes*(m-n)[:,None,None]
    np.testing.assert_allclose(logit, direct_score, atol=1e-8, rtol=1e-10)
    out = dict(pair_id=np.array([p['pair_id'] for p in probes]), theta=THETA, distance=distance,
               slope=slopes, nfreq=nf, C=C, a=a, qk=qk, nope_sum=ns, alibi_qk_sum=als,
               bias=bias, alibi_logit=als*SCALE+bias, logit=logit, rope_dot=rot)
    return out, dict(max_abs_dot_error=float(np.max(abs(dot-direct_dot))),
                     max_abs_logit_error=float(np.max(abs(logit-direct_score))))


def write(path, fieldnames, body):
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(fieldnames.split())
        w.writerows(body)


def export(mode, raw, out, rows):
    info = json.loads((raw/'model.json').read_text())
    assert info['model'] == mode
    probes = json.loads((raw/'pairs.json').read_text())
    assert len(probes) == 108
    chosen_rows = schedule()[:rows]
    probes = [p for p in probes if (p['source'],p['row']) in chosen_rows]
    nf, rope, nope, alibi = groups(mode)
    slopes = np.array(info['slopes'])
    totals = np.zeros((6,12,WIDTH), dtype=np.float64)
    counts_d = np.zeros((6,2), dtype=np.int64)
    qs,ks,ids,manifest = [],[],[],[]
    for j,(source,row) in enumerate(chosen_rows):
        with np.load(raw/f'row_{j:03d}.npz', allow_pickle=False) as r:
            assert str(r['sha256']) == info['sha256']
            assert str(r['source']) == source and int(r['row']) == row
            assert r['ids'].tolist() == [p['pair_id'] for p in probes if p['source']==source and p['row']==row]
            assert r['edges'][0] == 0 and r['edges'][-1] == L
            np.testing.assert_array_equal(r['count'],counts(r['edges']))
            totals += r['sums']
            counts_d += r['count']
            qs.append(r['q']); ks.append(r['k']); ids.extend(r['ids'].tolist())
            manifest.append([j,source,row,len(r['edges'])-1,int(r['count'][0,0]),int(r['count'][3,0]),L])
    assert len(set(ids)) == len(probes) == len(ids)
    ix = [ids.index(p['pair_id']) for p in probes]
    fixed,err = fixed_measurements(mode,np.concatenate(qs)[ix],np.concatenate(ks)[ix],probes,slopes)
    count,dsum = counts_d.T
    if rows == 32:
        np.testing.assert_array_equal(count,[195817384]*3+[658159463]+[195817384]*2)
        assert len(probes) == 108
    md = dsum/count
    vals = totals/count[:,None,None]
    A,B,EC = vals[...,:16],vals[...,16:32],vals[...,32:48]
    C,a = phase(A,B)
    rho = np.divide(C,EC,out=np.full_like(C,np.nan),where=EC!=0)
    assert np.nanmax(rho) <= 1 + 1e-10
    signed,absv = vals[...,48:176],vals[...,176:]
    assert np.isfinite(vals).all()
    assert np.all(abs(signed)<=absv+1e-9)
    np.testing.assert_allclose(A,(signed[...,:16]+signed[...,16:32])*rope[:,None,:], atol=1e-9, rtol=1e-10)
    ns = (signed*nope[:,None,:]).sum(-1)
    als = (signed*alibi[:,None,:]).sum(-1)
    mean_bias = -slopes*md[:,None]
    def valid(v):
        return float(v) if np.isfinite(v) else 'NA'
    R,J,H = [],[],[]
    for l,h in np.ndindex(6,12):
        keys = [mode,l+1,h,h//3]
        for i in range(nf[l]):
            k = l,h,i
            R.append([i,THETA[i],C[k],valid(a[k]),*keys,A[k],B[k],EC[k],valid(rho[k]),count[l]])
        for j in np.flatnonzero(nope[l] | alibi[l]):
            J.append([j,signed[l,h,j],absv[l,h,j],*keys,'alibi' if alibi[l,j] else 'nope',count[l]])
        k = l,h
        H.append([*keys,count[l],md[l],ns[k],als[k],slopes[k],mean_bias[k],-slopes[k]*W,
                  als[k]*SCALE+mean_bias[k]])
    assert 2*len(R)+len(J)==6*12*D
    out.mkdir(parents=True,exist_ok=True)
    write(out/'rope.csv','i theta C a model layer head kv_head A B mean_C rho n_pairs',R)
    write(out/'dims.csv','j mean_qk mean_abs_qk model layer head kv_head group n_pairs',J)
    write(out/'heads.csv','model layer head kv_head n_pairs mean_distance nope_sum alibi_qk_sum slope mean_bias bias_512 alibi_logit',H)
    write(out/'validation_rows.csv','order source row n_segments local_pairs global_pairs input_tokens',manifest)
    cols='pair_id category source row m n distance q_text k_text q_id k_id m_in_segment n_in_segment'
    write(out/'pairs.csv',cols,([p[k] for k in cols.split()] for p in probes))
    np.savez_compressed(out/'fixed.npz',**fixed)
    info.update(err, rows=rows, tokens=rows*L, fixed_pairs=len(probes), visible_pairs_per_head=count.tolist(),
                segments=sum(r[3] for r in manifest), mean_distance=md.tolist(), frequencies_measured=len(R),
                unrotated_entries=len(J), alibi_component='sum(q_j*k_j for j in released)/sqrt(128) - s_h*d, one bias per local head only')
    dump(out/'metadata.json',info)
    print(mode,str(out),len(R),'RoPE records,',len(J),'unrotated records,',len(probes),'fixed token pairs',err,flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--mode', choices=MODES)
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--val', type=Path, default=Path('/cfs/datasets/course-llm-pretrain/val'))
    p.add_argument('--tokenizer', type=Path, default=Path('/cfs/tokenizers/course-qwen-tokenizer/tokenizer.json'))
    p.add_argument('--raw', type=Path, default=Path('raw'))
    p.add_argument('--out', type=Path, default=Path('data'))
    p.add_argument('--start', type=int, default=0)
    p.add_argument('--stop', type=int, help='Exclusive row index, defaults to --rows')
    p.add_argument('--rows', type=int, default=32)
    subset = p.add_mutually_exclusive_group()
    subset.add_argument('--export-only', action='store_true')
    subset.add_argument('--collect-only', action='store_true')
    subset.add_argument('--self-test', action='store_true')
    opt = p.parse_args()
    if not opt.self_test and (not opt.mode or (not opt.export_only and not opt.checkpoint)):
        p.error('Supply --mode and --checkpoint for collection or --mode for export.')
    if opt.stop is None:
        opt.stop = opt.rows
    if not 0 <= opt.start < opt.stop <= opt.rows <= 256:
        p.error('Require 0 <= start < stop <= rows <= 256')
    if not opt.export_only:
        global torch
        import torch
        torch.set_num_threads(int(os.getenv('OMP_NUM_THREADS','8')))
        torch.set_num_interop_threads(1)
        with torch.inference_mode():
            tests = dict(max_abs_dense_mean_error=dense_test(),max_abs_dense_attention_error=attention_test())
            print('CPU validation',tests,flush=True)
            if opt.self_test:
                return
            collect_rows(opt, opt.raw/opt.mode, tests)
    if not opt.collect_only:
        export(opt.mode,opt.raw/opt.mode,opt.out/opt.mode,opt.rows)


if __name__=='__main__':
    main()
