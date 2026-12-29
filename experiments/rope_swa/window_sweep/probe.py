"""CPU probe for the 0.1B Partial RoPE window sweep.

Run python -Bu probe.py W after building probe_reduce.so from probe_reduce.cpp.
Both sets of raw moments use the same FP32 forward pass with the trained window.
Local statistics cover distances 0..W and 0..128 respectively, both inclusive.
The fourth layer is global in both sets. All observations stay within a document.
"""
import argparse
import csv
import ctypes
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn.functional import scaled_dot_product_attention as sdpa

import reference_model as ref


HERE = Path(__file__).resolve().parent
LIBRARY = HERE / 'probe_reduce.so'
MANIFEST = HERE / 'validation_rows.csv'
VAL = Path('/cfs/datasets/course-llm-pretrain/val')
VAL_HASHES = {
    'climbmix': '9d84fe490c2c49c1fb3459dc424e4190d7b20f23b0a8869d68fcff3bd341255e',
    'megamath-web-pro': '0010f20b8414841f72f14d63506dadc7c2a39c69eef839aea524890fba529daf',
    'swallowcode-v2': 'd2e4e74638a682371f0ba5f4c1b95762007b2d747500d04176d9a43f80f9eb9e',
}
L, EOD, STEPS = 16384, 32770, 3815
COMMON, GLOBAL = 128, 3  # zero-based layer
LEGACY_W = 512
LEGACY_SHA = '82965c3ed6b0fcaef3352bf8bd1c1a590b7bc189613abbc6c8aa02321b1e6db0'
THETA = np.array([100000.0 ** (-i/16) for i in range(16)])
PAIRS = [[i, i+16] for i in range(16)]


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def validation():
    # Pin the same 32 rows as earlier experiments, allowing either CSV line ending.
    if hashlib.sha256(MANIFEST.read_text().encode()).hexdigest() != (
            'fed81408504858163f23a4a9419070d83699622943694a4d9e24acbd1ef5b64e'):
        raise ValueError('Unexpected validation row selection')
    with MANIFEST.open() as f:
        rows = list(csv.DictReader(f))
    data = {}
    for name, expected in VAL_HASHES.items():
        file = VAL / (name+'.bin')
        if digest(file) != expected:
            raise ValueError(f'Unexpected validation file {file}')
        data[name] = np.memmap(file, dtype='<u2', mode='r').reshape(-1, L+1)[:, :L]
    return data, rows


def load(window):
    mode = f'w{window}'
    paths = sorted((HERE/'runs'/mode).glob('*/final.pt'))
    legacy = window == LEGACY_W and not paths
    if legacy:
        file = (Path.home()/'checkpoints/assignment-3/rope_01b/trajectory-47172'/
                'rope_0.1b_partial_seed42_3815steps_47172.pt')
    elif len(paths) == 1:
        file = paths[0]
    else:
        raise ValueError(f'Expected one runs/{mode}/*/final.pt, got {paths}')
    sha = digest(file)
    if legacy and sha != LEGACY_SHA:
        raise ValueError('Unexpected checkpoint for trajectory 47172')
    ck = torch.load(file, map_location='cpu', weights_only=True, mmap=True)
    recipe = ck['training']
    expected_mode = 'partial' if legacy else mode
    if ck['rope_mode'] != expected_mode or ck.get('step', STEPS) != STEPS:
        raise ValueError(f'Wrong checkpoint mode or step in {file}')
    expected = dict(rope_mode=expected_mode, seed=42, data_seed=42, seq_len=L,
                    steps=STEPS, rope_dim=32, rope_theta=100000, global_batch=32, world_size=4)
    if not legacy:
        expected.update(swa_window=window, full_layers=[4], rope_dim_by_layer=[32]*6,
                        local_active_pairs=PAIRS, frequency_denominator=32,
                        local_divisor_squared=128, local_qk_gain=1., global_divisor_squared=128,
                        local_nope_divisor_squared=128, global_nope_divisor_squared=128,
                        alibi_layers=[], alibi_slopes=[0.]*12)
    for key, value in expected.items():
        if recipe.get(key) != value:
            raise ValueError(f'Expected {key}={value}, got {recipe.get(key)}')
    if (recipe.get('rope_local_only') or recipe.get('alibi_decaying_head_ids')
            or recipe.get('kerple_head_ids')):
        raise ValueError('Expected unscaled Partial RoPE in every layer without attention biases')
    if any(t.dtype != torch.float32 for t in ck['model'].values()):
        raise ValueError('Expected FP32 state_dict')
    with torch.device('meta'):
        model = ref.Transformer(ref.ModelArgs(32801, 768, 2048, 12, 4, 128, 32, 6, 100000))
    model.load_state_dict(ck['model'], strict=True, assign=True)
    model.rotary_emb = ref.RotaryEmbedding(32, 100000)
    np.testing.assert_array_equal(model.rotary_emb.inv_freq.numpy(), THETA.astype(np.float32))
    meta = dict(mode=mode, checkpoint=str(file), checkpoint_sha256=sha, training=recipe,
                steps=STEPS, swa_window=window, common_window=COMMON, full_layer=GLOBAL+1,
                local_max_distance=window, common_local_max_distance=COMMON,
                common_global_layer='all causal pairs', frequencies=THETA.tolist(),
                measured_pairs=PAIRS, active_pairs_by_layer=[PAIRS]*6, nfreq=[16]*6,
                qk_precision='FP32', aggregation_precision='FP64', alibi=False,
                statistics='Post-QK RMSNorm, pre-RoPE. Raw pair sums, before logit scaling.',
                columns=['sum_A[16]', 'sum_B[16]', 'sum_C[16]', 'sum_qk[128]', 'sum_abs_qk[128]'],
                count_columns=['pair_count', 'sum_distance'], torch_version=str(torch.__version__))
    return model.eval(), meta


def reducer():
    fn = ctypes.CDLL(str(LIBRARY)).reduce_swa16
    fn.argtypes = [ctypes.c_int]*2 + [ctypes.c_void_p]*4
    fn.restype = None

    def reduce(q, k, left):
        if (q.shape != (len(left), 12, 128) or k.shape != (len(left), 4, 128)
                or any(x.dtype != torch.float32 or x.is_cuda or not x.is_contiguous() for x in (q, k))
                or left.dtype != np.int64 or not left.flags.c_contiguous):
            raise ValueError('Unexpected input to reduce_swa16')
        out = np.empty((12, 304), np.float64)
        fn(len(left), 16, q.data_ptr(), k.data_ptr(), left.ctypes.data, out.ctypes.data)
        return out
    return reduce


def intervals(edges, start, t, window):
    """None denotes a global layer. Count by both segment lengths and query offsets."""
    length = np.diff(edges)
    left = start if window is None else np.maximum(start, t-window)
    cap = length-1 if window is None else np.minimum(length-1, window)
    tri = cap*(cap+1)//2
    pairs = np.sum(length*(cap+1) - tri)
    distance = np.sum(length*tri - cap*(cap+1)*(2*cap+1)//6)
    offset = t-left
    if pairs != (offset+1).sum() or distance != (offset*(offset+1)//2).sum():
        raise ValueError('Mask and analytical pair counts disagree')
    return left, (pairs, distance)


def rotate(x, c, s):
    u, v = x[..., :16], x[..., 16:32]
    return torch.cat((u*c - v*s, u*s + v*c, x[..., 32:]), dim=-1)


def attention(q, k, v, edges, left, window):
    # Left endpoints incorporate document resets and the trained window.
    T = len(q)
    q = q.transpose(0, 1).unsqueeze(0)
    k = k.transpose(0, 1).repeat_interleave(3, dim=0).unsqueeze(0)
    v = v.transpose(0, 1).repeat_interleave(3, dim=0).unsqueeze(0)
    out = torch.empty_like(q)
    if window is None:
        for a, b in zip(edges[:-1], edges[1:]):
            out[:, :, a:b] = sdpa(q[:, :, a:b], k[:, :, a:b], v[:, :, a:b], is_causal=True)
    else:
        pos = torch.arange(T)
        lo = torch.from_numpy(left)
        chunk = min(window, 1024)
        for a in range(0, T, chunk):
            b, n = min(a+chunk, T), max(a-window, 0)
            keys = pos[None, n:b]
            mask = (keys >= lo[a:b, None]) & (keys <= pos[a:b, None])
            out[:, :, a:b] = sdpa(q[:, :, a:b], k[:, :, n:b], v[:, :, n:b], attn_mask=mask)
    return out[0].transpose(0, 1).reshape(T, -1)


def row_pass(model, x, window, reduce, *, capture=None):
    edges = np.r_[0, np.flatnonzero(x[:-1] == EOD)+1, len(x)].astype(np.int64)
    t = np.arange(len(x), dtype=np.int64)
    start = np.repeat(edges[:-1], np.diff(edges))
    masks = {w: intervals(edges, start, t, w) for w in {window, COMMON, None}}
    h = model.embed(torch.tensor(x, dtype=torch.long))
    c, s = model.rotary_emb(torch.from_numpy(t-start)[:, None])
    sums = np.empty((2, 6, 12, 304), np.float64)
    counts = np.empty((2, 6, 2), np.int64)
    for l, block in enumerate(model.layers):
        att = block.attn
        z = block.attn_norm(h)
        q = att.q_norm(att.q_proj(z).reshape(-1, 12, 128)).contiguous()
        k = att.k_norm(att.k_proj(z).reshape(-1, 4, 128)).contiguous()
        if capture is not None:
            capture.append((q, k))
        limit = None if l == GLOBAL else window
        left, counts[0, l] = masks[limit]
        sums[0, l] = reduce(q, k, left)
        if l == GLOBAL or window == COMMON:
            sums[1, l], counts[1, l] = sums[0, l], counts[0, l]
        else:
            common_left, counts[1, l] = masks[COMMON]
            sums[1, l] = reduce(q, k, common_left)
        if l == 5:
            break
        y = attention(rotate(q, c, s), rotate(k, c, s),
                      att.v_proj(z).reshape(-1, 4, 128), edges, left, limit)
        h = h + att.o_proj(y * torch.sigmoid(att.g_proj(z)))
        h = h + block.mlp(block.mlp_norm(h))
    return sums, counts, len(edges)-1


def check_sums(sums, counts):
    m = sums / counts[..., 0, None, None]
    if not np.isfinite(m).all():
        raise ValueError('Non-finite moments')
    np.testing.assert_allclose(m[..., :16], m[..., 48:64]+m[..., 64:80], atol=1e-9, rtol=1e-9)
    if (np.any(np.hypot(m[..., :16], m[..., 16:32]) > m[..., 32:48]+1e-9)
            or np.any(np.abs(m[..., 48:176]) > m[..., 176:]+1e-9)):
        raise ValueError('Triangle inequality failed')


def self_test(window, reduce):
    """Check inclusive endpoints, the packed-document reset, GQA, and FP64 sums."""
    torch.manual_seed(42)
    # Test all chosen windows on an input that extends beyond each left boundary.
    n = window+32
    t = np.arange(n, dtype=np.int64)
    edges = np.array([0, 11, n], dtype=np.int64)
    start = np.where(t < 11, 0, 11)
    q, k, v = [torch.randn(n, h, 128) for h in (12, 4, 4)]
    angles = torch.from_numpy((t-start).astype(np.float32))[:, None, None] * torch.tensor(
        THETA, dtype=torch.float32)
    qr, kr = [rotate(x, angles.cos(), angles.sin()) for x in (q, k)]
    err = 0.
    for limit in {window, COMMON, None}:
        left, _ = intervals(edges, start, t, limit)
        goal = np.maximum(start, t-(n if limit is None else limit))
        np.testing.assert_array_equal(left, goal)
        y = attention(qr, kr, v, edges, left, limit).reshape(n, 12, 128)
        for m, head in [(10, 0), (11, 5), (11+window, 11), (12+window, 3), (n-1, 10)]:
            idx = slice(goal[m], m+1)
            u, a = q[m, head], k[idx, head//3]
            prod = torch.complex(u[:16], -u[16:32]) * torch.complex(a[:, :16], a[:, 16:32])
            delta = angles[idx, 0] - angles[m, 0]
            scores = (prod * torch.polar(torch.ones_like(delta), delta)).real.sum(-1)
            scores += a[:, 32:] @ u[32:]
            expected = (scores / 128**0.5).softmax(0) @ v[idx, head//3]
            err = max(err, float((expected-y[m, head]).abs().max()))
    if err > 1e-4:
        raise ValueError(f'Attention self-test failed: {err}')
    # Dense test on a short packed input checks the reducer and both sampling masks.
    n = COMMON+32
    model = ref.Transformer(ref.ModelArgs(EOD+1, 32, 80, 12, 4, 128, 32, 6, 100000)).eval()
    ids = torch.randint(0, 151, (n,)).numpy()
    ids[10] = EOD
    records = []
    sums, counts, _ = row_pass(model, ids, window, reduce, capture=records)
    check_sums(sums, counts)
    d = t[:n, None] - t[None, :n]
    for layer in (0, GLOBAL, 5):
        for sample, w in enumerate((window, COMMON)):
            mask = (start[:n, None] == start[None, :n]) & (d >= 0)
            if layer != GLOBAL:
                mask &= d <= w
            np.testing.assert_array_equal(counts[sample, layer], [mask.sum(), d[mask].sum()])
            for head in (0, 5, 11):
                u, a = (x[:, h].double().numpy() for x, h in zip(records[layer], (head, head//3)))
                v = mask @ a
                u1, u2 = u[:, :16], u[:, 16:32]
                v1, v2 = v[:, :16], v[:, 16:32]
                dense = np.concatenate((u1*v1 + u2*v2, u1*v2 - u2*v1,
                    np.hypot(u1, u2)*(mask @ np.hypot(a[:, :16], a[:, 16:32])),
                    u*v, np.abs(u)*(mask @ np.abs(a))), axis=1).sum(0)
                np.testing.assert_allclose(sums[sample, layer, head], dense, rtol=1e-10, atol=1e-8)
    return dict(max_attention_abs_error=err, dense_sums_checked=True)


def measure(window, reduce, tests):
    model, meta = load(window)
    data, rows = validation()
    sums = np.empty((2, len(rows), 6, 12, 304), np.float64)
    counts = np.empty((2, len(rows), 6, 2), np.int64)
    for j, row in enumerate(rows):
        start = time.monotonic()
        x = data[row['source']][int(row['row'])]
        sums[:, j], counts[:, j], docs = row_pass(model, x, window, reduce)
        if docs != int(row['n_segments']) or len(x) != int(row['input_tokens']):
            raise ValueError(f'Unexpected validation segment layout at row {j}')
        np.testing.assert_array_equal(counts[:, j, GLOBAL, 0], int(row['global_pairs']))
        if window == LEGACY_W:
            np.testing.assert_array_equal(counts[0, j, [0,1,2,4,5], 0], int(row['local_pairs']))
        print(f'w{window} row {j+1}/{len(rows)} pairs={counts[:, j, 0, 0]} '
              f'{time.monotonic()-start:.2f}s', flush=True)
    check_sums(sums, counts)
    observed = counts[..., 0].sum(axis=1)
    if (observed[0, GLOBAL] != 658159463 or np.any(counts[0] < counts[1])
            or (window > COMMON and observed[0, 0] == observed[1, 0])):
        raise ValueError(f'Inconsistent visible/common pair counts: {observed}')
    # The source CSV local_pairs column always belongs to the historical reference.
    meta.update(rows=rows, manifest_local_pairs_window=LEGACY_W, validation_sha256=VAL_HASHES,
                validation_rows_sha256=digest(MANIFEST), tokens=len(rows)*L, tests=tests,
                reducer_sha256=digest(LIBRARY), visible_pairs_per_head=observed[0].tolist(),
                common_pairs_per_head=observed[1].tolist(), probe_sha256=digest(Path(__file__)))
    folder = HERE/'amplitudes'
    folder.mkdir(exist_ok=True)
    out = folder/f'w{window}.npz'
    tmp = folder/f'.w{window}-{os.getpid()}.tmp.npz'
    np.savez_compressed(tmp, sums=sums[0], counts=counts[0], common_sums=sums[1],
                        common_counts=counts[1], metadata=json.dumps(meta, allow_nan=False))
    tmp.replace(out)
    print('saved', out, 'sha256', digest(out), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('window', type=int)
    parser.add_argument('--self-test', action='store_true', help='No checkpoint or dataset needed')
    opt = parser.parse_args()
    if not COMMON <= opt.window < L:
        parser.error(f'Expected {COMMON} <= W < {L}')
    torch.set_num_threads(int(os.getenv('OMP_NUM_THREADS', '4')))
    torch.set_num_interop_threads(1)
    with torch.inference_mode():
        reduce = reducer()
        tests = self_test(opt.window, reduce)
        print('w'+str(opt.window), tests, flush=True)
        if not opt.self_test:
            measure(opt.window, reduce, tests)
