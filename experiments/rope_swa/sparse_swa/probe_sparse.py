"""Measure all sixteen pre-RoPE planes, including coordinates reassigned to NoPE.

The attention forward pass rotates and scales only the planes specified by the
training run. The saved statistics always use post-RMSNorm Q and K *before*
the table gain, so logit amplitudes on active planes use C / sqrt(d).
"""
import argparse
import csv
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
PREV = next(root for root in (HERE.parent/'swa16_20261227_01a2b6a6', HERE.parent/'swa16')
            if (root/'probe.py').is_file())
sys.path[:0] = [str(PREV), str(HERE/'train')]
import probe as p
import reference_model as ref
from model_01b_optimized import Transformer, model_args_01b
p.torch = torch

PLANES = tuple(range(16))
MODES = {'partial47172': (PLANES, 128),
         **{f'i7_d{d}': ((7,), d) for d in (128, 64, 32, 16, 8, 4, 2, 1)},
         **{f'i5678_d{d}': ((5, 6, 7, 8), d) for d in (128, 64, 32, 16)}}
VAL = Path('/cfs/datasets/course-llm-pretrain/val')
MANIFEST = PREV/'data/baseline/validation_rows.csv'
LIBRARY = PREV/'probe_reduce.so'
NO_BIAS = np.zeros((6, 12), dtype=np.float64)
TRAIN_STEP = 3815
PARTIAL_SHA = '82965c3ed6b0fcaef3352bf8bd1c1a590b7bc189613abbc6c8aa02321b1e6db0'


def pairs(indices):
    return [[i, i+16] for i in indices]


def resolve(mode):
    if mode == 'partial47172':
        base = Path.home()/'checkpoints/assignment-3/rope_01b/trajectory-47172'
        return base/'rope_0.1b_partial_seed42_3815steps_47172.pt'
    paths = sorted((HERE/'runs'/mode).glob('*/final.pt'))
    if len(paths) != 1:
        raise RuntimeError(f'{mode}: expected exactly one runs/{mode}/*/final.pt, found {paths}')
    return paths[0]


def training_mode(mode):
    return 'partial' if mode == 'partial47172' else mode


class Forward:
    def __init__(self, mode):
        self.active, self.d = MODES[mode]
        self.gain = (128/self.d)**0.25
        self.mask = torch.tensor([i in self.active for i in PLANES])
        self.planes = [PLANES if l == 3 else self.active for l in range(6)]
        self.nfreq = list(map(len, self.planes))

    def rotate(self, x, c, s, nf):
        if nf == 16:
            return ORIGINAL_ROTATE(x, c, s, 16)
        assert nf == len(self.active)
        c = torch.where(self.mask, c*self.gain, 1.)
        s = torch.where(self.mask, s*self.gain, 0.)
        return ORIGINAL_ROTATE(x, c, s, 16)

    def row(self, model, tokens, chosen, reducer):
        # nf controls rotation only. Always retain A, B and sum |C| for all 16 planes.
        def reduce_all(q, k, left, nf):
            return reducer(q, k, left, 16)
        with patch.object(p, 'rotate', self.rotate), patch.object(p, 'rolling', reduce_all):
            return p.row_pass(model, tokens, chosen, self.nfreq, NO_BIAS)


ORIGINAL_ROTATE = p.rotate


def small_reference(q, k, left, nf):
    """Small-input test without the cluster .so. Never used to collect measurements."""
    assert nf == 16 and len(q) < 1024
    q, k = q.astype(np.float64), k.astype(np.float64)
    def summed(x):
        cumulative = np.concatenate((np.zeros_like(x[:1]), np.cumsum(x, axis=0)))
        return (cumulative[1:] - cumulative[left])[:,np.arange(12)//3]
    u, v = q[..., :16], q[..., 16:32]
    w = summed(k)
    a, b = w[..., :16], w[..., 16:32]
    c = np.hypot(u,v) * summed(np.hypot(k[..., :16], k[..., 16:32]))
    return np.concatenate([u*a+v*b, u*b-v*a, c, q*w, np.abs(q)*summed(np.abs(k))], -1).sum(0)


def crosscheck(mode, path):
    """Compare independent FP32 probing to every training-network layer on a 525-token input."""
    torch.manual_seed(42)
    args = model_args_01b(training_mode(mode))
    args.vocab_size, args.embed_dim, args.inter_dim = 151, 64, 176
    net = Transformer(args).eval()
    reference = ref.Transformer(ref.ModelArgs(151,64,176,12,4,128,32,6,100000)).eval()
    reference.load_state_dict(net.state_dict(), strict=True)
    torch.testing.assert_close(reference.rotary_emb.inv_freq, net.rotary_emb.inv_freq, atol=0, rtol=0)
    t = 525
    tokens = torch.randint(0, 151, (1, t))
    records = {'q': [], 'k': []}
    tables = []

    def record(key):
        def capture(module, inputs, output):
            records[key].append(output[0].transpose(0, 1).contiguous())
        return capture

    def positions(module, inputs, kwargs):
        assert not module.use_alibi and module.alibi_slopes is None and kwargs['power_bias'] is None
        tables.append(kwargs['position_embeddings'])

    for layer in net.layers:
        layer.attn.register_forward_pre_hook(positions, with_kwargs=True)
        layer.attn.q_norm.register_forward_hook(record('q'))
        layer.attn.k_norm.register_forward_hook(record('k'))
    net(input_ids=tokens)
    assert len(tables) == 6
    pos = torch.arange(t)
    c, s = reference.rotary_emb(pos[:,None])
    angles = pos[:,None] * torch.tensor(p.THETA, dtype=torch.float32)
    max_err = 0.
    for l, (ct, st) in enumerate(tables):
        gain = 1. if l == 3 else path.gain
        active = torch.tensor([i in path.planes[l] for i in PLANES])
        for actual, expected in zip((ct[0],st[0]), (torch.where(active,angles.cos()*gain,1.),
                                                   torch.where(active,angles.sin()*gain,0.))):
            torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)
        for seq in records.values():
            x = seq[l]
            rot = path.rotate(x, c, s, path.nfreq[l])
            target = ORIGINAL_ROTATE(x, ct[0,:,None,:], st[0,:,None,:], 16)
            max_err = max(max_err, (rot-target).abs().max().item())
    assert max_err < 1e-5
    chosen = [dict(m=i,n=i) for i in range(t)]
    reducer = p.rolling if LIBRARY.is_file() else small_reference
    out = path.row(reference, tokens[0].numpy(), chosen, reducer)
    errors = {}
    for key in records:
        truth = torch.stack(records[key], 1).numpy()
        errors[key+'_rel_l2'] = float(np.linalg.norm(out[key]-truth)/np.linalg.norm(truth))
    assert max(errors.values()) < 5e-5, errors
    for l in (0, 3):
        low = np.maximum(0, np.arange(t,dtype=np.int64)-512) if l == 0 else np.zeros(t,dtype=np.int64)
        dense = small_reference(out['q'][:,l], out['k'][:,l], low, 16)
        np.testing.assert_allclose(out['sums'][l], dense, rtol=1e-9, atol=1e-6)
    errors['max_rotated_vector_error'] = max_err
    print(mode, 'FP32 crosscheck', errors, flush=True)
    return errors


def load(mode, path):
    file = resolve(mode)
    ck = torch.load(file, map_location='cpu', weights_only=True, mmap=True)
    recipe = ck['training']
    assert ck['rope_mode'] == training_mode(mode) and ck.get('step', TRAIN_STEP) == TRAIN_STEP
    expected = dict(seed=42, data_seed=42, steps=TRAIN_STEP, rope_dim=32, rope_theta=100000,
                    seq_len=16384, global_batch=32, world_size=4)
    assert all(recipe[k] == value for k,value in expected.items()), recipe
    if mode != 'partial47172':
        assert recipe['local_active_pairs'] == pairs(path.active)
        assert recipe['frequency_denominator'] == 32 and recipe['swa_window'] == 512
        assert recipe['rope_dim_by_layer'] == [2*n for n in path.nfreq]
        assert recipe['local_divisor_squared'] == path.d and recipe['local_qk_gain'] == path.gain
        assert recipe['local_nope_divisor_squared'] == recipe['global_divisor_squared'] == 128
        assert not recipe['alibi_layers'] and not any(recipe['alibi_slopes'])
    assert all(t.dtype == torch.float32 for t in ck['model'].values())
    del ck
    net, info = p.load_checkpoint(training_mode(mode),file)
    if mode == 'partial47172':
        assert info['sha256'] == PARTIAL_SHA
    metadata = dict(mode=mode, steps=TRAIN_STEP, checkpoint_sha256=info['sha256'],
                    checkpoint=str(file), training=recipe, frequencies=p.THETA.tolist(),
                    local_active_pairs=pairs(path.active), active_pairs_by_layer=list(map(pairs,path.planes)),
                    local_divisor_squared=path.d, local_qk_gain=path.gain, global_divisor_squared=128,
                    local_nope_divisor_squared=128, measured_pairs=pairs(PLANES), nfreq=path.nfreq,
                    qk_precision='FP32', aggregation_precision='FP64', alibi=False,
                    full_layer=4, local_max_distance=512, torch_version=str(torch.__version__),
                    statistics='Pre-rotation, post-QK RMSNorm, before gains. Raw sums, not means.',
                    columns=['sum_A[16]','sum_B[16]','sum_C[16]','sum_qk[128]','sum_abs_qk[128]'])
    return net, metadata


def measure(mode, path, tests):
    if not LIBRARY.is_file():
        raise FileNotFoundError(LIBRARY)
    model, metadata = load(mode,path)
    xs, data_info = p.dataset(VAL)
    hashes = {s:data_info[s]['sha256'] for s in xs}
    assert hashes == json.loads((PREV/'metrics/baseline.json').read_text())['validation_sha256']
    with MANIFEST.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 32
    metadata.update(validation_sha256=hashes, rows=rows, validation_rows_sha256=p.digest(MANIFEST),
                    tokens=32*p.L, tests=tests, reducer_sha256=p.digest(LIBRARY))
    sums = np.empty((32,6,12,304), dtype=np.float64)
    counts = np.empty((32,6,2), dtype=np.int64)
    for j,(source,r) in enumerate(p.schedule()[:32]):
        tick = time.monotonic()
        row = rows[j]
        assert (source,r,p.L) == (row['source'],int(row['row']),int(row['input_tokens']))
        out = path.row(model, xs[source][r], [dict(m=0,n=0)], p.rolling)
        sums[j], counts[j] = out['sums'], out['count']
        assert len(out['edges'])-1 == int(row['n_segments'])
        assert np.all(counts[j,[0,1,2,4,5],0] == int(row['local_pairs']))
        assert counts[j,3,0] == int(row['global_pairs'])
        print(mode,j+1,source,r,round(time.monotonic()-tick,2),'seconds',flush=True)
    pairs_per_head = counts[:,:,0].sum(0).tolist()
    assert pairs_per_head == [195817384]*3 + [658159463] + [195817384]*2
    metadata['visible_pairs_per_head'] = pairs_per_head
    vals = sums/counts[:,:,0,None,None]
    assert np.isfinite(vals).all()
    np.testing.assert_allclose(vals[...,0:16], vals[...,48:64]+vals[...,64:80], rtol=1e-9,atol=1e-9)
    assert (np.hypot(vals[...,:16], vals[...,16:32]) <= vals[...,32:48]+1e-9).all()
    assert (np.abs(vals[...,48:176]) <= vals[...,176:]+1e-9).all()
    folder = HERE/'amplitudes'
    folder.mkdir(exist_ok=True)
    dest = folder/(mode+'.npz')
    tmp = folder/f'.{mode}-{os.getpid()}.tmp.npz'
    np.savez_compressed(tmp, sums=sums, counts=counts, metadata=json.dumps(metadata,allow_nan=False))
    tmp.replace(dest)
    print('saved',dest,'sha256',p.digest(dest),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=tuple(MODES), nargs='?')
    parser.add_argument('--self-test',action='store_true')
    opt = parser.parse_args()
    if not (opt.self_test or opt.mode):
        parser.error('mode required for measurement')
    torch.set_num_threads(int(os.getenv('OMP_NUM_THREADS','4')))
    torch.set_num_interop_threads(1)
    with torch.inference_mode():
        tests = {}
        if LIBRARY.is_file():
            tests['max_dense_error'] = p.dense_test()
        for mode in ([opt.mode] if opt.mode else MODES):
            forward = Forward(mode)
            result = crosscheck(mode,forward)
            if not opt.self_test:
                measure(mode,forward,dict(tests,**result))
