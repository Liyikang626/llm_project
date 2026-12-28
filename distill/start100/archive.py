"""Lossless BF16 checkpoint relative to the public, immutable student revision.

To restore, load that revision in BF16 with tied embeddings and call restore(model, run_dir).
The base and reconstructed parameter streams are checked separately against SHA-256.
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import torch

BLOCK = 8 * 1024 * 1024


def _bytes(v):
    return v.detach().contiguous().view(-1).view(torch.uint8).cpu().numpy()


def snapshot(model):
    assert model.model.embed_tokens.weight.data_ptr() == model.lm_head.weight.data_ptr()
    assert all(x.dtype == torch.bfloat16 for x in model.parameters())
    return {name: p.detach().to('cpu', copy=True) for name, p in model.named_parameters()}


def _layout(base):
    return [[k, list(p.shape), str(p.dtype)] for k, p in base.items()]


def _decode(folder, base, meta, model=None):
    if _layout(base) != meta['layout']:
        raise ValueError('Model structure does not match the archived reference.')
    original, decoded = hashlib.sha256(), hashlib.sha256()
    with subprocess.Popen(['zstd', '-qdc', str(folder / 'weights.xor.zst')],
                          stdout=subprocess.PIPE) as proc:
        for name, p in base.items():
            src = _bytes(p)
            dst = np.empty_like(src)
            original.update(src)
            for i in range(0, len(src), BLOCK):
                x = src[i:i + BLOCK]
                delta = proc.stdout.read(len(x))
                if len(delta) != len(x):
                    raise IOError('Truncated delta file')
                np.bitwise_xor(x, np.frombuffer(delta, dtype=np.uint8), out=dst[i:i + BLOCK])
            decoded.update(dst)
            if model is not None:
                value = torch.from_numpy(dst).view(p.dtype).view(p.shape)
                model.get_parameter(name).copy_(value)
        if proc.stdout.read(1) or proc.wait() != 0:
            raise IOError('Delta frame contains excess bytes or failed to decode.')
    if original.hexdigest() != meta['base_sha256'] or decoded.hexdigest() != meta['weights_sha256']:
        raise IOError('Reference or recovered model did not match SHA-256.')


@torch.no_grad()
def restore(model, folder):
    folder = Path(folder)
    meta = json.loads((folder / 'weights.json').read_text())
    if meta['format'] != 'bf16-xor-zstd-1':
        raise ValueError('Unexpected format.')
    base = snapshot(model)
    try:
        _decode(folder, base, meta, model)
    except BaseException:
        for name, value in base.items():
            model.get_parameter(name).copy_(value)
        raise
    assert model.model.embed_tokens.weight.data_ptr() == model.lm_head.weight.data_ptr()
    return model


@torch.no_grad()
def save(model, base, folder, revision):
    folder = Path(folder)
    raw = folder / 'weights.xor.zst'
    tmp = folder / 'weights.xor.zst.part'
    if raw.exists() or (folder / 'weights.json').exists():
        raise FileExistsError(folder)
    orig, final = hashlib.sha256(), hashlib.sha256()
    count = 0
    assert list(base) == [n for n, _ in model.named_parameters()]
    with tmp.open('xb') as out, subprocess.Popen(['zstd', '-T2', '-3', '-qc'],
                                                stdin=subprocess.PIPE, stdout=out) as proc:
        for name, p in model.named_parameters():
            ref = base[name]
            assert ref.dtype == p.dtype and ref.shape == p.shape
            a, b = _bytes(ref), _bytes(p)
            orig.update(a)
            final.update(b)
            count += len(a)
            for i in range(0, len(a), BLOCK):
                proc.stdin.write(np.bitwise_xor(a[i:i + BLOCK], b[i:i + BLOCK]))
        proc.stdin.close()
        if proc.wait() != 0:
            raise IOError('Zstandard failed.')
        out.flush()
        os.fsync(out.fileno())
    tmp.replace(raw)
    meta = dict(format='bf16-xor-zstd-1', revision=revision, base_sha256=orig.hexdigest(),
                weights_sha256=final.hexdigest(), bytes=count, compressed_bytes=raw.stat().st_size,
                layout=_layout(base))
    _decode(folder, base, meta)
    tmp = folder / 'weights.json.part'
    tmp.write_text(json.dumps(meta))
    tmp.replace(folder / 'weights.json')
    return meta['compressed_bytes']


def state_hash(params, master, optimizer):
    """Compare all model parameters and AdamW states before the single-label interventions."""
    result = {}
    for name, stream in [('bf16', params), ('master', master),
                         ('moments', (optimizer.state[p][k] for p in master
                                      for k in ('step', 'exp_avg', 'exp_avg_sq')))]:
        digest = hashlib.sha256()
        for v in stream:
            digest.update(_bytes(v))
        result[name] = digest.hexdigest()
    result['lr'] = optimizer.param_groups[0]['lr']
    return result
