"""Prefix NLL interventions for the 0.8B checkpoint. CPU FP32, FP64 token sums.

python -Bu intervene.py SHARD NSHARDS
python -Bu intervene.py --self-test

Layers are one-based, query heads and frequencies zero-based. Zeroing a head
removes its gated values before the output projection. Disabling a rotation
keeps both content coordinates and the normal scaling. Only the selected query
heads take the modified output, even when their KV head is shared.
"""
import argparse
import csv
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
BASE = HERE if (HERE/'collect.py').is_file() else HERE.parent/'rope08'
sys.path.insert(0, str(BASE))
import collect as p
from samples import EOD

PREFIX = 2048
CHECKPOINT_SHA = '3e97238bd463a398ca2704fb74050ef938b8ad48d125504c7fd094ddbb3d6d97'


@dataclass(frozen=True)
class Intervention:
    layer: int = 0
    heads: tuple = ()
    i: int = None

    @property
    def action(self):
        if not self.heads:
            return 'baseline'
        return 'zero' if self.i is None else 'no_rotation'

    @property
    def name(self):
        if not self.heads:
            return self.action
        q = f'Q{self.heads[0]:02d}'
        if len(self.heads) > 1:
            q += f'-{self.heads[-1]:02d}'
        return f'{self.action}_L{self.layer:02d}{q}' + ('' if self.i is None else f'_i{self.i}')


CASES = (
    Intervention(),
    *(Intervention(5, (h,)) for h in range(18,24)),
    *(Intervention(2, (h,)) for h in range(18,24)),
    Intervention(2, (20, 21, 22, 23)),
    Intervention(2, (18, 19)),
    Intervention(2, tuple(range(6, 12))),
    Intervention(7, (9,)),
    Intervention(13, (2,)),
    Intervention(18, tuple(range(6, 12))),
    Intervention(5, tuple(range(18,24))),
    Intervention(5, (18,), 7),
    Intervention(2, (20, 21, 22, 23), 7),
    Intervention(5, (18,), 4),
    Intervention(2, (20, 21, 22, 23), 0),
)
FORKS = {a.layer for a in CASES if a.layer}


def digest(path):
    sha = hashlib.sha256()
    with path.open('rb') as f:
        for buf in iter(lambda: f.read(1024*1024), b''):
            sha.update(buf)
    return sha.hexdigest()


def inputs():
    meta = json.loads((BASE/'data/metadata.json').read_text())
    if (meta['args'] != asdict(p.ARGS) or meta['sha256'] != CHECKPOINT_SHA
            or meta['global_layers'] != [4, 8, 12, 16, 20] or meta['local_max_distance'] != 512):
        raise ValueError('Unexpected reference metadata')
    if digest(p.CHECKPOINT) != CHECKPOINT_SHA:
        raise ValueError('Checkpoint digest differs from the 0.8B study')
    data, manifest = p.dataset(p.VAL)
    for source in data:
        expected = meta['validation_sha256'][source]
        if manifest[source]['sha256'] != expected or digest(p.VAL/(source+'.bin')) != expected:
            raise ValueError(f'Invalid validation file: {source}')
    rows = [(j, source, row) for j, (source, row) in enumerate(p.schedule()[:32]) if row < 4]
    if len(rows) != 12 or {(s, r) for _, s, r in rows} != {(s, r) for s in data for r in range(4)}:
        raise ValueError('Unexpected validation schedule')
    return p.load(p.CHECKPOINT), data, rows, meta


def gated_heads(block, h, layer, context, unrotate=None):
    edges, c, s = context
    if unrotate is not None:
        # Temporary counterfactual. Only selected heads will be spliced back.
        c, s = c.clone(), s.clone()
        c[..., unrotate], s[..., unrotate] = 1., 0.
    z = block.attn_norm(h)
    a = block.attn
    q = a.q_norm(a.q_proj(z).reshape(-1, 24, 128))
    k = a.k_norm(a.k_proj(z).reshape(-1, 4, 128))
    v = a.v_proj(z).reshape(-1, 4, 128)
    out = p.attention(p.rotate(q, c, s), p.rotate(k, c, s), v, edges, layer % 4 == 0)
    return (out * torch.sigmoid(a.g_proj(z))).reshape(-1, 24, 128)


def finish(block, h, gated):
    h = h + block.attn.o_proj(gated.flatten(1))
    return h + block.mlp(block.mlp_norm(h))


def logits(net, ids, edges):
    """Cache exact baseline inputs and pre-projection outputs only at edited blocks."""
    positions = np.arange(len(ids), dtype=np.int64) - np.repeat(edges[:-1], np.diff(edges))
    context = (edges, *net.rotary_emb(torch.from_numpy(positions[:, None])))
    cache = {}
    for case in CASES:
        if case.layer == 0:
            h = net.embed(ids)
        else:
            h, original = cache[case.layer]
            block = net.layers[case.layer-1]
            gated = original.clone()
            if case.i is None:
                gated[:, case.heads, :] = 0.
            else:
                alt = gated_heads(block, h, case.layer, context, case.i)
                gated[:, case.heads, :] = alt[:, case.heads, :]
                del alt
            h = finish(block, h, gated)
        # Recompute every layer downstream of the intervention in the original order.
        for layer in range(case.layer+1, len(net.layers)+1):
            block = net.layers[layer-1]
            gated = gated_heads(block, h, layer, context)
            if case.layer == 0 and layer in FORKS:
                cache[layer] = (h, gated)
            h = finish(block, h, gated)
        yield case, net.lm_head(net.norm(h))


def evaluate(net, tokens):
    # The first 2048 inputs predict positions 1..2048. EOD is a valid target,
    # but its outgoing prediction crosses a document boundary and is excluded.
    ids = torch.tensor(tokens[:-1], dtype=torch.long)
    labels = torch.tensor(tokens[1:], dtype=torch.long).masked_fill(ids == EOD, -100)
    valid = int((labels != -100).sum())
    edges = p.segments(tokens[:-1])
    if valid < 1 or valid != len(ids) - int(np.sum(tokens[:-1] == EOD)):
        raise ValueError('Invalid target mask')
    rows = []
    for case, scores in logits(net, ids, edges):
        nll = float(F.cross_entropy(scores, labels, reduction='none').sum(dtype=torch.float64))
        del scores
        if not np.isfinite(nll) or nll < 0:
            raise FloatingPointError(f'Invalid NLL in {case.name}')
        if not rows:
            baseline = nll
        rows.append(dict(mode=case.name, action=case.action, layer=case.layer or '',
                         heads=' '.join(map(str, case.heads)), i='' if case.i is None else case.i,
                         input_tokens=len(ids), n_segments=len(edges)-1, valid_tokens=valid,
                         nll_sum=nll, val_loss=nll/valid, delta_nll=nll-baseline,
                         delta_loss=(nll-baseline)/valid))
        print(case.name, 'delta_loss', rows[-1]['delta_loss'], flush=True)
    return rows


def reference_logits(net, ids, edges, case):
    """Test oracle. Run each document independently from layer 1 with dense attention."""
    from unittest.mock import patch
    plain = p.ref.scaled_dot_product_attention
    result = []
    for start, end in zip(edges[:-1], edges[1:]):
        layer = 0

        def intervene(q, k, v, mask):
            nonlocal layer
            layer += 1
            if layer != case.layer:
                return plain(q, k, v, mask)
            if case.i is None:
                out = plain(q, k, v, mask)
                out[:, case.heads] = 0
                return out
            # Duplicate shared keys *before* applying the inverse rotation to
            # avoid changing any other query in the same GQA group.
            q = q.clone()
            k = k.repeat_interleave(6, 1)
            v = v.repeat_interleave(6, 1)
            i = case.i
            angle = torch.arange(end-start).float() * (100000.**(-i/16))
            for x in (q, k):
                a, b = x[:, case.heads, :, i], x[:, case.heads, :, i+16]
                x[:, case.heads, :, i] = a*angle.cos() + b*angle.sin()
                x[:, case.heads, :, i+16] = b*angle.cos() - a*angle.sin()
            return plain(q, k, v, mask)

        with patch.object(p.ref, 'scaled_dot_product_attention', intervene):
            z = net(input_ids=ids[None, start:end],
                    position_ids=torch.arange(end-start)[None, :])
        if layer != len(net.layers):
            raise RuntimeError('Missing attention during reference test')
        result.append(z[0])
    return torch.cat(result)


def self_test():
    """No real weights or data required. Cover every intervention and a document reset."""
    torch.manual_seed(42)
    net = p.ref.Transformer(p.ref.ModelArgs(151, 48, 80, 24, 4, 128, 32, 20, 100000)).eval()
    ids = torch.randint(0, 151, (27,))
    packed = ids.numpy().copy()
    packed[9] = EOD
    edges = p.segments(packed)
    errors = []
    for case, got in logits(net, ids, edges):
        expected = reference_logits(net, ids, edges, case)
        torch.testing.assert_close(got, expected, atol=2e-5, rtol=2e-5)
        errors.append(float((expected-got).abs().max()))
        if case.action == 'baseline':
            base = got
        elif torch.equal(got, base):
            raise ValueError(f'Ineffective test intervention {case.name}')
    print('self-test', len(errors), 'cases, max_abs_logit_error', max(errors), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('shard', type=int, nargs='?')
    parser.add_argument('nshards', type=int, nargs='?')
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(int(os.getenv('OMP_NUM_THREADS', '12')))
    torch.set_num_interop_threads(1)
    if args.self_test:
        self_test()
        return
    if args.shard is None or args.nshards is None or not 0 <= args.shard < args.nshards <= 12:
        parser.error('Expected SHARD NSHARDS with 0 <= SHARD < NSHARDS <= 12')
    net, data, rows, meta = inputs()
    out = HERE/'intervention'
    out.mkdir(exist_ok=True)
    for j in range(args.shard, len(rows), args.nshards):
        order, source, row = rows[j]
        start = time.monotonic()
        print(j, source, row, flush=True)
        records = evaluate(net, data[source][row, :PREFIX+1])
        fields = dict(order=order, source=source, row=row, checkpoint_sha256=CHECKPOINT_SHA,
                      validation_sha256=meta['validation_sha256'][source],
                      script_sha256=digest(Path(__file__)), torch_version=str(torch.__version__))
        dest = out/f'row_{j:03d}.csv'
        tmp = dest.with_suffix(f'.tmp.{os.getpid()}.csv')
        with tmp.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=[*fields, *records[0]])
            writer.writeheader()
            writer.writerows({**fields, **result} for result in records)
        tmp.replace(dest)
        print('saved', dest, 'seconds', round(time.monotonic()-start, 2), flush=True)


if __name__ == '__main__':
    with torch.inference_mode():
        main()
