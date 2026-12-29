"""Rebuild the three-model drop78 tables from saved measurements, without GPUs.

All aggregate values in heads.csv are per-position-pair means. In layers.csv,
these values are then averaged over heads. The two absolute contribution sums
in each block sum E[abs(q_j*k_j)] over j, not E[abs(sum_j(q_j*k_j))].
SWA aggregates contain only layers 1, 2, 3, 5 and 6. In layer_frequencies.csv,
C_mean and rho_mean average the per-head estimates. Fields prefixed pooled_
instead correspond to averaging A and B first, and illustrate phase cancellation.
"""
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent / 'swa16/data/baseline'
PARTIAL = ROOT.parent / 'sparse_swa/amplitudes/partial47172.npz'
SWA = (1, 2, 3, 5, 6)
ALL = tuple(range(16))
KEPT = tuple(i for i in ALL if i not in (7, 8))
RELEASED = (7, 8, 23, 24)
ORIGINAL = tuple(range(32, 128))
THETA = [100000.**(-i / 16) for i in ALL]
MODELS = ('drop78', 'partial47172', 'baseline')
REFERENCE_SHA = '82965c3ed6b0fcaef3352bf8bd1c1a590b7bc189613abbc6c8aa02321b1e6db0'
GROUPS = ('nope', 'released', 'original_nope')
SUM_FIELDS = tuple(group + suffix for group in GROUPS for suffix in ('_sum', '_abs_sum'))


def read(file):
    with file.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def save(name, rows):
    with (ROOT / name).open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def active(mode, layer):
    return KEPT if mode == 'drop78' and layer in SWA else ALL


def pairs(layer):
    return 658159463 if layer == 4 else 195817384


def stats(i, A, B, mean_C):
    C = math.hypot(A, B)
    assert all(map(math.isfinite, (A, B, mean_C, C))) and mean_C >= 0 and C <= mean_C + 1e-9
    phi = math.atan2(B, A)
    a = (phi if phi > 0 else phi + math.tau) / THETA[i] if C else None
    rho = C / mean_C if mean_C else None
    if C:
        assert 0 < a <= math.tau / THETA[i] and 0 <= rho <= 1 + 1e-9
        assert math.isclose(C*math.cos(a*THETA[i]), A, abs_tol=1e-9)
        assert math.isclose(C*math.sin(a*THETA[i]), B, abs_tol=1e-9)
    return C, a, rho


def baseline_arrays():
    # Only the original 96 unrotated coordinates are archived for the baseline.
    block = np.full((6, 12, 304), np.nan)
    for table, key in (('rope', 'i'), ('dims', 'j')):
        seen = set()
        for r in read(BASE / (table + '.csv')):
            l, h, n = (int(r[k]) for k in ('layer', 'head', key))
            assert r['model'] == 'baseline' and int(r['kv_head']) == h//3
            assert 1 <= l <= 6 and 0 <= h < 12 and int(r['n_pairs']) == pairs(l)
            assert (l, h, n) not in seen
            seen.add((l, h, n))
            if key == 'i':
                assert n in ALL
                A, B, mu = [float(r[k]) for k in ('A', 'B', 'mean_C')]
                C, a, rho = stats(n, A, B, mu)
                np.testing.assert_allclose([THETA[n], C, a, rho],
                                           [float(r[k]) for k in ('theta','C','a','rho')],
                                           rtol=1e-10, atol=1e-10)
                block[l-1,h,[n,n+16,n+32]] = A,B,mu
            else:
                assert n in ORIGINAL and r['group'] == 'nope'
                block[l-1,h,[48+n,176+n]] = float(r['mean_qk']),float(r['mean_abs_qk'])
        assert len(seen) == 72*(16 if key == 'i' else 96)
    return block


def read_npz(mode, file):
    with np.load(file, allow_pickle=False) as z:
        m = json.loads(str(z['metadata']))
        x, counts = z['sums'], z['counts']
    assert m['mode'] == mode and m['steps'] == 3815 and not m['alibi']
    assert m['local_max_distance'] == 512 and m['full_layer'] == 4
    assert m['local_divisor_squared'] == m['local_nope_divisor_squared'] == m['global_divisor_squared'] == 128
    assert m['local_qk_gain'] == 1 and m['tokens'] == 524288
    assert m['qk_precision'] == 'FP32' and m['aggregation_precision'] == 'FP64'
    assert m['nfreq'] == [len(active(mode,l)) for l in range(1,7)]
    assert m['active_pairs_by_layer'] == [[[i,i+16] for i in active(mode,l)] for l in range(1,7)]
    assert m['local_active_pairs'] == [[i,i+16] for i in active(mode,1)]
    np.testing.assert_allclose(m['frequencies'], THETA, rtol=1e-12, atol=0)
    if mode == 'partial47172':
        assert m['checkpoint_sha256'] == REFERENCE_SHA
    metrics = ROOT / 'metrics' / (mode+'.json')
    if metrics.is_file():
        val = json.loads(metrics.read_text())
        for key in ('checkpoint_sha256','validation_sha256'):
            assert m[key] == val[key], key
    manifest = BASE / 'validation_rows.csv'
    assert m['rows'] == read(manifest) and len(m['rows']) == 32
    assert m['validation_rows_sha256'] == hashlib.sha256(manifest.read_bytes()).hexdigest()
    assert x.shape == (32,6,12,304) and x.dtype == np.float64 and np.isfinite(x).all()
    assert counts.shape == (32,6,2) and np.issubdtype(counts.dtype, np.integer)
    for l in range(1,7):
        key = 'global_pairs' if l == 4 else 'local_pairs'
        np.testing.assert_array_equal(counts[:,l-1,0], [int(r[key]) for r in m['rows']])
        assert counts[:,l-1,0].sum() == pairs(l)
    v = x / counts[:,:,0,None,None]
    np.testing.assert_allclose(v[...,:16], v[...,48:64] + v[...,64:80], atol=1e-9, rtol=1e-10)
    assert np.all(np.hypot(v[...,:16],v[...,16:32]) <= v[...,32:48] + 1e-9)
    assert np.all(np.abs(v[...,48:176]) <= v[...,176:] + 1e-9)
    return x.sum(0) / counts.sum(0)[:,0,None,None], counts, m


def one_head(mode, layer, h, v):
    freq, dims = [], []
    label = dict(model=mode, layer=layer, head=h, kv_head=h//3)
    n = pairs(layer)
    indices = active(mode,layer)
    released = RELEASED if indices == KEPT else ()
    used = [j for i in indices for j in (i,i+16)] + list(released + ORIGINAL)
    assert sorted(used) == list(range(128))
    for i in indices:
        A,B,mu = map(float,v[[i, i+16, i+32]])
        C,a,rho = stats(i,A,B,mu)
        freq.append(dict(**label, i=i, theta=THETA[i], C=C, a=a, rho=rho, mean_C=mu, A=A, B=B,
                         C_logit=C/math.sqrt(128), n_pairs=n))
    for j in released + ORIGINAL:
        qk, ab = map(float,v[[48+j,176+j]])
        assert math.isfinite(qk) and math.isfinite(ab) and abs(qk) <= ab+1e-9
        dims.append(dict(**label,j=j,mean_qk=qk,mean_abs_qk=ab,
                         group='released' if j in released else 'nope',n_pairs=n))
    peak = max(freq, key=lambda r:r['C'])
    entry = dict(**label,n_pairs=n,peak_i=peak['i'],peak_C=peak['C'],sum_C=math.fsum(r['C'] for r in freq),
                 peak_a=peak['a'],peak_rho=peak['rho'],n_freq=len(freq),n_nope=len(dims))
    for prefix,group in zip(GROUPS, (None,'released','nope')):
        sub = [r for r in dims if group is None or r['group']==group]
        entry[prefix+'_sum'] = math.fsum(r['mean_qk'] for r in sub)
        entry[prefix+'_abs_sum'] = math.fsum(r['mean_abs_qk'] for r in sub)
    for suffix in ('_sum','_abs_sum'):
        assert math.isclose(entry['nope'+suffix],entry['released'+suffix]+entry['original_nope'+suffix],abs_tol=1e-9)
    return freq,dims,entry


def avg(rows,k):
    return math.fsum(r[k] for r in rows)/len(rows)


def aggregate(mode,layer,hs,fs,ds):
    """Lines tagged SWA summarize 60 heads. Per-layer lines summarize 12."""
    def include(r):
        return r['model']==mode and (r['layer'] in SWA if layer=='SWA' else r['layer']==layer)
    heads = list(filter(include,hs))
    assert len(heads) == (60 if layer=='SWA' else 12)
    count = heads[0]['n_pairs']
    assert all(e['n_pairs']==count for e in heads)
    labels = dict(model=mode,layer=layer,head_count=len(heads),n_pairs=count,head_pairs=count*len(heads))
    by_i,by_j = {},{}
    for r in filter(include,fs):
        by_i.setdefault(r['i'],[]).append(r)
    for r in filter(include,ds):
        by_j.setdefault(r['j'],[]).append(r)
    wins=Counter(h['peak_i'] for h in heads)
    freqs,dims=[],[]
    for i,part in by_i.items():
        assert len(part)==len(heads)
        A,B,mu = [avg(part,k) for k in ('A','B','mean_C')]
        C,a,rho = stats(i,A,B,mu)
        freqs.append(dict(**labels,i=i,theta=THETA[i],heads_peak=wins[i],C_mean=avg(part,'C'),
                          C_logit_mean=avg(part,'C_logit'),rho_mean=avg(part,'rho'),mean_C=mu,
                          pooled_C=C,pooled_a=a,pooled_rho=rho))
    for j,part in by_j.items():
        assert len(part)==len(heads)
        dims.append(dict(**labels,j=j,group=part[0]['group'],mean_qk=avg(part,'mean_qk'),
                         mean_abs_qk=avg(part,'mean_abs_qk')))
    peak=max(freqs,key=lambda r:r['C_mean'])
    result = dict(**labels,peak_i=peak['i'],peak_C=peak['C_mean'],sum_C=avg(heads,'sum_C'),
                  mean_head_peak_C=avg(heads,'peak_C'),most_common_peak_i=min(wins,key=lambda i:(-wins[i],i)),
                  n_freq=len(by_i),n_nope=len(by_j))
    result.update({field:avg(heads,field) for field in SUM_FIELDS})
    result.update({f'heads_peak_{i}':wins[i] for i in ALL})
    for i in ALL:
        result[f'C{i}_fraction']=math.fsum(r['C_mean'] for r in freqs if r['i']==i)/result['sum_C']
    assert math.isclose(math.fsum(result[f'C{i}_fraction'] for i in ALL),1., abs_tol=1e-10)
    assert math.isclose(math.fsum(r['mean_qk'] for r in dims),result['nope_sum'], abs_tol=1e-9)
    return result,freqs,dims


def main():
    new,nc,nm = read_npz('drop78',ROOT/'amplitudes/drop78.npz')
    old,oc,om = read_npz('partial47172',PARTIAL)
    np.testing.assert_array_equal(nc,oc)
    assert nm['validation_sha256']==om['validation_sha256']
    assert nm['checkpoint_sha256']!=om['checkpoint_sha256']
    models = {'drop78':new,'partial47172':old,'baseline':baseline_arrays()}
    fs,ds,hs,ls,lf,ld = [],[],[],[],[],[]
    for mode in MODELS:
        for l in range(1,7):
            for h in range(12):
                freq,dims,head = one_head(mode,l,h,models[mode][l-1,h])
                fs.extend(freq)
                ds.extend(dims)
                hs.append(head)
        for layer in (*range(1,7),'SWA'):
            summary,frequencies,dimensions = aggregate(mode,layer,hs,fs,ds)
            ls.append(summary)
            lf.extend(frequencies)
            ld.extend(dimensions)
            if layer=='SWA':
                print(mode,'SWA peaks', {i:summary[f'heads_peak_{i}'] for i in ALL if summary[f'heads_peak_{i}']},
                      'mean sum_C',summary['sum_C'],'mean released_sum',summary['released_sum'])
    assert (len(fs),len(ds),len(hs),len(ls))==(3336,20976,216,21)
    assert 2*len(fs)+len(ds)==216*128
    assert sum(r['group']=='released' for r in ds)==240
    assert sum(h['peak_i']==7 and h['layer'] in SWA and h['model']=='baseline' for h in hs)==55
    assert sum(h['peak_i']==7 and h['layer'] in SWA and h['model']=='partial47172' for h in hs)==49
    for filename,rows in [('frequencies.csv',fs),('dims.csv',ds),('heads.csv',hs),('layers.csv',ls),
                          ('layer_frequencies.csv',lf),('layer_dims.csv',ld)]:
        save(filename,rows)
        print(filename,len(rows))


if __name__=='__main__':
    main()
