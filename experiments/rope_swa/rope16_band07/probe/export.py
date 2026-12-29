"""Rebuild aggregate CSV files for the I frequency experiment from amplitudes/I.npz."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
LOCAL = [0, 1, 2, 4, 5]
WIDTH, N_LAYERS, N_HEADS, N_FREQ = 512, 6, 12, 16
LOCAL_U = np.arange(N_FREQ) * (7 / 15)
U = np.tile(LOCAL_U, (N_LAYERS, 1))
U[3] = np.arange(N_FREQ)
THETA = 100000. ** (-U/16)


def save(filename, records):
    target = HERE/filename
    tmp = target.with_suffix('.tmp')
    with tmp.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    tmp.replace(target)


def finite_or_blank(x):
    return float(x) if np.isfinite(x) else ''


def aggregate(sums, counts, theta, sample):
    """Compute amplitude and phase after averaging the signed coefficients."""
    if sums.shape != (32, 6, 12, 304) or counts.shape != (32, 6, 2):
        raise ValueError('Expected 32 rows, 6 layers and 12 query heads')
    if not np.isfinite(sums).all() or (counts <= 0).any():
        raise ValueError('Invalid moments or counts')
    np.testing.assert_array_equal(counts[:, LOCAL], np.repeat(counts[:, :1], 5, axis=1))
    n = counts[:, :, 0].sum(axis=0)
    pairs = {'visible': 195817384, 'common': 62479132}[sample]
    np.testing.assert_array_equal(n, [pairs, pairs, pairs, 658159463, pairs, pairs])
    m = sums.sum(axis=0) / n[:, None, None]
    A, B, mean_C = np.split(m[:, :, :48], 3, axis=-1)
    np.testing.assert_allclose(A, m[:, :, 48:64] + m[:, :, 64:80], rtol=1e-10, atol=1e-10)
    C = np.hypot(A, B)
    if (mean_C < 0).any() or (C > mean_C + 1.e-10).any():
        raise ValueError('Invalid amplitude sum')
    rho = np.divide(C, mean_C, out=np.full_like(C, np.nan), where=mean_C > 0)
    phi = np.arctan2(B, A)
    angle = theta[:, None, :]
    a = np.where(C>0, np.where(phi>0, phi, phi + 2*np.pi) / angle, np.nan)
    if np.any((a<=0) | (a>2*np.pi/angle)):
        raise ValueError('Phase is outside (0, period]')
    valid = C>0
    np.testing.assert_allclose((C * np.cos(a * angle))[valid], A[valid], atol=1.e-10)
    np.testing.assert_allclose((C * np.sin(a * angle))[valid], B[valid], atol=1.e-10)
    return dict(C=C, a=a, rho=rho, mean_C=mean_C, A=A, B=B), n


def tabulate(z, u, theta, sample):
    """Visible and common use the same trained score function; only sampling differs."""
    prefix = {'visible':'', 'common':'common_'}[sample]
    fields, n = aggregate(z[prefix+'sums'], z[prefix+'counts'], theta, sample)
    C = fields['C']
    if (C.max(-1) <= 0).any():
        raise ValueError('At least one head has no defined dominant frequency')
    order = np.argsort(-C, axis=-1, kind='stable')
    peak, second = order[:, :, 0], order[:, :, 1]
    share = C / C.sum(axis=-1, keepdims=True)
    base = dict(mode='I', window=WIDTH, sample=sample)
    freq, heads, layers, distribution = [], [], [], []
    for l, h, i in np.ndindex(C.shape):
        angle = float(theta[l, i])
        span = angle*WIDTH if l in LOCAL else ''
        geom = dict(layer=l+1, head=h, kv_head=h//3,
                    type='SWA' if l in LOCAL else 'Global')
        coef = {k: finite_or_blank(value[l,h,i]) for k,value in fields.items()}
        freq.append(dict(**base, **geom, i=i, u=u[l,i], theta=angle,
                         period=2*np.pi/angle, W_theta=span, **coef,
                         n_pairs=n[l], share=share[l,h,i], is_peak=int(i==peak[l,h])))
        if i != peak[l,h]:
            continue
        j = second[l,h]
        heads.append(dict(**base, **geom, peak_i=i, peak_u=u[l,i],
                          theta=angle, period=2*np.pi/angle, W_theta=span,
                          **coef, n_pairs=n[l], runner_up_i=j, runner_up_u=u[l,j],
                          runner_up_C=C[l,h,j], peak_fraction=share[l,h,i],
                          C15=C[l,h,15], tie=int(C[l,h,i]==C[l,h,j])))
    for group in [[k] for k in range(6)]+[LOCAL]:
        global_only = group == [3]
        hist = np.bincount(peak[group].ravel(), minlength=16)
        winning = np.flatnonzero(hist == hist.max())
        equivalent = u[group[0]]
        tags = dict(**base, layer=group[0]+1 if len(group)==1 else 'all_SWA',
                    type='Global' if global_only else 'SWA')
        layers.append(dict(**tags, heads=int(hist.sum()), mode_i='/'.join(map(str,winning)),
                           mode_u='/'.join(str(float(equivalent[i])) for i in winning),
                           mode_count=hist.max(), mean_peak_fraction=share[group].max(axis=-1).mean(),
                           **{f'i{i}':hist[i] for i in range(16)}))
        if len(group)==1:
            continue
        for i in range(16):
            ang = theta[0,i]
            distribution.append(dict(**base, i=i, u=equivalent[i], theta=ang,
                                     period=2*np.pi/ang, W_theta=WIDTH*ang,
                                     heads=hist[i], avg_C=C[LOCAL,:,i].mean(),
                                     median_C=np.median(C[LOCAL,:,i]),
                                     avg_share=share[LOCAL,:,i].mean(),
                                     median_rho=finite_or_blank(np.nanmedian(fields['rho'][LOCAL,:,i]))))
    return freq, heads, layers, distribution


def main():
    freq, heads, layers, distribution = [], [], [], []
    with np.load(HERE/'amplitudes/I.npz', allow_pickle=False) as z:
        meta = json.loads(z['metadata'].item())
        if meta['mode']!='I' or meta['full_layer']!=4 or meta['alibi'] or meta['tokens']!=524288:
            raise ValueError('Unexpected probe metadata')
        np.testing.assert_allclose(meta['frequencies_by_layer'], THETA, rtol=1e-13, atol=1e-15)
        np.testing.assert_allclose(meta['local_equivalent_indices'], LOCAL_U, rtol=1e-13, atol=1e-15)
        if meta['validation_rows_sha256'] != hashlib.sha256((HERE/'validation_rows.csv').read_bytes()).hexdigest():
            raise ValueError('Validation manifest changed')
        for k in ['counts','sums']:
            np.testing.assert_array_equal(z[k][:,3], z['common_'+k][:,3])
        for sample in ('visible','common'):
            for target, records in zip((freq,heads,layers,distribution),
                                       tabulate(z, U, THETA, sample), strict=True):
                target.extend(records)
    lookup = {(r['sample'],r['layer'],r['head']):r['peak_i'] for r in heads}
    for r in heads:
        other = 'visible' if r['sample']=='common' else 'common'
        r['same_peak_visible_common'] = int(r['peak_i']==lookup[other,r['layer'],r['head']])
    for f, records, count in [('frequencies',freq,2304),('heads',heads,144),
                              ('by_layer',layers,14),('distribution',distribution,32)]:
        if len(records)!=count:
            raise ValueError(f'Unexpected {f} row count: {len(records)}')
        save(f+'.csv', records)
    print('Local distribution across the 60 query heads')
    for r in layers:
        if r['layer']=='all_SWA':
            print(r['sample'], f"mode i={r['mode_i']} u={r['mode_u']} n={r['mode_count']}/60")
    print('Same peak under both samples:', sum(r['same_peak_visible_common'] for r in heads
                                            if r['sample']=='visible' and r['type']=='SWA'), '/60')


if __name__ == '__main__':
    main()
