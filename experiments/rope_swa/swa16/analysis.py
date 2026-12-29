"""Validate and tabulate SWA16. No access to model weights or the training cluster is needed."""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parent
METRICS = ROOT / 'metrics'
DATA = ROOT / 'data'
B, P, N, A = MODES = ('baseline', 'partial', 'swa16_nope', 'swa16_alibi')
SOURCES = {'climbmix': 128, 'megamath-web-pro': 64, 'swallowcode-v2': 64}
SEED, REPS = 42, 10000
STEPS = [*range(200, 3801, 200), 3815]
THETA = np.array([100000**(-i/16) for i in range(16)])
RELEASED = [*range(8,16), *range(24,32)]
CALLS = [(N,P), (A,P), (N,B), (A,B), (A,N), (P,B)]


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write(path, cols, entries):
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(cols.split() if isinstance(cols, str) else cols)
        writer.writerows(entries)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def check(cond, name):
    if not cond:
        raise ValueError(str(name))


def match(a, b, *, atol=1.e-10):
    np.testing.assert_allclose(a, b, atol=atol, rtol=1.e-11, equal_nan=True)


def history(mode):
    if mode in (P,B):
        logs = read(METRICS/f'{mode}_history.csv')
        return {int(r['step']):float(r['val_loss']) for r in logs}
    runs = list((ROOT/'runs'/mode).glob('*/train.jsonl'))
    check(len(runs)==1, 'Use a single completed run per model')
    recipe = json.loads((runs[0].parent/'recipe.json').read_text())
    for name,val in dict(steps=3815,seed=42,data_seed=42,world_size=4,global_batch=32,
                         microbatch=2,grad_accum=4,rope_mode=mode,frequency_denominator=32,
                         rope_dim_by_layer=[16,16,16,32,16,16],swa_window=512,seq_len=16384,
                         local_active_pairs=[[i,i+16] for i in range(8)],
                         alibi_layers=([1,2,3,5,6] if mode==A else [])).items():
        check(recipe[name]==val,(mode,name))
    logs = [json.loads(line) for line in runs[0].read_text().splitlines()]
    check([r['step'] for r in logs]==list(range(1,3816)), 'step gap')
    check(logs[-1]['train/total_input_tokens']==3815*32*16384, 'token budget')
    check(all(math.isfinite(r['train/loss']) for r in logs), 'nonfinite loss')
    return {r['step']:r['val/loss'] for r in logs if 'val/loss' in r}


def losses():
    curves, matrices, identities, counts = {}, {}, {}, {}
    index = [(s,k) for s,n in SOURCES.items() for k in range(n)]
    sources = np.array([s for s,_ in index])
    for m in MODES:
        curves[m] = history(m)
        check(list(curves[m])==STEPS, f'curve {m}')
        path = METRICS/f'{m}.csv'
        meta = json.loads(path.with_suffix('.json').read_text())
        check(sha(path)==meta['rows_sha256'], f'invalid CSV hash {m}')
        records = read(path)
        check([(r['source'],int(r['row'])) for r in records]==index, f'validation order {m}')
        check(all(r['model']==m for r in records),m)
        counts[m] = np.array([int(r['valid_tokens']) for r in records])
        matrices[m] = np.array([float(r['nll_sum']) for r in records])
        match(matrices[m]/counts[m], [float(r['val_loss']) for r in records])
        for s in ['all', *SOURCES]:
            q = sources==s if s!='all' else np.ones(len(index),bool)
            summary = meta['by_source'][s] if s!='all' else meta
            check(summary['valid_tokens']==counts[m][q].sum(), (m,s,'tokens'))
            match(matrices[m][q].sum()/counts[m][q].sum(), summary['val_loss'])
        print(m,'history',curves[m][3815], 'reload',meta['val_loss'])
        identities[m] = meta['validation_sha256']
        check(identities[m]==identities[B] and np.array_equal(counts[m],counts[B]),'unpaired records')
        check(meta['rows']==256 and meta['world_size']==4 and meta['seq_len']==16384,m)
        probe = DATA/m/'metadata.json'
        if probe.is_file():
            check(meta['checkpoint_sha256']==json.loads(probe.read_text())['sha256'],f'checkpoint {m}')
    write(METRICS/'curves.csv', ['step',*MODES], ([step,*[curves[m][step] for m in MODES]] for step in STEPS))
    # Pair the same sampled rows across models. Resample within sources, then
    # combine NLL sums and valid counts for each replicate of the overall loss.
    rng = np.random.default_rng(SEED)
    totals, draws = {}, {}
    for s,n in SOURCES.items():
        mask = sources==s
        z = np.column_stack([counts[B],*[matrices[m] for m in MODES]])[mask]
        totals[s] = z.sum(0)
        weights = rng.multinomial(n, np.full(n,1/n), REPS)
        draws[s] = np.einsum('ki,ij->kj',weights,z,optimize=False)
        check(np.all(np.isfinite(draws[s])) and np.all(draws[s][:,0]>0),'invalid bootstrap totals')
    totals['all'] = sum(totals.values())
    draws['all'] = sum(draws.values())
    summary, comparisons = [], []
    for s in ['all',*SOURCES]:
        z, boot = totals[s], draws[s]
        ix = sources==s if s!='all' else np.ones(len(index),bool)
        summary.append([s,ix.sum(),int(z[0]),*(z[1:]/z[0])])
        for m,ref in CALLS:
            j,k = MODES.index(m)+1,MODES.index(ref)+1
            diff = (z[j]-z[k])/z[0]
            interval = np.quantile((boot[:,j]-boot[:,k])/boot[:,0], [.025,.975])
            better = np.count_nonzero(matrices[m][ix]<matrices[ref][ix])
            comparisons.append([m,ref,s,diff,*interval,better,ix.sum()])
    write(METRICS/'val_loss.csv', ['source','rows','valid_tokens',*MODES], summary)
    write(METRICS/'deltas.csv', 'model reference source delta ci_lo ci_hi better_rows rows', comparisons)
    print('Paired validation, nats per valid token')
    print((METRICS/'val_loss.csv').read_text())
    print(*(r for r in comparisons if r[2]=='all'),sep='\n')


def check_prior(mode, r, h, fixed):
    if mode not in (B,P) or not (ROOT.parent/'data/summary.csv').exists():
        return
    old = [x for x in read(ROOT.parent/'data/summary.csv') if x['model']==mode]
    for k in 'layer head i theta C a A B mean_C rho n_pairs'.split():
        match([float(x[k]) for x in r],[float(x[k]) for x in old])
    match([float(x['nope_sum']) for x in h], [float(x['rest']) for x in old[::16]])
    with np.load(ROOT.parent/'data/fixed.npz') as prev:
        np.testing.assert_array_equal(fixed['pair_id'],prev['pair_id'])
        for a,b in [('C','C'),('a','a'),('nope_sum','rest')]:
            match(fixed[a],prev[mode+'_'+b])
    print('Verified against previous report', mode)


def check_probe(mode):
    folder = DATA/mode
    meta = json.loads((folder/'metadata.json').read_text())
    r,j,h = [read(folder/f'{name}.csv') for name in ('rope','dims','heads')]
    v,p = [read(folder/file) for file in ('validation_rows.csv','pairs.csv')]
    for name in ['validation_rows.csv','pairs.csv']:
        check(read(folder/name)==read(DATA/P/name),f'different inputs {mode} {name}')
    check(len(v)==32 and len(p)==108 and sum(int(x['input_tokens']) for x in v)==524288,'samples')
    check(sum(int(x['n_segments']) for x in v)==634,'segments')
    counts = [sum(int(x[f'{a}_pairs']) for x in v) for a in ['local','global']]
    check(counts==[195817384,658159463],counts)
    check(len(h)==72 and 2*len(r)+len(j)==72*128,mode)
    check(meta['max_abs_logit_error']<1e-8 and meta['max_abs_dot_error']<1e-8,mode)
    val_path = METRICS/f'{mode}.json'
    if val_path.exists():
        check(json.loads(val_path.read_text())['checkpoint_sha256']==meta['sha256'],'Checkpoint mismatch')
    signed = np.full((6,12,128),np.nan)
    c = np.full((6,12,16),np.nan)
    for x in r+j+h:
        L,H = int(x['layer'])-1,int(x['head'])
        check(x['model']==mode and int(x['kv_head'])==H//3 and int(x['n_pairs'])==counts[L==3],mode)
        if 'i' in x:
            i = int(x['i'])
            a,b = float(x['A']),float(x['B'])
            C = math.hypot(a,b)
            match(float(x['C']),C)
            match(float(x['theta']),THETA[i],atol=1e-16)
            if C>0:
                ang = math.atan2(b,a)
                match(float(x['a']), (ang if ang>0 else ang+math.tau)/THETA[i])
                match(float(x['rho']), C/float(x['mean_C']))
            else:
                check(x['a']=='NA',x)
            c[L,H,i]=C
        if 'j' in x:
            idx = int(x['j'])
            expected = 'alibi' if mode==A and L!=3 and idx in RELEASED else 'nope'
            check(x['group']==expected, x)
            signed[L,H,idx]=float(x['mean_qk'])
            check(abs(signed[L,H,idx])<=float(x['mean_abs_qk'])+1e-9,x)
    with np.load(folder/'fixed.npz',allow_pickle=False) as file:
        f = dict(file)
    check_prior(mode,r,h,f)
    np.testing.assert_array_equal(f['pair_id'],[x['pair_id'] for x in p])
    np.testing.assert_array_equal(f['distance'],[int(x['distance']) for x in p])
    check(f['C'].shape==(108,6,12,16) and f['qk'].shape==(108,6,12,128),'shape')
    match(f['theta'],THETA,atol=1e-16)
    s = np.zeros((6,12))
    if mode==A:
        s[:]=np.array([2**(-i) for i in [1,2,3,4,5,6,7,8,.5,1.5,2.5,3.5]],dtype=np.float32)
        s[3]=0
    match(s,f['slope'])
    match(f['bias'],-f['distance'][:,None,None]*s)
    rot = np.nansum(f['C']*np.cos(THETA*(f['distance'][:,None,None,None]-f['a'])),axis=-1)
    match(f['rope_dot'],rot)
    match(f['alibi_logit'],f['alibi_qk_sum']/math.sqrt(128)+f['bias'])
    match(f['logit'],(rot+np.nansum(f['qk'],axis=3))/math.sqrt(128)+f['bias'])
    check(np.all((f['a']>0)&(f['a']<=math.tau/THETA) | np.isnan(f['a'])), 'phase')
    active = np.zeros((6,128),bool)
    for x in h:
        L,H = int(x['layer'])-1,int(x['head'])
        nf = 16 if L==3 or mode in (B,P) else 8
        active[L,:nf]=True
        active[L,16:16+nf]=True
        mask = np.zeros(128,bool)
        if mode==A and L!=3:
            mask[RELEASED]=True
        unrot = ~active[L]
        for group,key in [(mask,'alibi_qk_sum'),(unrot & ~mask,'nope_sum')]:
            match(signed[L,H,group].sum(),float(x[key]))
            match(f['qk'][:,L,H,:][:,group].sum(1),f[key][:,L,H])
        bias = -s[L,H]*float(x['mean_distance'])
        match(s[L,H],float(x['slope']))
        match(bias,float(x['mean_bias']))
        match(-s[L,H]*512,float(x['bias_512']))
        match(float(x['alibi_qk_sum'])/math.sqrt(128)+bias,float(x['alibi_logit']))
    check(np.all(np.isfinite(signed)==~active[:,None,:]) and np.all(np.isfinite(f['qk'])==~active[None,:,None,:]), 'unrotated dims')
    check(np.all(np.isfinite(c)==active[:,None,:16]) and np.all(np.isfinite(f['C'])==active[None,:,None,:16]),'rotated dims')
    print(mode,len(r),'frequency rows',len(j),'unrotated rows. Maximum logit reconstruction error',meta['max_abs_logit_error'])
    return c,f


def measurements(modes):
    rows = []
    for mode in modes:
        c, f = check_probe(mode)
        for l,coeff in enumerate(c,1):
            top = np.nanargmax(coeff,axis=-1)
            first = np.sum(coeff[:,:8])
            total = first + np.nansum(coeff[:,8:])
            rows.append([mode,l,int(f['nfreq'][l-1]),first,total,first/total,(top<8).sum(),(top==7).sum(),
                         np.sum(coeff[:,7]),np.nanargmax(np.nansum(coeff,axis=0)),np.nanmax(coeff)])
        if mode==A:
            write(DATA/'alibi_distance.csv', ['distance',*[f'H{i}' for i in range(12)]],
                  ([d,*(-d*f['slope'][0])] for d in range(513)))
    if tuple(modes)==MODES:
        write(DATA/'frequency_usage.csv','model layer frequencies sum_C_0_7 sum_C_all share_0_7 heads_peak_0_7 heads_peak_7 sum_C_7 peak_i_sum_over_heads largest_C',rows)
    for row in rows:
        print(row[0],row[1],f'{row[5]:.3%}',int(row[7]),f'{row[8]:.2f}')


def fixed_tables():
    # Per-pair CSV files, one record per model and head. Empty cells are inactive.
    files = {}
    for m in MODES:
        with np.load(DATA/m/'fixed.npz',allow_pickle=False) as file:
            files[m] = dict(file)
    cols = ['pair_id','model','layer','head','kv_head','distance','nfreq','slope',
            'nope_sum','alibi_qk_sum','bias','alibi_logit','rope_dot','logit']
    cols.extend([f'{key}_{j}' for key,n in [('C',16),('a',16),('qk',128)] for j in range(n)])
    with zipfile.ZipFile(DATA/'fixed_csv.zip','w',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        z.write(DATA/P/'pairs.csv','pairs.csv')
        z.writestr('theta.csv','i,theta\n'+''.join(f'{i},{t}\n' for i,t in enumerate(THETA)))
        for k,pid in enumerate(files[P]['pair_id']):
            buffer = io.StringIO()
            writer = csv.writer(buffer)
            writer.writerow(cols)
            for mode,f in files.items():
                for L,H in np.ndindex(6,12):
                    idx = k,L,H
                    out = [pid,mode,L+1,H,H//3,f['distance'][k],f['nfreq'][L],f['slope'][L,H]]
                    out.extend(f[name][idx] for name in cols[8:14])
                    out.extend('' if math.isnan(x) else x for key in ['C','a','qk'] for x in f[key][idx])
                    writer.writerow(out)
            z.writestr(f'{pid}.csv',buffer.getvalue())


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--probe-only',nargs='+',choices=MODES)
    parser.add_argument('--loss-only',action='store_true')
    args=parser.parse_args()
    if not args.probe_only:
        losses()
    if not args.loss_only:
        measurements(args.probe_only or MODES)
    if not args.probe_only and not args.loss_only:
        fixed_tables()
