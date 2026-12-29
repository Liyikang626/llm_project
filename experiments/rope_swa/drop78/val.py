"""Audit the logged 3815-step run and compare the five final evaluations in identical row order."""
import csv, json, math, hashlib
from pathlib import Path
import numpy as np
from summarize import ROOT as R, read, save, KEPT
models=['partial47172','baseline','drop78','partial47172_frozen78','baseline_frozen78']
names=['climbmix','megamath-web-pro','swallowcode-v2']
ns=[128,64,64]
steps=[*range(200,3801,200),3815]
ref=R.parent/'sparse_swa'
def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()
def evaluate(m):
    f=R/'metrics'/(m+'.csv')
    meta=json.loads(f.with_suffix('.json').read_text())
    assert meta['model']==m and meta['rows_sha256']==digest(f)
    assert meta['rope_mode']==('partial' if m in models[:2] else 'drop78')
    assert (meta['rows'],meta['valid_tokens'],meta['seq_len'],meta['world_size'])==(256,4189795,16384,4)
    assert meta['validation_sha256']==json.loads((ref/'metrics/partial47172.json').read_text())['validation_sha256']
    if m!='drop78':
        old=m.split('_')[0]
        source=json.loads((ref/'metrics'/(old+'.json')).read_text())
        assert meta['checkpoint_sha256']==source['checkpoint_sha256']
    else:
        assert meta['steps']==3815 and meta['seed']==42
    records=read(f)
    assert [(u['source'],int(u['row'])) for u in records]==[(k,i) for k,n in zip(names,ns) for i in range(n)]
    nll=np.array([float(r['nll_sum']) for r in records])
    nt=np.array([int(r['valid_tokens']) for r in records])
    assert nt.sum()==4189795 and np.isfinite(nll).all() and (nll>0).all() and (nt>0).all()
    np.testing.assert_allclose(nll/nt,[float(r['val_loss']) for r in records],rtol=1e-12)
    assert abs(nll.sum()/nt.sum()-meta['val_loss'])<1e-12
    start=0
    for s,n in zip(names,ns):
        part=slice(start,start+n)
        assert abs(nll[part].sum()/nt[part].sum()-meta['by_source'][s]['val_loss'])<1e-12
        start+=n
    return nt,nll,meta
def history():
    f,=(R/'runs/drop78').glob('*/train.jsonl')
    recipe=json.loads((f.parent/'recipe.json').read_text())
    opts=dict(rope_mode='drop78',rope_dim=32,rope_theta=100000,seed=42,data_seed=42,steps=3815,
              seq_len=16384,global_batch=32,world_size=4,microbatch=2,grad_accum=4,warmup=382,
              peak_lr=.01,min_lr=3e-5,rope_dim_by_layer=[28]*3+[32]+[28]*2,frequency_denominator=32,
              local_active_pairs=[[i,i+16] for i in KEPT],local_divisor_squared=128,local_qk_gain=1,
              local_nope_divisor_squared=128,global_divisor_squared=128,swa_window=512,
              alibi_layers=[],alibi_slopes=[0]*12)
    for k,v in opts.items():assert recipe[k]==v,(k,recipe[k],v)
    entries=[json.loads(r) for r in f.read_text().splitlines()]
    assert len(entries)==3815
    assert all(r['step']==j and r['train/total_input_tokens']==j*524288 and all(math.isfinite(v) for v in r.values()) for j,r in enumerate(entries,1))
    alt,=(ref/'runs/i7_d4').glob('*/train.jsonl')
    assert [r['train/lr'] for r in entries]==[json.loads(r)['train/lr'] for r in alt.read_text().splitlines()]
    vals={u['step']:u['val/loss'] for u in entries if 'val/loss' in u}
    assert list(vals)==steps
    prior=read(ref/'curves/all_val_loss.csv')
    assert [int(z['step']) for z in prior]==steps
    combined=[];chart=[]
    for row,s in zip(prior,steps):
        v=vals[s]
        combined.append(dict(**row,drop78=v))
        b=float(row['baseline']);p=float(row['partial47172'])
        chart.append(dict(step=s,baseline=b,partial47172=p,drop78=v,
                    delta_vs_baseline=v-b,delta_vs_partial47172=v-p))
    save('all_val_loss.csv',combined)
    save('history.csv',chart)
    print('Verified training and learning rate schedule',f.parent.name, 'final training log',vals[3815])
    return vals[3815]
def main():
    logged=history()
    data=[evaluate(m) for m in models]
    counts=data[0][0]
    for c,_,_ in data:np.testing.assert_array_equal(c,counts)
    assert abs(logged-data[2][2]['val_loss'])<2.e-5
    nll=np.stack([e[1] for e in data],axis=1)
    # Resample complete rows within each source. Use identical indices across models.
    rng=np.random.default_rng(42)
    numer=np.zeros((10000,len(data)))
    denom=np.zeros(10000)
    start=0
    boot=[]; raw=[]; pairs=[]; rows=[]
    for s,n in zip(names,ns):
        ix=rng.integers(start,start+n,(10000,n))
        part=nll[ix].sum(1)
        weight=counts[ix].sum(1)
        numer+=part;denom+=weight
        boot.append(part/weight[:,None]);raw.append((nll[start:start+n],counts[start:start+n]))
        start+=n
    assert np.isfinite(numer).all() and (denom>0).all()
    boot.append(numer/denom[:,None]);raw.append((nll,counts))
    for j,m in enumerate(models):
        vals=[v.sum(axis=0)[j]/n.sum() for v,n in raw]
        rows.append(dict(model=m,val_loss=vals[-1],climbmix=vals[0],megamath=vals[1],swallowcode=vals[2],
                         checkpoint_sha256=data[j][2]['checkpoint_sha256'],token_count=counts.sum()))
    for i,j in [(2,0),(2,1),(3,0),(4,1),(2,3),(2,4),(0,1)]:
        for name,draws,(v,n) in zip(names+['all'],boot,raw):
            d=v[:,i]-v[:,j]
            low,hi=np.percentile(draws[:,i]-draws[:,j],[2.5,97.5])
            row=dict(model=models[i],reference=models[j],source=name,delta=d.sum()/n.sum(),
                     low95=low,high95=hi,rows=len(n),rows_lower=int((d<0).sum()),rows_tied=int((d==0).sum()))
            pairs.append(row)
            if name=='all':print(row)
    save('validation.csv',rows)
    save('paired.csv',pairs)
    for item in rows:print(item['model'],item['val_loss'])
    if (R/'amplitudes/drop78.npz').exists():
        with np.load(R/'amplitudes/drop78.npz',allow_pickle=False) as z:
            meta=json.loads(str(z['metadata']))
            assert meta['checkpoint_sha256']==rows[2]['checkpoint_sha256']
            assert meta['validation_sha256']==data[2][2]['validation_sha256']
            assert meta['rows']==read(ref/'references/validation_rows.csv')
            print('Model and validation manifest matched the probe.')
if __name__=='__main__':main()
