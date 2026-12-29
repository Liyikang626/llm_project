"""Validate every recipe, recover the logged curves and compare the final evaluations."""
from pathlib import Path
import csv,json,hashlib,math,itertools
import numpy as np
from predictions import P,WINDOWS,tab as write
from train.grid import SWEEP as DS,recipe_grid
ORDER = tuple(WINDOWS)
CONTROL_SHA={'w512':'82965c3ed6b0fcaef3352bf8bd1c1a590b7bc189613abbc6c8aa02321b1e6db0'}
SOURCES={'climbmix':128,'megamath-web-pro':64,'swallowcode-v2':64}
STEPS=[*range(200,3801,200),3815]
def read(f):
    with (P/f).open(encoding='utf-8-sig',newline='') as g:return list(csv.DictReader(g))
def load_run(m):
    log,=(P/'runs'/m).glob('*/train.jsonl')
    spec=json.loads(log.with_name('recipe.json').read_text())

    with np.load(P/'reference/partial47172.npz') as z:
        spec0=json.loads(z['metadata'].item())['training']
    opts=dict(spec0,rope_mode=m,rope_dim_by_layer=[32]*6,frequency_denominator=32,
              local_active_pairs=[[i,i+16] for i in range(16)],local_divisor_squared=128,
              local_qk_gain=1.,global_divisor_squared=128,local_nope_divisor_squared=128,
              global_nope_divisor_squared=128,swa_window=DS[m],full_layers=[4],
              alibi_layers=[],alibi_slopes=[0.]*12)
    opts.update(recipe_grid(m))
    assert spec==opts,(m,spec,opts)
    rows=[json.loads(z) for z in log.read_text().splitlines()]
    assert len(rows)==3815 and all(r['step']==j and r['train/total_input_tokens']==524288*j
        and all(math.isfinite(v) for v in r.values()) for j,r in enumerate(rows,1))
    steps={r['step']:r['val/loss'] for r in rows if 'val/loss' in r}
    assert list(steps)==STEPS
    return list(steps.values()),[r['train/lr'] for r in rows],log.parent.name
def load_eval(m):
    name=m if m in DS else 'partial47172'
    f=P/('metrics' if m in DS else 'reference')/(name+'.csv')
    data=read(f)
    meta=json.loads(f.with_suffix('.json').read_text())
    assert meta['model']==name and meta['rows_sha256']==hashlib.sha256(f.read_bytes()).hexdigest()
    assert (meta['seq_len'],meta['rows'],meta['valid_tokens'],meta['world_size'])==(16384,256,4189795,4)
    if m in DS:assert meta['steps']==3815 and meta['rope_mode']==m and meta['seed']==42
    else:assert meta['checkpoint_sha256']==CONTROL_SHA[m] and meta['rope_mode']=='partial'
    assert [(r['source'],int(r['row'])) for r in data]==[(s,j) for s,n in SOURCES.items() for j in range(n)]
    v=np.array([float(r['nll_sum']) for r in data])
    cnt=np.array([int(r['valid_tokens']) for r in data])
    assert cnt.sum()==4189795 and np.all(cnt>0) and np.isfinite(v).all() and np.all(v>0)
    np.testing.assert_allclose(v/cnt,[float(r['val_loss']) for r in data],rtol=1e-12)
    assert abs(v.sum()/cnt.sum()-meta['val_loss'])<1e-12
    start=0
    for name,n in SOURCES.items():
        assert abs(v[start:start+n].sum()/cnt[start:start+n].sum()-meta['by_source'][name]['val_loss'])<1e-12
        start+=n
    return v,cnt,meta
def compare(nll,count):
    rng=np.random.default_rng(42)
    nb=10000
    numer=np.zeros((nb,len(ORDER)))
    denom=np.zeros(nb)
    start=0
    out=[]
    def add(source,loss,raw,nt):
        for ix,iy in itertools.permutations(range(len(ORDER)),2):
            d=raw[:,ix]-raw[:,iy]
            lo,hi=np.percentile(loss[:,ix]-loss[:,iy],[2.5,97.5])
            out.append(dict(model=ORDER[ix],reference=ORDER[iy],source=source,delta=d.sum()/nt.sum(),
                            low95=lo,high95=hi,rows=len(nt),rows_better=int((d<0).sum()),rows_tied=int((d==0).sum())))
    for name,n in SOURCES.items():
        idx=rng.integers(start,start+n,(nb,n))
        v=nll[idx].sum(axis=1)
        w=count[idx].sum(axis=1)
        numer+=v;denom+=w
        add(name,v/w[:,None],nll[start:start+n],count[start:start+n])
        start+=n
    assert np.isfinite(numer).all() and (denom>0).all()
    add('all',numer/denom[:,None],nll,count)
    write('paired.csv',out)
    return {r['model']:r for r in out if r['source']=='all' and r['reference']=='w512'}

def main():
    old=read('reference/partial47172_history.csv')
    assert [int(r['step']) for r in old]==STEPS
    trace={'w512':[float(r['val_loss']) for r in old]}
    base_lr=None
    jobs={'w512':'47172'}
    for m in DS:
        trace[m],lr,jobs[m]=load_run(m)
        if base_lr is None:base_lr=lr
        assert lr==base_lr
    write('history.csv',[dict(step=t,**{m:trace[m][j] for m in ORDER}) for j,t in enumerate(STEPS)])
    ev=[load_eval(m) for m in ORDER]
    count=ev[0][1]
    for _,cnt,meta in ev:
        np.testing.assert_array_equal(cnt,count)
        assert meta['validation_sha256']==ev[0][2]['validation_sha256']
    assert len({a[-1]['checkpoint_sha256'] for a in ev})==len(ORDER)
    tab=compare(np.stack([u[0] for u in ev],axis=1),count)
    scores=[]; checkpoints=[]
    remote=(P/'cluster_path.txt').read_text().strip()
    for m,(v,c,meta) in zip(ORDER,ev):

        assert abs(trace[m][-1]-meta['val_loss'])<2.e-5
        diff=tab.get(m,{})
        bs=[meta['by_source'][s]['val_loss'] for s in SOURCES]
        scores.append(dict(mode=m,window=WINDOWS[m],val_loss=meta['val_loss'],logged_val_loss=trace[m][-1],
                           climbmix=bs[0],megamath=bs[1],swallowcode=bs[2],
                           better_than_512_steps=sum(z<y for z,y in zip(trace[m],trace['w512'])),
                           **{key:diff.get(key,0) for key in ('delta','low95','high95','rows_better')}))
        path=(remote+'/runs/'+m+'/'+jobs[m]+'/final.pt' if m in DS else
              '~/checkpoints/assignment-3/rope_01b/trajectory-47172/'+meta['checkpoint'])
        storage='home'
        if m in DS and (P/f'checks-{m}.sha256').is_file():
            paths={k:v for v,k in (line.split() for line in (P/f'checks-{m}.sha256').read_text().splitlines())}
            file=f'runs/{m}/{jobs[m]}/final.pt'
            assert paths[file]==meta['checkpoint_sha256']
            assert paths[f'amplitudes/{m}.npz']==hashlib.sha256((P/f'amplitudes/{m}.npz').read_bytes()).hexdigest()
            # Temporary runs were promoted to the persistent project path after SHA-256 verification.
            assert path == remote+'/'+file
        checkpoints.append(dict(mode=m,window=WINDOWS[m],job_id=jobs[m],file=path,storage=storage,sha256=meta['checkpoint_sha256']))
    write('validation.csv',scores)
    write('checkpoints.csv',checkpoints)
    for r in scores:
        print(r['mode'],r['val_loss'],r['delta'],r['low95'],r['high95'])
if __name__=='__main__':main()
