"""Rebuild val/loss curves and paired final comparisons from the three scale runs."""
from pathlib import Path
import csv,json,hashlib,math,itertools
import numpy as np
P=Path(__file__).resolve().parent
DS={'p64':64,'p32':32,'p16':16}
ORDER=('partial47172',*DS,'baseline')
CONTROL_SHA={'baseline':'1d47c4454d650594e918a9bd548a47c072757ccf042d5e790f2df68f1aceb384',
             'partial47172':'82965c3ed6b0fcaef3352bf8bd1c1a590b7bc189613abbc6c8aa02321b1e6db0'}
SOURCES={'climbmix':128,'megamath-web-pro':64,'swallowcode-v2':64}
STEPS=[*range(200,3801,200),3815]
def read(f):
    with (P/f).open(encoding='utf-8-sig',newline='') as g:return list(csv.DictReader(g))
def write(f,records):
    with (P/f).open('w',encoding='utf-8',newline='') as g:
        w=csv.DictWriter(g,fieldnames=list(records[0]))
        w.writeheader();w.writerows(records)
def load_run(m):
    log,=(P/'runs'/m).glob('*/train.jsonl')
    spec=json.loads(log.with_name('recipe.json').read_text())
    d=DS[m];gain=(128/d)**.25
    opts=dict(rope_mode=m,rope_dim=32,rope_theta=100000,seed=42,data_seed=42,steps=3815,
              seq_len=16384,global_batch=32,world_size=4,microbatch=2,grad_accum=4,warmup=382,
              peak_lr=.01,min_lr=3.e-5,rope_dim_by_layer=[32]*6,frequency_denominator=32,
              local_active_pairs=[[i,i+16] for i in range(16)],local_divisor_squared=d,local_qk_gain=gain,
              global_qk_gain=gain,active_planes_by_layer=[list(range(16))]*6,scaled_layers=[1,2,3,4,5,6],
              local_nope_divisor_squared=128,global_nope_divisor_squared=128,global_divisor_squared=d,
              swa_window=512,alibi_layers=[],alibi_slopes=[0.]*12)
    for k,v in opts.items():assert spec[k]==v,(m,k,spec[k],v)
    rows=[json.loads(z) for z in log.read_text().splitlines()]
    assert len(rows)==3815 and all(r['step']==j and r['train/total_input_tokens']==524288*j
        and all(math.isfinite(v) for v in r.values()) for j,r in enumerate(rows,1))
    steps={r['step']:r['val/loss'] for r in rows if 'val/loss' in r}
    assert list(steps)==STEPS
    return list(steps.values()),[r['train/lr'] for r in rows],log.parent.name
def load_eval(m):
    f=P/'metrics'/(m+'.csv')
    data=read(f)
    meta=json.loads(f.with_suffix('.json').read_text())
    assert meta['model']==m and meta['rows_sha256']==hashlib.sha256(f.read_bytes()).hexdigest()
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
    return {r['model']:r for r in out if r['source']=='all' and r['reference']=='partial47172'}
def main():
    old=read('previous.csv')
    assert [int(r['step']) for r in old]==STEPS
    trace={m:[float(r[m]) for r in old] for m in ORDER if m not in DS}
    base_lr=None
    jobs={'partial47172':'47172','baseline':'baseline_0.1b_final'}
    for m in DS:
        trace[m],lr,jobs[m]=load_run(m)
        if base_lr is None:base_lr=lr
        assert lr==base_lr
    write('history.csv',[dict(step=t,**{m:trace[m][j] for m in ORDER}) for j,t in enumerate(STEPS)])
    wide=[dict(**r,**{m:trace[m][j] for m in DS}) for j,r in enumerate(old)]
    write('all_val_loss.csv',wide)
    ev=[load_eval(m) for m in ORDER]
    count=ev[0][1]
    for _,cnt,meta in ev:
        np.testing.assert_array_equal(cnt,count)
        assert meta['validation_sha256']==ev[0][2]['validation_sha256']
    assert len({a[-1]['checkpoint_sha256'] for a in ev})==5
    tab=compare(np.stack([u[0] for u in ev],axis=1),count)
    scores=[]; checkpoints=[]
    remote=(P/'cluster_path.txt').read_text().strip()
    for m,(v,c,meta) in zip(ORDER,ev):
        d=DS.get(m,128)
        if m in DS:assert abs(trace[m][-1]-meta['val_loss'])<2.e-5
        diff=tab.get(m,{})
        bs=[meta['by_source'][s]['val_loss'] for s in SOURCES]
        scores.append(dict(model=m,divisor_sq=d,relative_gain=math.sqrt(128/d),val_loss=meta['val_loss'],
                           logged_val_loss=trace[m][-1],climbmix=bs[0],megamath=bs[1],swallowcode=bs[2],
                           better_than_47172_steps=sum(z<y for z,y in zip(trace[m],trace['partial47172'])),
                           **{key:diff.get(key,'') for key in ('delta','low95','high95','rows_better')}))
        path=(remote+'/runs/'+m+'/'+jobs[m]+'/final.pt' if m in DS else
              '~/checkpoints/assignment-3/'+('rope_01b/trajectory-47172/' if m=='partial47172' else '')+meta['checkpoint'])
        checkpoints.append(dict(model=m,job_id=jobs[m],file=path,sha256=meta['checkpoint_sha256']))
    write('results.csv',scores);write('checkpoints.csv',checkpoints)
    html=(P/'curves_template.html').read_text()
    values={k:[float(r[k]) for r in wide] for k in wide[0] if k!='step'}
    standard={'partial47172','partial','baseline','nope','full','swa16_alibi','swa16_nope','drop78',*DS}
    standard.update({f'{k}_d{128>>j}' for k,count in [('i7',8),('i5678',4)] for j in range(count)})
    assert len(values)==23 and set(values)==standard and all(np.isfinite(v).all() for v in values.values())
    assert html.count('__DATASET__')==1
    html=html.replace('__DATASET__',json.dumps(dict(steps=STEPS,values=values),separators=(',',':'),allow_nan=False))
    (P/'all_val_loss.html').write_text(html)
    for r in scores:print(r)
if __name__=='__main__':main()
