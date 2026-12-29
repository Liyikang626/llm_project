"""Validate all trials and recompute paired loss estimates using the same validation targets."""
from pathlib import Path
import numpy as np
import json,hashlib,csv,math
ROOT=Path(__file__).resolve().parent
MET=ROOT/'metrics'
REF=('partial47172','baseline','swa16_nope')
REFHASH=('82965c3ed6b0fcaef3352bf8bd1c1a590b7bc189613abbc6c8aa02321b1e6db0',
         '1d47c4454d650594e918a9bd548a47c072757ccf042d5e790f2df68f1aceb384',
         'c5408354ca5ab865d32fddc69c1198662eb5c3eace6cc0ce039ebefa596e8f0f')
FAMILIES={'i7':(7,),'i5678':(5,6,7,8)}
D=(128,64,32,16,8,4,2,1)
TESTS=tuple(f'{k}_d{d}' for k in FAMILIES for d in (D if k=='i7' else D[:4]))
ORDER=TESTS+REF
SOURCES={'climbmix':128,'megamath-web-pro':64,'swallowcode-v2':64}
STEPS=[*range(200,3801,200),3815]
SLOTS=[(src,i) for src,n in SOURCES.items() for i in range(n)]
NAMES=('climbmix','megamath','swallowcode')
VHASH={'climbmix':'9d84fe490c2c49c1fb3459dc424e4190d7b20f23b0a8869d68fcff3bd341255e',
       'megamath-web-pro':'0010f20b8414841f72f14d63506dadc7c2a39c69eef839aea524890fba529daf',
       'swallowcode-v2':'d2e4e74638a682371f0ba5f4c1b95762007b2d747500d04176d9a43f80f9eb9e'}
def read(f):
    with (ROOT/f).open(encoding='utf-8-sig') as g:return list(csv.DictReader(g))
def write(f,x):
    with (ROOT/f).open('w',encoding='utf-8',newline='') as g:
        w=csv.DictWriter(g,fieldnames=x[0])
        w.writeheader()
        w.writerows(x)
def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def meta(mode):
    if mode in TESTS:
        f,s=mode.split('_d')
        return f,int(s),FAMILIES[f]
    return 'reference',128,tuple(range(8 if mode=='swa16_nope' else 16))
def training(mode):
    if mode in REF:
        history={int(r['step']):float(r['val_loss']) for r in read('references/'+mode+'_history.csv')}
        assert sorted(history)==STEPS
        return history,{'partial47172':'47172','baseline':'baseline_0.1b_final','swa16_nope':'184898'}[mode],None,None
    log,=(ROOT/'runs'/mode).glob('*/train.jsonl')
    spec=json.loads((log.parent/'recipe.json').read_text())
    fam,d,ix=meta(mode)
    expected=dict(rope_mode=mode,rope_dim=32,rope_theta=100000,seed=42,data_seed=42,steps=3815,
                  world_size=4,microbatch=2,grad_accum=4,global_batch=32,seq_len=16384,warmup=382,
                  peak_lr=.01,min_lr=.00003,swa_window=512,alibi_layers=[],alibi_slopes=[0.]*12,
                  rope_dim_by_layer=[32 if i==4 else 2*len(ix) for i in range(1,7)],
                  local_active_pairs=[[i,i+16] for i in ix],frequency_denominator=32,
                  local_divisor_squared=d,local_nope_divisor_squared=128,global_divisor_squared=128)
    for k,v in expected.items():assert spec[k]==v,(mode,k,spec[k],v)
    assert abs(spec['local_qk_gain']**2-math.sqrt(128/d))<1.e-12
    lines=[json.loads(x) for x in log.read_text().splitlines()]
    assert [r['step'] for r in lines]==list(range(1,3816))
    assert all(r['train/total_input_tokens']==r['step']*524288 and all(math.isfinite(v) for v in r.values()) for r in lines)
    history={r['step']:r['val/loss'] for r in lines if 'val/loss' in r}
    assert sorted(history)==STEPS
    return history,log.parent.name,np.array([r['train/lr'] for r in lines]),np.mean([r['train/step_seconds'] for r in lines[20:]])
def validate(mode):
    f=MET/(mode+'.csv')
    m=json.loads(f.with_suffix('.json').read_text())
    assert m['model']==mode and m['validation_sha256']==VHASH and m['rows_sha256']==digest(f)
    assert (m['world_size'],m['seq_len'],m['rows'],m['valid_tokens'])==(4,16384,256,4189795)
    if mode in REF:assert m['checkpoint_sha256']==REFHASH[REF.index(mode)]
    else:assert (m['seed'],m['steps'],m['rope_mode'])==(42,3815,mode)
    rows=read(f)
    assert [(r['source'],int(r['row'])) for r in rows]==SLOTS
    assert all(r['model']==mode for r in rows)
    nll=np.array([float(r['nll_sum']) for r in rows])
    counts=np.array([int(r['valid_tokens']) for r in rows])
    assert counts.sum()==4189795 and (counts>0).all() and (nll>0).all() and np.isfinite(nll).all()
    np.testing.assert_allclose([float(r['val_loss']) for r in rows],nll/counts,rtol=1e-12)
    assert abs(nll.sum()/counts.sum()-m['val_loss'])<1e-11
    for name in SOURCES:
        take=np.array([s==name for s,_ in SLOTS])
        assert abs(nll[take].sum()/counts[take].sum()-m['by_source'][name]['val_loss'])<1e-11
    return m,counts,nll

def paired(order,counts,nll):
    # Same resampling indices for each model, independently stratified by source.
    rng=np.random.default_rng(42)
    total=np.zeros((10000,len(order)))
    denom=np.zeros(10000)
    start=0
    for n in SOURCES.values():
        samples=rng.integers(0,n,(10000,n))
        weights=np.stack([np.bincount(s,minlength=n) for s in samples]).astype(float)
        total+=np.einsum('ij,jk->ik',weights,nll[start:start+n],optimize=False)
        denom+=np.einsum('ij,j->i',weights,counts[start:start+n],optimize=False)
        start+=n
    assert np.isfinite(total).all() and np.isfinite(denom).all() and (denom>0).all()
    score=total/denom[:,None]
    out=[]
    for col,m in enumerate(order):
        for ref,other in enumerate(order):
            if col==ref:continue
            diff=nll[:,col]-nll[:,ref]
            lo,hi=np.percentile(score[:,col]-score[:,ref],[2.5,97.5])
            out.append(dict(mode=m,reference=other,delta_nats=diff.sum()/counts.sum(),
                            low95=lo,high95=hi,rows_better=int((diff<0).sum()),rows_tied=int((diff==0).sum())))
    return out
def run():
    rows=[]; logs={}; cnt=None; lr=None; scores=[]; files=[]
    assert sorted((ROOT/'modes.txt').read_text().splitlines())==sorted(TESTS)
    for m in ORDER:
        f,d,ix=meta(m)
        hist,job,rates,sec=training(m)
        if rates is not None:
            if lr is None:lr=rates
            np.testing.assert_array_equal(lr,rates)
        v,c,n=validate(m)
        if cnt is None:cnt=c
        np.testing.assert_array_equal(cnt,c)
        logs[m]=hist
        # A single fused training CE reduction vs. one per validation row; compare same checkpoint.
        if m in TESTS:assert abs(hist[3815]-v['val_loss'])<2e-5,(m,hist[3815],v['val_loss'])
        scores.append(n)
        rows.append(dict(mode=m,family=f,d=d if m in TESTS else '',scale=math.sqrt(128/d),
                         val_loss=v['val_loss'],**{k:v['by_source'][s]['val_loss'] for k,s in zip(NAMES,SOURCES)},
                         train_logged_val=hist[3815],local_rope_dim=2*len(ix),local_nope_dim=128-2*len(ix),
                         job=job,mean_step_s_after20=sec))
        files.append(dict(mode=m,job=job,checkpoint_sha256=v['checkpoint_sha256'],checkpoint=(
            {'partial47172':'~/checkpoints/assignment-3/rope_01b/trajectory-47172/'+v['checkpoint'],
             'baseline':'~/checkpoints/assignment-3/'+v['checkpoint'],
             'swa16_nope':'~/projects/assignment-3/swa16_20261227_01a2b6a6/runs/swa16_nope/184898/final.pt'}.get(m)
            or f'~/projects/assignment-3/sparse_swa_20261228_01a2b6a6/runs/{m}/{job}/final.pt')))
    assert len({f['checkpoint_sha256'] for f in files})==len(ORDER)
    pairs=paired(ORDER,cnt,np.stack(scores,axis=1))
    for r in rows:
        ref=next((x for x in pairs if x['mode']==r['mode'] and x['reference']=='partial47172'),{})
        for field in ('delta_nats','low95','high95','rows_better'):r[field+'_vs_47172']=ref.get(field,'')
        print(r['mode'],f"{r['val_loss']:.8f}",*(f'{ref[k]:+.7f}' for k in ('delta_nats','low95','high95') if k in ref))
    write('results.csv',rows)
    write('comparisons.csv',pairs)
    write('checkpoints.csv',files)
    write('history.csv',[dict(step=s,**{m:logs[m][s] for m in ORDER}) for s in STEPS])
if __name__=='__main__':run()
