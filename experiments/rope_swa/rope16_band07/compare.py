"""A and I share seed, data, model and kernels. Compare the complete validation trajectories."""
import json,csv,math,hashlib,statistics
from pathlib import Path
import numpy as np
from train.band_grid import recipe
d=Path(__file__).resolve().parent
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
def dump(n,l):
    with (d/n).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=l[0].keys());w.writeheader();w.writerows(l)
def extract(p,m):
    ck=json.loads((p/f'{m}.json').read_text())
    fn=p/f'{m}.csv'
    assert ck['model']==m and ck['seed']==42 and ck['rows']==256 and ck['steps']==3815 and ck['valid_tokens']==4189795
    assert hashlib.sha256(fn.read_bytes()).hexdigest()==ck['rows_sha256']
    x=rows(fn)
    assert [(a['source'],int(a['row'])) for a in x]==[(s,i) for s,t in [('climbmix',128),('megamath-web-pro',64),('swallowcode-v2',64)] for i in range(t)]
    nll=np.array([float(a['nll_sum']) for a in x]); count=np.array([int(a['valid_tokens']) for a in x])
    assert count.sum()==ck['valid_tokens']
    np.testing.assert_allclose(nll.sum()/count.sum(),ck['val_loss'],rtol=1.e-13)
    return nll,count,ck
def history(p):
    z=[json.loads(line) for line in (p/'train.jsonl').read_text().splitlines(keepends=True) if line.endswith('\n')]
    assert [x['step'] for x in z]==list(range(1,len(z)+1)) and len(z)<=3815
    assert all(math.isfinite(x['train/loss']) for x in z)
    return {q['step']:q['val/loss'] for q in z if 'val/loss' in q},z
def compare():
    a=d/'reference_A'; i=d/'runs/I/s42/193474'
    A=json.loads((a/'recipe.json').read_text()); I=json.loads((i/'recipe.json').read_text())
    assert I=={**A,'rope_mode':'I',**recipe()}
    ah,ar=history(a);ih,ir=history(i)
    assert list(ah)==list(range(200,3801,200))+[3815]
    assert len(ah)==20
    vals=[dict(step=t,A=ah[t],I=ih[t],I_minus_A=ih[t]-ah[t],tokens=t*524288) for t in ih]
    if vals:dump('history.csv',vals);print('latest',vals[-1])
    if not (d/'metrics/I/s42/I.json').is_file():return
    assert list(ih)==list(ah)
    n1,count,a_meta=extract(a,'A')
    n2,ic,i_meta=extract(d/'metrics/I/s42','I')
    assert a_meta['validation_sha256']==i_meta['validation_sha256'] and (ic==count).all()
    assert a_meta['checkpoint_sha256']=='5b792c41fb442784e4aff36df2c485625ddca1c3b7cc4a55652fea925951571f'
    assert all(abs(meta['val_loss']-hist[3815])<1.e-6 for meta,hist in [(a_meta,ah),(i_meta,ih)])
    rng=np.random.default_rng(42)
    reps=10000
    weights=np.concatenate([rng.multinomial(k,np.full(k,1/k),reps) for k in (128,64,64)],axis=1)
    out=[]
    for name,idx in [('all',slice(None)),('climbmix',slice(0,128)),('megamath-web-pro',slice(128,192)),('swallowcode-v2',slice(192,256))]:
        w=weights[:,idx].astype(float)
        n=count[idx]
        diff=(n2-n1)[idx]
        delta=diff.sum()/n.sum()
        total=np.sum(w*n,axis=1)
        assert (total>0).all() and (w.sum(axis=1)==len(n)).all()
        boot=np.sum(w*diff,axis=1)/total
        assert np.isfinite(boot).all()
        for sample in (0,1,reps-1):
            manual=math.fsum(v*int(k) for v,k in zip(diff,w[sample]))/sum(int(v)*int(k) for v,k in zip(n,w[sample]))
            assert math.isclose(manual,boot[sample],abs_tol=1e-12)
        lo,hi=np.quantile(boot,[.025,.975])
        out.append(dict(source=name,rows=len(n),valid_tokens=n.sum(),A=n1[idx].sum()/n.sum(),I=n2[idx].sum()/n.sum(),I_minus_A=delta,lower95=lo,upper95=hi,I_rows_lower=(diff<0).sum()))
    dump('validation.csv',out)
    stat=dict(I_wins=sum(int(x['I_minus_A']<0) for x in vals),num_steps=3815,model_seed=42,data_seed=42,
              median_ms_A=statistics.median(x['train/step_seconds'] for x in ar[20:])*1000,
              median_ms_I=statistics.median(x['train/step_seconds'] for x in ir[20:])*1000,
              last_log_A=ah[3815],last_log_I=ih[3815],val_steps=20)
    (d/'summary.json').write_text(json.dumps(stat,indent=2)+'\n')
    print(*out,stat,sep='\n')
if __name__=='__main__':compare()
