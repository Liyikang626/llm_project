from stats import *
from collections import defaultdict
files=sorted((P/'masks').glob('*.csv'))
assert len(files)==12
R=defaultdict(list)
base={int(r['order']):float(r['nll_sum']) for r in read('loss_rows.csv') if r['mode']=='baseline'}
for f in files:
    rows=read(f);assert len(rows)==13
    for r in rows:
        assert abs(float(r['baseline'])-base[int(r['order'])])<.1
        R[r['label'],r['mode']].append(r)
out=[];pairs=[]
srcs=['climbmix','megamath-web-pro','swallowcode-v2']
tidx=np.concatenate([np.random.default_rng(481+j).choice(np.flatnonzero([r['source']==s for r in next(iter(R.values()))]),size=(10000,4)) for j,s in enumerate(srcs)],1)
for (t,m),r in R.items():
    assert len(r)==12
    total=lambda k:sum(float(v[k]) for v in r)
    n=int(total('valid')); a=int(total('affected'))
    ds=np.array([float(row['delta']) for row in r])
    c=np.array([int(row['valid']) for row in r])
    lo,hi=np.percentile(ds[tidx].sum(1)/c[tidx].sum(1),[2.5,97.5])
    out.append(dict(label=t,mode=m,n=n,affected=a,mass=total('mass')/n if m!='zero' else '',delta=ds.sum()/n,
                    low=lo,high=hi,positive=int((ds>0).sum()),delta_at_affected=total('delta_affected')/a,
                    **{s:sum(float(i['delta']) for i in r if i['source']==s)/sum(int(i['valid']) for i in r if i['source']==s) for s in srcs}))
    ctrl={'same':'shift_same','same8':'shift_same8','after':'shift_after','band8':'band17','d1':'d2'}.get(m)
    if ctrl:
        d=ds-np.array([float(row['delta']) for row in R[t,ctrl]])
        lo,hi=np.percentile(d[tidx].sum(1)/c[tidx].sum(1),[2.5,97.5])
        pairs.append(dict(label=t,mode=m,control=ctrl,delta=d.sum()/n,low=lo,high=hi,positive=int((d>0).sum())))
write('mask_summary.csv',out);write('mask_pairs.csv',pairs)
