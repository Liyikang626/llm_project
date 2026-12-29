"""Recheck first-layer attention in a separate PyTorch implementation. Summarize phase and key interventions."""
from summarize import *
order=read('data/validation_rows.csv')
rows=[];by={};single=[]
for j,r in enumerate(order):
    with np.load(P/f'tests/component_{j:02d}.npz') as z:
        assert str(z['source'])==r['source'] and int(z['row'])==int(r['row'])
        v=z['sums'];n=int(z['n']);modes=z['modes']
        rows.append((n,v));by.setdefault(r['source'],[]).append((n,v))
def stats(parts,src):
    N=sum(s[0] for s in parts)
    for mode,y in zip(modes,sum(s[1] for s in parts)/N):
        raw,p,top,same,tv,change=y
        pk=int(raw[1:].argmax()+1)
        single.append(dict(source=src,mode=mode,n=N,d_peak=int(raw.argmax()),d_other=pk,qk_other=raw[pk],qk_0=raw[0],d_prob=int(p.argmax()),d_other_prob=int(p[1:].argmax()+1),p_self=p[0],p_prev=p[1],p1_64=p[1:65].sum(),p65_384=p[65:385].sum(),p385_447=p[385:448].sum(),p448_512=p[448:].sum(),p65_plus=p[65:].sum(),p150_250=p[150:251].sum(),mean_d=p@np.arange(513),p_same=same.sum(),p_topself=top[0],tv=tv.sum(),changed=change.sum()))
stats(rows,'all')
for s,r in by.items():stats(r,s)
write('contrasts.csv',single)
y=sum(s[1] for s in rows)/sum(s[0] for s in rows)
out=[dict(mode=m,d=d,raw=r[0],prob=r[1],top=r[2],same=r[3]) for m,a in zip(modes,y) for d,r in enumerate(a.T)]
write('contrasts_by_d.csv',out)
if (P/'qk.csv').exists():
    with open(P/'qk.csv') as f:
        a=[r for r in csv.DictReader(f) if r['label']=='L01Q01']
    x=np.array([[float(r[k]) for r in a] for k in ['raw','prob']])
    print('Independent torch vs double C++ max abs differences',np.max(np.abs(x-y[0,:2]),axis=1))
    np.testing.assert_allclose(x,y[0,:2],atol=1e-4,rtol=2e-6)
    vals={r['mode']:r for r in read('edits.csv') if r['label']=='L01Q01'}
    for r in single[:8]:
        if r['mode'] in vals:
            z=vals[r['mode']]
            for k,j in [('p_same','same'),('p_self','self'),('p65_plus','p65_plus'),('mean_d','mean_d')]:
                np.testing.assert_allclose(r[k],float(z[j]),rtol=1.e-5,atol=1.e-6)
tests=sorted((P/'tests').glob('row_*.csv'))
if len(tests)<12:sys.exit(0)
tests=[read(f) for f in tests]
assert len(tests)==12 and len(set((t[0]['source'],t[0]['row']) for t in tests))==12
sources=list(by.keys())
groups=[j for s in sources for j,r in enumerate(tests) if r[0]['source']==s]
t=np.array([tests[i] for i in groups],dtype=object)
def get(vals,key):return np.array([float(v[key]) for v in vals])
def sub(t,src):
    res=[];base=get(t[:,0],'nll');n=get(t[:,0],'n');w=sample([4]*3) if src=='all' else sample([4])
    for g in t.T:
        mode=g[0]['mode'];loss=get(g,'nll');delta=get(g,'diff')
        assert np.allclose(delta,loss-base)
        lo,hi=np.quantile(np.einsum('ij,j->i',w,delta)/np.einsum('ij,j->i',w,n),[.025,.975])
        res.append(dict(source=src,mode=mode,n=int(n.sum()),nll=loss.sum()/n.sum(),delta=delta.sum()/n.sum(),ci025=lo,ci975=hi,increased=int(sum(delta>0)),
                        n_rep=int(get(g,'n_rep').sum()),delta_rep=get(g,'diff_rep').sum()/get(g,'n_rep').sum(),
                        n_hist=int(get(g,'n_hist').sum()),delta_hist=get(g,'diff_hist').sum()/get(g,'n_hist').sum(),
                        max_rel=max(get(g,'rel')),max_fold_err=max(get(g,'fold_err'))))
    return res
summary=sub(t,'all')
for j,s in enumerate(sources):summary.extend(sub(t[j*4:(j+1)*4],s))
write('loss.csv',summary)
for r in summary[:8]:print(r['mode'],r['n'],*[round(r[k],6) for k in ('nll','delta','ci025','ci975','increased','delta_hist')])
w=sample([4]*3)
comp=[]
for a,b in [('mask_same','mask_shift'),('zero_Q01','zero_Q00'),('align67','align6'),('align67','align7')]:
    vals={g[0]['mode']:get(g,'nll') for g in t.T};delta=vals[a]-vals[b];n=get(t[:,0],'n')
    lo,hi=np.quantile(np.einsum('ij,j->i',w,delta)/np.einsum('ij,j->i',w,n),[.025,.975])
    comp.append(dict(first=a,second=b,delta=delta.sum()/n.sum(),ci025=lo,ci975=hi,increased=int(sum(delta>0))))
write('loss_diffs.csv',comp)
