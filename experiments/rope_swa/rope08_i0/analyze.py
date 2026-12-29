"""Build fixed-coefficient and empirical QK margin and path tables."""
import numpy as np
from pathlib import Path
import csv,json,hashlib
P=Path(__file__).resolve().parent
def read(f):
    with (P/f).open() as g:return list(csv.DictReader(g))
def save(f,r):
    with (P/f).open('w',newline='') as g:
        w=csv.DictWriter(g,fieldnames=list(r[0]))
        w.writeheader()
        w.writerows(r)
def tag(l,h):return f'L{l:02d}Q{h:02d}'
F={(tag(int(r['layer']),int(r['head'])),int(r['i'])):r for r in read('data/rope.csv')}
Z=128**.5
def curve(t,cap=512):
    a,b,theta=[np.array([float(F[t,i][k]) for i in range(16)]) for k in ('A','B','theta')]
    d=np.arange(cap+1)[:,None]
    return (a*np.cos(d*theta)+b*np.sin(d*theta))/Z
def moments():
    files=sorted((P/'moments').glob('*.npz'))
    assert len(files)==32
    vals={};n=tok=0
    for f,r in zip(files,read('data/validation_rows.csv')):
        with np.load(f) as z:
            assert str(z['source'])==r['source'] and int(z['row'])==int(r['row'])
            n+=int(z['count']);tok+=int(z['tokens'])
            if vals: assert np.array_equal(z['labels'],tags) and np.array_equal(z['dist'],ds)
            tags=z['labels'].copy();ds=z['dist'].copy()
            for k in ('Q','K','sums','wins'):
                vals[k]=vals.get(k,0)+z[k]
    assert tok==524288
    save_d=[];gaps=[];curves=[]
    def describe(x,which):
        u,v,b,c,m,r=x/tok
        xy=np.hypot(u,v)
        return {which+k:v for k,v in zip(('_x','_y','_angle','_mean_norm','_rms_norm','_meanvec_norm','_alignment','_unit_R'),
                    (u,v,np.arctan2(v,u),m,np.sqrt(r),xy,xy/m,np.hypot(b,c)))}
    for l,h,i in np.ndindex(7,24,16):
        t=tag(l+1,h)
        q=describe(vals['Q'][l,h,:,i],'q')
        k=describe(vals['K'][l,h//6,:,i],'k')
        cov=q['q_meanvec_norm']*k['k_meanvec_norm']
        a=(k['k_angle']-q['q_angle'])%(2*np.pi)
        save_d.append(dict(label=t,layer=l+1,head=h,kv=h//6,i=i,**q,**k,product=cov,phase=a,
                           estimated_a=a/float(F[t,i]['theta']),C=F[t,i]['C'],a=F[t,i]['a'],rho=F[t,i]['rho']))
    save('directions.csv',save_d)
    for j,t in enumerate(tags):
        f=curve(t)
        val=vals['sums'][j]/n
        w=vals['wins'][j]/n
        np.testing.assert_allclose(val[:,17],val[:,:17].sum(1),rtol=1e-10,atol=1e-9)
        for ii,d in enumerate(ds):
            curves.append(dict(label=t,d=d,queries=n,**{f'rot_{i}':val[ii,i] for i in range(16)},nope=val[ii,16],total=val[ii,17],
                               fixed0=f[d,0],fixed7=f[d,7],fixed_all=f[d].sum()))
            if d==1: continue
            emp=val[0]-val[ii];fix=f[1]-f[d]
            gaps.append(dict(label=t,query_count=n,compare_d=d,actual=emp[17],i0=emp[0],i1=emp[1],i7=emp[7],
                  rest=emp[2:7].sum()+emp[8:16].sum(),nope=emp[16],fraction_win=w[ii,0],i0_wins=w[ii,1],
                  fraction_win_no0=w[ii,2],fraction_win_no7=w[ii,3],fixed_total=fix.sum(),fixed0=fix[0],fixed7=fix[7]))
    save('scores.csv',curves);save('margins.csv',gaps)
    print(n,'eligible queries')
def paths():
    fs=sorted((P/'path').glob('row_*.csv'))
    assert len(fs)==12
    groups={}
    for f in fs:
        records=read(f)
        assert len(records)==6*24
        for r in records:
            assert r['script_sha256']==hashlib.sha256((P/'path_test.py').read_bytes()).hexdigest()
            assert r['checkpoint_sha256']==json.loads((P/'data/metadata.json').read_text())['sha256']
            assert max(float(r['l2_rel_error']),float(r['l6_baseline_rel_error']))<5e-5
            groups.setdefault((r['mode'],r['label']),[]).append(r)
    assert len(groups)==144
    rows=[]
    for (mode,t),r in groups.items():
        assert len(r)==12
        ctrl=groups['baseline',t]
        for a,b in zip(r,ctrl):
            assert a['n']==b['n'] and a['order']==b['order']
        val=lambda R,k:np.array([float(z[k]) for z in R])
        n=val(r,'n')
        rng=np.random.default_rng(51)
        B=np.hstack([rng.choice([j for j,e in enumerate(r) if e['source']==s],size=(10000,4)) for s in ('climbmix','megamath-web-pro','swallowcode-v2')])
        total=n[B].sum(1);B=B[total>0];total=total[total>0]
        out=dict(mode=mode,label=t,n=int(n.sum()),rows_with_history=int((n>0).sum()))
        for k in list(r[0])[list(r[0]).index('self'):]:
            out[k]=np.average(val(r,k),weights=n)
        for k in ('after','both','next'):
            df=val(r,k)-val(ctrl,k)
            diff=np.average(df,weights=n)
            low,hi=np.percentile((df*n)[B].sum(1)/total,[2.5,97.5])
            out.update({k+'_delta':diff,k+'_lo':low,k+'_hi':hi,k+'_fell':int(((df<0)&(n>0)).sum())})
        rows.append(out)
        if t=='L06Q00':print(mode,n.sum(),*[round(float(out[k]),5) for k in ['after','after_lo','after_hi','both','next','tv_vs_baseline']])
    save('path_results.csv',rows)
if __name__=='__main__':moments();paths()
