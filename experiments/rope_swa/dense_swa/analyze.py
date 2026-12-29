"""Rebuild dense frequency tables, per-head peak counts, reversal checks and scores."""
from predictions import P,WINDOWS,LOCAL,grid,candidates,tab,main as predict
from validate import read,load_eval,load_run
import json,hashlib
import numpy as np
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def unpack(path):
    with np.load(path) as z:
        return json.loads(z['metadata'].item()),{k:z[k] for k in z if k!='metadata'}
def get(mode):
    w=WINDOWS[mode]
    ref=mode=='w512'
    target=P/('reference' if ref else 'amplitudes')/(mode+'.npz')
    meta,r=unpack(target)
    u,t=grid(mode)
    score=load_eval(mode)[2]
    assert meta['training']['rope_mode']==('partial' if ref else mode)
    assert meta['checkpoint_sha256']==score['checkpoint_sha256']
    assert meta['validation_sha256']==score['validation_sha256']
    assert meta['validation_rows_sha256']==digest(P/'validation_rows.csv')
    assert meta['tokens']==524288 and meta['steps']==3815 and meta['swa_window']==w
    assert meta['rows']==read('validation_rows.csv') and meta['full_layer']==4
    assert meta['common_window']==128 and not meta['alibi'] and meta['qk_precision']=='FP32'
    if ref:
        m,stored=unpack(P/'reference/partial47172.npz')
        assert m['checkpoint_sha256']==meta['checkpoint_sha256']
        np.testing.assert_allclose(t[0],m['frequencies'],rtol=1e-14)
        np.testing.assert_array_equal(stored['counts'],r['counts'])
        np.testing.assert_allclose(stored['sums'],r['sums'],rtol=1.e-10,atol=1.e-6)
        r.update(stored)
    else:
        assert meta['probe_sha256']==digest(P/'probe.py')
        np.testing.assert_allclose(t,meta['frequencies_by_layer'],rtol=1e-13,atol=1e-15)
        assert meta['training']==json.loads((P/'runs'/mode/load_run(mode)[2]/'recipe.json').read_text())
        assert sum(digest(target) in f.read_text() for f in P.glob('probe-*.log'))==1
    for key in ('sums','counts'):
        np.testing.assert_allclose(r[key][:,3],r['common_'+key][:,3],rtol=1.e-10,atol=1.e-6)
    return r

def values(sums,counts,theta):
    assert sums.shape==(32,6,12,304) and counts.shape==(32,6,2)
    assert np.isfinite(sums).all() and (counts>0).all()
    assert (counts[:,LOCAL]==counts[:,:1]).all()
    n=counts[:,:,0].sum(0)
    assert n[3]==658159463
    m=sums.sum(axis=0)/n[:,None,None]
    A,B,D=np.split(m[:,:,:48],3,axis=2)
    np.testing.assert_allclose(A,m[:,:,48:64]+m[:,:,64:80],rtol=1e-10,atol=1e-11)
    C=np.hypot(A,B)
    phi=np.arctan2(B,A)
    t=theta[:,None,:]
    a=np.where(C>0,np.where(phi>0,phi,phi+2*np.pi)/t,np.nan)
    rho=np.divide(C,D,out=np.full_like(C,np.nan),where=D>0)
    assert np.all(D>=0) and np.all(C<=D+1e-11)
    assert not np.any((a<=0)|(a>2*np.pi/t))
    valid=C>0
    np.testing.assert_allclose((C*np.cos(a*t))[valid],A[valid],atol=1e-11)
    np.testing.assert_allclose((C*np.sin(a*t))[valid],B[valid],atol=1e-11)
    return dict(C=C,a=a,rho=rho,mean_C=D,A=A,B=B),n
def item(a):
    return float(a) if np.isfinite(a) else ''
def summary(mode,sample,raw):
    w=WINDOWS[mode]
    pre='common_' if sample=='common' else ''
    u,t=grid(mode)
    fields,n=values(raw[pre+'sums'],raw[pre+'counts'],t)
    assert n[0]==(62479132 if sample=='common' else raw['counts'][:,0,0].sum())
    if w==512 and not pre:assert n[0]==195817384
    rows=[];heads=[];freqs=[];scores=[]
    C=fields['C'];peaks=C.argmax(-1)
    for l,h,i in np.ndindex(C.shape):
        r=dict(mode=mode,window=w,sample=sample,layer=l+1,head=h,kv_head=h//3,
               i=i,u=u[l,i],theta=t[l,i],x=w*t[l,i] if l in LOCAL else '',
               **{k:item(v[l,h,i]) for k,v in fields.items()},n_pairs=n[l])
        rows.append(r)
        if peaks[l,h]==i:
            assert (C[l,h]==C[l,h,i]).sum()==1
            j=np.argsort(C[l,h])[-2]
            heads.append(dict(**r,next_i=j,next_u=u[l,j],next_C=C[l,h,j],
                              top_share=C[l,h,i]/C[l,h].sum(),ratio=C[l,h,i]/C[l,h,j]))
    v=peaks[LOCAL].ravel()
    x=w*t[0]
    cnt=np.bincount(v,minlength=16)
    mode_ids=np.flatnonzero(cnt==cnt.max())
    avg=C[LOCAL].mean((0,1))
    top=avg.argmax()
    d=fields['mean_C'][LOCAL].argmax(-1).ravel()
    other=np.bincount(d,minlength=16)
    for i in np.argsort(u[0]):
        freqs.append(dict(mode=mode,window=w,sample=sample,i=i,u=u[0,i],theta=t[0,i],
                 x=x[i],x_over_pi=x[i]/np.pi,heads=cnt[i],avg_C=avg[i],
                 median_C=np.median(C[LOCAL,:,i]),median_rho=np.median(fields['rho'][LOCAL,:,i]),
                 avg_share=np.mean(C[LOCAL,:,i]/C[LOCAL].sum(-1)),mean_C_wins=other[i]))
    ix=lambda a:'/'.join(map(str,a))
    stats=dict(mode=mode,window=w,sample=sample,mode_i=ix(mode_ids),mode_u=ix(u[0,mode_ids]),mode_x=ix(x[mode_ids]),
               votes=cnt.max(),median_x=np.median(x[v]),q25_x=np.quantile(x[v],.25),q75_x=np.quantile(x[v],.75),
               avg_C_peak_i=top,avg_C_peak_u=u[0,top],avg_C_peak_x=x[top],
               count_inside=cnt[6:15].sum() if mode!='w512' else '',count_edges=cnt[6]+cnt[14] if mode!='w512' else '',
               median_peak_rho=np.median([a['rho'] for a in heads if a['layer']!=4]),
               **{f'i{i}':val for i,val in enumerate(cnt)})
    for p in candidates(mode):
        i=p['i'];c=p['target']
        scores.append(dict(**p,sample=sample,votes=cnt[i],mode_hit=int(i in mode_ids),mean_C_hits=other[i],
                           avg_C=avg[i],median_abs_log_error=np.median(abs(np.log(x[v]/c))),
                           mean_abs_log_error=np.mean(abs(np.log(x[v]/c)))))
    return rows,heads,freqs,scores,stats
def main():
    predict()
    rows=[];heads=[];freqs=[];scores=[];stats=[]
    shared=None
    for mode in WINDOWS:
        z=get(mode)
        if shared is None:shared=z['common_counts']
        np.testing.assert_array_equal(z['common_counts'],shared)
        for sample in ('visible','common'):
            r,h,f,t,s=summary(mode,sample,z)
            rows+=r;heads+=h;freqs+=f;scores+=t;stats.append(s)
            if sample=='visible':
                print(mode,'u',s['mode_u'],'x',s['mode_x'],'votes',s['votes'],'median',s['median_x'],
                      'avg peak',s['avg_C_peak_x'],'pred hits',[k['votes'] for k in t])
    assert len(rows)==11520 and len(heads)==720
    lookup={(h['mode'],h['sample'],h['layer'],h['head']):h for h in heads}
    reverse=[]
    for h in heads:
        m,s,l,g=h['mode'],h['sample'],h['layer'],h['head']
        h['same_sampling']=h['i']==lookup[m,'common' if s=='visible' else 'visible',l,g]['i']
        if m!='d512' or l==4:continue
        r=lookup['r512',s,l,g]
        movable=h['i'] in (6,7,8,9,11,12,13,14)
        result=('unchanged_slot' if not movable else 'same_frequency' if h['u']==r['u'] else
                'same_slot' if h['i']==r['i'] else 'other')
        reverse.append(dict(sample=s,layer=l,head=g,d_i=h['i'],d_u=h['u'],d_x=h['x'],
                            r_i=r['i'],r_u=r['u'],r_x=r['x'],diagnostic=movable,result=result))
    for f,records in [('frequencies',rows),('heads',heads),('distribution',freqs),('scores',scores),
                      ('summary',stats),('reversal',reverse)]:
        tab(f+'.csv',records)
if __name__=='__main__':main()
