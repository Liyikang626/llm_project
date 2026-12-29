"""Rebuild numeric tables without reloading any model."""
import json,math
from pathlib import Path
from functools import lru_cache
import numpy as np
from prepare import P,D,write
@lru_cache(None)
def trig(theta,n):
    angle=np.asarray(theta)[:,None]*np.arange(n)
    return np.cos(angle),np.sin(angle)
def score(layer,n):
    C,a,N,t=[np.asarray(layer[k],float) for k in ('C','a','N','theta')]
    phase=t*np.nan_to_num(a)
    A=C*np.cos(phase); B=C*np.sin(phase)
    c,s=trig(tuple(t),n)
    z=np.einsum('bhi,ix->bhx',A,c,optimize=False)+np.einsum('bhi,ix->bhx',B,s,optimize=False)
    assert z.shape==(2,12,n) and np.isfinite(z).all()
    # Check the two expansions for the same heads at real and counterfactual distances.
    sample=np.array([0,1,2,7,13,64,87,95,123,381,511,512,n//2,n-1])
    direct=(C[...,None]*np.cos(t[:,None]*(sample-np.nan_to_num(a)[...,None]))).sum(-2)
    np.testing.assert_allclose(z[:,:,sample],direct,atol=1.e-8,rtol=0)
    return z+N[...,None],A,B
def corr(z):
    a,b=z-z.mean(axis=-1,keepdims=True)
    den=math.sqrt((a*a).sum()*(b*b).sum())
    return (a*b).sum()/den if np.ptp(z,axis=1).min()>1.e-10 else None
def run():
    models=json.loads((P/'coefficients.json').read_text())
    summary=[]; per_i=[]; compare=[]; layer_summary=[]; curves={}
    pairs=['P001','P002']
    for mode,model in models.items():
        for l,layer in enumerate(model['layers'],1):
            n=16384 if l==4 else 513
            y,A,B=score(layer,n)
            curves[f'{mode}_L{l}']=y
            C,a,N,t=[np.asarray(layer[k],float) for k in ('C','a','N','theta')]
            slopes=np.asarray(layer['slopes'])
            d=layer['d']; theta=layer['theta']
            logit=(y-N[...,None])/np.sqrt(d)+N[...,None]/np.sqrt(128)-slopes[:,None]*np.arange(n)
            if mode in ('swa16_nope','swa16_alibi'):
                src=P.parent/'swa16'/'data'/mode/'fixed.npz'
                if src.exists():
                    with np.load(src) as z:
                        np.testing.assert_allclose(z['logit'][:2,l-1],logit[np.arange(2),np.arange(12)[:,None],D].T,atol=1.e-9,rtol=0)
            rs=[]; peaks=[]
            for h in range(12):
                r=corr(y[:,h,:513]); r_all=corr(y[:,h])
                if r is not None:rs.append(r)
                compare.append(dict(model=mode,layer=l,head=h,kv_head=h//3,
                   pearson_x0_512=r,pearson_all=r_all,delta_N=N[0,h]-N[1,h],
                   P001_x1=y[0,h,1],P002_x1=y[1,h,1],P001_x87=y[0,h,87],P002_x87=y[1,h,87],
                   P001_minus_P002_at_x1=y[0,h,1]-y[1,h,1],P001_minus_P002_at_x87=y[0,h,87]-y[1,h,87],
                   P001_actual_minus_P002_actual=y[0,h,1]-y[1,h,87]))
                for b,pid in enumerate(pairs):
                    j=b,h
                    tmp=dict(model=mode,pair=pid,layer=l,head=h,kv_head=h//3)
                    peak=int(C[j].argmax()) if len(t) else None
                    best_i=layer['i'][peak] if peak is not None else None
                    peaks.append(best_i)
                    var=np.ptp(y[j])>1e-10
                    summary.append(dict(**tmp,distance=D[b],N=N[j],rotated_at_original=y[j][D[b]]-N[j],
                        qRk_at_original=y[j][D[b]],logit_at_original=logit[j][D[b]],slope=slopes[h],divisor_sq=d,
                        largest_C_i=best_i,largest_C=C[j][peak] if peak is not None else None,
                        a_at_largest_C=a[j][peak] if peak is not None else None,
                        peak_x_0_512=int(y[j][:513].argmax()) if var else None,
                        max_0_512=y[j][:513].max(),min_0_512=y[j][:513].min(),
                        max_distance=n-1,peak_x_full=int(y[j].argmax()) if var else None,max_full=y[j].max(),min_full=y[j].min(),
                        peak_x_logit=int(logit[j].argmax()) if np.ptp(logit[j])>1e-10 else None))
                    for f,i in enumerate(layer['i']):
                        per_i.append(dict(i=i,theta_i=t[f],C_i=C[j][f],a_i=a[j][f] if C[j][f] else None,
                            **tmp,period=math.tau/t[f],A_i=A[j][f],B_i=B[j][f],N=N[j],divisor_sq=d,
                            C_logit=C[j][f]/np.sqrt(d),value_at_original=C[j][f]*math.cos(t[f]*(D[b]-np.nan_to_num(a[j][f])))))
            layer_summary.append(dict(model=mode,layer=l,pearson_median_x0_512=np.median(rs) if rs else None,
                pearson_min_x0_512=min(rs,default=None),pearson_max_x0_512=max(rs,default=None),
                P001_i7_max=peaks[0::2].count(7),P002_i7_max=peaks[1::2].count(7),
                P001_i28_max=peaks[0::2].count(28),P002_i28_max=peaks[1::2].count(28)))
    assert len(summary)==len(models)*144
    assert len(compare)==len(models)*72
    assert len(per_i)==2*12*sum(len(l['i']) for m in models.values() for l in m['layers'])
    write('heads.csv',summary)
    write('comparison.csv',compare)
    write('layers.csv',layer_summary)
    write('frequencies.csv',per_i)
    np.savez_compressed(P/'scores.npz',**curves)
    print(len(summary),'pair/head rows,',len(per_i),'frequency rows,',sum(x.size for x in curves.values()),'grid points')
if __name__=='__main__':run()
