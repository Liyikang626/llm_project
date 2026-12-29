"""Reproduce the QK partition statistics from aggregate measurements."""
from pathlib import Path
import csv
import json
import numpy as np
from combine import read, BASE, LAYERS
from measure import THETA

def write(file,rows):
    with (BASE/file).open('w',encoding='utf-8',newline='') as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)

def stats(z,q=None):
    # N (unrotated 96), R (all 16 planes), P (plane 7), X (other 15), S (full).
    n,N,R,P,X,S,n_abs,r_abs,p_abs,x_abs,s_abs,n2,r2,p2,x2,s2,other2=z
    result=dict(pairs=int(n))
    for i,key in enumerate('NRPXS'):
        result['mean_'+key]=z[1+i]/n
        result['abs_'+key]=z[6+i]/n
        result['rms_'+key]=np.sqrt(z[11+i]/n)
    result.update(nope_share=n_abs/(r_abs+n_abs),
                  share3_N=n_abs/(n_abs+p_abs+x_abs),
                  share3_P=p_abs/(n_abs+p_abs+x_abs),
                  share3_X=x_abs/(n_abs+p_abs+x_abs),
                  relerr_P=np.sqrt(other2/s2),relerr_NP=np.sqrt(x2/s2),
                  relerr_R=np.sqrt(n2/s2),relerr_N=np.sqrt(r2/s2),
                  relerr_NX=np.sqrt(p2/s2))
    if q is not None:
        nc,rc,pc,xc,sc,oc=z[11:17]-q[5:]
        assert min(nc,rc,pc,xc,sc,oc)>0
        result.update(query_heads=int(q[0]),changed_drop_N=q[1]/q[0],changed_drop_X=q[2]/q[0],
                      changed_drop_R=q[3]/q[0],changed_drop_P=q[4]/q[0],
                      centered_rms_N=np.sqrt(nc/n),centered_rms_R=np.sqrt(rc/n),
                      centered_rms_P=np.sqrt(pc/n),centered_rms_X=np.sqrt(xc/n),
                      centered_rms_S=np.sqrt(sc/n),
                      centered_relerr_NP=np.sqrt(xc/sc),centered_relerr_P=np.sqrt(oc/sc),
                      centered_relerr_R=np.sqrt(nc/sc))
    return result

def main():
    with np.load(BASE/'aggregates.npz',allow_pickle=False) as a:
        assert a['layers'].tolist()==LAYERS
        assert str(a['sha'])==json.loads((BASE.parent/'data/metadata.json').read_text())['sha256']
        D=a['dist'].reshape(360,513,17)
        Q=a['query'].reshape(360,11)
        rows=a['row_totals'].reshape(32,360,28)
    np.testing.assert_allclose(rows.sum(0),np.hstack([D.sum(1),Q]),rtol=1e-9,atol=1e-5)
    assert (D[:,:,0]>0).all()
    assert (D[:,:,0].sum(1)==195817384).all() and (Q[:,0]==523654).all()
    labels=[(l,h) for l in LAYERS for h in range(24)]
    heads={(int(r['layer']),int(r['head'])):float(r['nope_sum']) for r in read('heads.csv')}
    old=np.array([heads[z] for z in labels])
    Nmean=D[:,:,1].sum(1)/195817384
    print('NoPE signed mean difference',abs(old-Nmean).max())
    np.testing.assert_allclose(old,Nmean,atol=1e-4)
    f={(int(r['layer']),int(r['head'])):r for r in read('rope.csv') if r['i']=='7'}
    A,B,C,a,rho=[np.array([float(f[z][field]) for z in labels]) for field in ['A','B','C','a','rho']]
    peak=np.array([int(r['peak_i']) for r in read('peaks.csv') if int(r['layer']) in LAYERS])
    assert (peak==7).sum()==331
    print('top36 minimum C7', np.sort(C)[-36])
    by_layer={f'L{l:02}':np.arange(24*j,24*j+24) for j,l in enumerate(LAYERS)}
    all_heads={f'L{l:02}Q{h:02}':np.array([j]) for j,(l,h) in enumerate(labels)}
    selections={'SWA':np.arange(360),'top36':np.argsort(-C)[:36],'peak7':np.flatnonzero(peak==7),
                'peak_other':np.flatnonzero(peak!=7),**by_layer}
    for label in ['L07Q07','L07Q09','L07Q11','L06Q07']:
        selections[label]=all_heads[label]
    d=np.arange(513)
    cos=np.cos(THETA[7]*d); sin=np.sin(THETA[7]*d)
    fp=A[:,None]*cos+B[:,None]*sin
    np.testing.assert_allclose(fp,C[:,None]*np.cos(THETA[7]*(d-a[:,None])),atol=1e-10)
    coeff={(int(r['layer']),int(r['head']),int(r['i'])):r for r in read('rope.csv')}
    frozen=np.zeros_like(fp)
    for i,theta in enumerate(THETA):
        ai,bi=[np.array([float(coeff[l,h,i][field]) for l,h in labels]) for field in ['A','B']]
        frozen+=ai[:,None]*np.cos(theta*d)+bi[:,None]*np.sin(theta*d)
    def summary(label,ii):
        u=D[ii].sum(0)
        info=stats(u.sum(0),Q[ii].sum(0))
        ma=A[ii].mean(); mb=B[ii].mean()
        phi=np.arctan2(mb,ma)
        info.update(C7_mean_of_heads=C[ii].mean(),C7_min=C[ii].min(),C7_max=C[ii].max(),
                    rho7_mean=rho[ii].mean(),C7_merged=np.hypot(ma,mb),
                    a7_merged=(phi if phi>0 else phi+2*np.pi)/THETA[7],A7_merged=ma,B7_merged=mb)
        z=D[ii]
        def err(sx,s2,y):
            return float(np.sqrt(max(0,(s2-2*sx*y+z[:,:,0]*y*y).sum())/z[:,:,15].sum()))
        info['relerr_N_fixedP']=err(z[:,:,2],z[:,:,12],fp[ii])
        info['relerr_N_fixedR']=err(z[:,:,2],z[:,:,12],frozen[ii])
        info['relerr_fixedN_fixedR']=err(z[:,:,5],z[:,:,15],frozen[ii]+Nmean[ii,None])
        info['relerr_fixedN_fixedP']=err(z[:,:,5],z[:,:,15],fp[ii]+Nmean[ii,None])
        info['relerr_fixedP']=err(z[:,:,5],z[:,:,15],fp[ii])
        return {'group':label,'n_heads':len(ii),**info}
    mainrows=[summary(label,idx) for label,idx in selections.items()]
    write('summary.csv',mainrows)
    write('by_head.csv',[summary(label,idx) for label,idx in all_heads.items()])
    profiles=[];binned=[]
    for key in ['SWA','top36','L07','L07Q07','L07Q09','L07Q11','L06Q07']:
        ii=selections[key]
        y=D[ii].sum(0)
        profiles.extend(dict(group=key,d=t,fixed_P=fp[ii,t].mean(),fixed_R=frozen[ii,t].mean(),
                             **stats(y[t])) for t in d)
        for l,r in [(0,0),(1,8),(9,32),(33,64),(65,128),(129,256),(257,512)]:
            binned.append(dict(group=key,d_min=l,d_max=r,**stats(y[l:r+1].sum(0))))
    write('profiles.csv',profiles)
    write('distance_bands.csv',binned)
    out=[]
    src=np.array([r['source'] for r in read('validation_rows.csv')])
    for name in np.unique(src):
        z=rows[src==name].sum(0)
        for label,ii in selections.items():
            a0=z[ii].sum(0)
            out.append(dict(source=name,group=label,**stats(a0[:17],a0[17:])))
    write('by_source.csv',out)
    keys='group abs_N abs_R abs_P abs_X nope_share relerr_P relerr_NP relerr_N_fixedP changed_drop_N changed_drop_X'.split()
    print(*keys)
    for r in mainrows:
        print(*(r[k] if k=='group' else round(r[k],4) for k in keys))

if __name__=='__main__': main()
