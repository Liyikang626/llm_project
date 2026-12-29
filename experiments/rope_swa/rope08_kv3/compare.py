"""Relative distance tests on the actual, unscaled dot product. No softmax."""
from analyze import *
def contrast():
    S,B,R,O,V,N,mat,ns,rows=load()
    data=[];by=[];pert=[]
    rng=np.random.default_rng(50)
    src=np.array([r['source']for r in rows])
    sample=np.hstack([rng.choice(j,(10000,len(j)))for s in sorted(set(src))for j in [np.where(src==s)[0]]])
    w=np.eye(32)[sample].sum(1)
    total=(w*ns).sum(1)
    assert np.all(total>0)
    w=w/total[:,None]
    for u,h in enumerate(H):
        f=S[u,:16]*Z
        no=V[u,1]-f.sum(0);assert np.allclose(no,S[u,16]*Z)
        y=V[u,1]
        groups=dict(original=y,pre=V[u,0],drop0=y-f[0],drop7=y-f[7],keep0and7=no+f[0]+f[7],keep0to7=no+f[:8].sum(0),drop1to6=y-f[1:7].sum(0),rope_only=f.sum(0))
        for name,a in groups.items():
            r=np.argsort(-a)
            data.append(dict(label=t(h),condition=name,peak=r[0],runner_up=r[1],peak_value=a.max(),runner_up_value=a[r[1]],gap_over_all=a[1]-max(a[0],a[2:].max()),**{f'd{d}':a[d] for d in (0,1,2,7,20,428)}))
        for i in range(16):
            a=y-f[i]
            pert.append(dict(label=t(h),i=i,peak=a.argmax(),nearest_challenger=max([0,*range(2,513)],key=lambda j:a[j]),gap_over_all=a[1]-max(a[0],a[2:].max()),**{f'd{d}':a[d]for d in (0,1,2,7,428)}))
        # Every iteration compares d=1 to *all* other distances on the same resampled rows.
        boot=np.einsum('bn,nd->bd',w,mat[:,u,1,:],optimize=False)
        assert np.isfinite(boot).all()
        gap=boot[:,1]-np.maximum(boot[:,0],boot[:,2:].max(1))
        by.append(dict(label=t(h),mean_peak_d=y.argmax(),original_gap=y[1]-max(y[0],y[2:].max()),boot_lo=np.quantile(gap,.025),boot_hi=np.quantile(gap,.975),fraction_peak1=np.mean(gap>0)))
    save('peak_changes.csv',data);save('drop_one.csv',pert);save('gap_uncertainty.csv',by)
if __name__=='__main__':contrast()
