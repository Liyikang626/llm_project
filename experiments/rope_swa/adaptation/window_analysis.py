"""Use averaged, pre-RoPE coefficients for a distance scan and an RMSNorm bound."""
from pathlib import Path
import csv
import numpy as np
from collections import defaultdict

P=Path(__file__).resolve().parent
def read(f):
    with (P/f).open(encoding='utf-8-sig',newline='') as stream:
        return list(csv.DictReader(stream))
def save(f,rows):
    with (P/f).open('w',encoding='utf-8',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

W=512
scale=np.sqrt(128.)
x=np.arange(W+1)
xc=x-x.mean()
def describe(y):
    slope=y@xc/(xc@xc)
    res=y-y.mean()-slope*xc
    return dict(start=y[0],end=y[-1],end_drop=y[0]-y[-1],span=np.ptp(y),
                slope=slope,intercept=y.mean()-slope*W/2,linear_R2=1-res@res/np.sum((y-y.mean())**2),
                decreases=int((np.diff(y)<0).all()),peak_distance=int(y.argmax()))
def main():
    rows=read('../drop78/frequencies.csv')+read('../rope08/data/rope.csv')
    geometry=[]
    for i in range(16):
        t=100000.**(-i/16)
        geometry.append(dict(i=i,theta=t,period=2*np.pi/t,radians=t*W,cycles=t*W/(2*np.pi),
                             endpoint_factor=2*abs(np.sin(t*W/2)),monotone_possible=int(t*W<=np.pi)))
    save('geometry.csv',geometry)
    heads=defaultdict(list)
    for r in rows:
        l,h=int(r['layer']),int(r['head'])
        if l%4:heads[r['model'],l,h].append(r)
    scans=[]; spectra=[]; aggregate=defaultdict(list)
    for (m,l,h),rs in sorted(heads.items()):
        ii=np.array([int(r['i']) for r in rs])
        assert np.array_equal(ii,[i for i in range(16) if m!='drop78' or i not in (7,8)])
        ts=np.array([float(r['theta']) for r in rs])
        A,B,C,mu,phase,rho=np.array([[float(r[k]) for k in ('A','B','C','mean_C','a','rho')] for r in rs]).T
        np.testing.assert_allclose(ts,100000.**(-ii/16),rtol=1e-10)
        np.testing.assert_allclose(C,np.hypot(A,B),rtol=1e-9)
        z=ts[:,None]*x
        y=(A[:,None]*np.cos(z)+B[:,None]*np.sin(z))/scale
        np.testing.assert_allclose(y,(C[:,None]/scale)*np.cos(z-(phase*ts)[:,None]),atol=1e-8)
        meta=dict(model=m,layer=l,head=h,peak_i=ii[C.argmax()])
        scans.append(dict(**meta,**describe(y.sum(0))))
        for j,i in enumerate(ii):
            f=y[j]
            E=C[j]*geometry[i]['endpoint_factor']/scale
            v=dict(**meta,i=i,C=C[j],mu=mu[j],rho=rho[j],A=A[j],B=B[j],phase_deg=np.degrees(phase[j]*ts[j]),
                   **describe(f),endpoint_bound=E,endpoint_fraction=(f[0]-f[-1])/E)
            assert abs(v['endpoint_fraction'])<=1.0000001
            spectra.append(v)
            aggregate[m,i].append(v)
    save('single_frequencies.csv',spectra)
    save('all_rotated.csv',scans)
    out=[]
    for (m,i),rs in sorted(aggregate.items()):
        median=lambda k:float(np.median([v[k] for v in rs]))
        out.append(dict(model=m,i=i,n=len(rs),wins=sum(v['peak_i']==i for v in rs),
                        higher_near=sum(v['end_drop']>0 for v in rs),decreasing=sum(v['decreases'] for v in rs),
                        mean_C=np.mean([v['C'] for v in rs]),mean_mu=np.mean([v['mu'] for v in rs]),
                        **{'median_'+k:median(k) for k in ('C','rho','end_drop','span','endpoint_fraction','slope','linear_R2')}))
    save('frequency_stats.csv',out)
    # Counterfactual upper bound with all inputs to the two final RMSNorm gains held fixed.
    digests={r['model']:r['checkpoint_sha256'] for r in read('../drop78/validation.csv')}
    gain={}
    for r in read('gains.csv'):
        assert digests[r['model']]==r['sha256']
        gain[r['model'],int(r['layer']),int(r['i'])]=np.array([float(r[k]) for k in ('gq1','gq2','gk1','gk2')])
    assert len(gain)==288
    bounds=[]
    for ref in ['partial47172','baseline']:
        for l in (1,2,3,5,6):
            original=gain[ref,l,9]
            retrained=gain['drop78',l,9]
            assert np.all(original!=0)
            ratios=np.abs((retrained/original).reshape(2,2))
            mul=ratios.max(1).prod()
            mu=lambda m:np.mean([v['mu'] for v in aggregate[m,9] if v['layer']==l])
            bounds.append(dict(reference=ref,layer=l,old_q9_k25=original[0]*original[3],
                               new_q9_k25=retrained[0]*retrained[3],
                               old_q25_k9=original[1]*original[2],new_q25_k9=retrained[1]*retrained[2],
                               max_multiplier=mul,old_mu=mu(ref),mu_bound=mul*mu(ref),retrained_mu=mu('drop78')))
    save('gain_bounds.csv',bounds)
    for r in out:
        if r['i'] in (7,9) and (r['model'] in ['partial47172','drop78'] or r['i']==7):
            print(r)
    for m in ('partial47172','baseline','drop78','partial08'):
        vec=[r for r in scans if r['model']==m]
        print(m,'all terms',len(vec),'endpoint positive',sum(r['end_drop']>0 for r in vec),
              'negative slope',sum(r['slope']<0 for r in vec),'strictly decreasing',sum(r['decreases'] for r in vec))
if __name__=='__main__':main()
