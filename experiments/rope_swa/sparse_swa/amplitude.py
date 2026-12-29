"""Fit the phase and coherent amplitude on the same 32 full validation rows as the baseline."""
import math,json
import numpy as np
from analyze import ROOT,SOURCES,REF,TESTS,ORDER,VHASH,meta,write,read,validate
LOCAL=[0,1,2,4,5]
def from_previous(m):
    records=read('references/'+m+'_rope.csv')
    for r in records:
        assert r['model']==m
        yield int(r['layer']),int(r['head']),int(r['i']),float(r['A']),float(r['B']),float(r['mean_C']),int(r['n_pairs'])
def measured(m):
    with np.load(ROOT/'amplitudes'/(m+'.npz'),allow_pickle=False) as z:
        meta1=json.loads(str(z['metadata']));cnt=z['counts'];x=z['sums']
    assert meta1['checkpoint_sha256']==validate(m)[0]['checkpoint_sha256']
    assert meta1['validation_sha256']==VHASH and meta1['rows']==read('references/validation_rows.csv')
    assert not meta1['alibi'] and meta1['mode']==m
    assert x.shape==(32,6,12,304) and cnt.shape==(32,6,2) and np.isfinite(x).all()
    sums=x.sum(0);n=cnt.sum(0)[:,0]
    assert (n[LOCAL]==195817384).all() and n[3]==658159463
    f,d,planes=meta(m)
    assert d==meta1['local_divisor_squared'] and meta1['local_active_pairs']==[[i,i+16] for i in planes]
    for l in range(6):
        for h in range(12):
            for i in (range(16) if l==3 else planes):
                a,b,c=sums[l,h,[i,i+16,i+32]]/n[l]
                yield l+1,h,i,a,b,c,n[l]
def each(m):
    source=from_previous(m) if m in ('baseline','swa16_nope') else measured(m)
    f,d,planes=meta(m)
    out=[]
    for l,h,i,a,b,mu,n in source:
        assert l==4 or i in planes
        theta=100000.**(-i/16)
        C=math.hypot(a,b)
        phi=math.atan2(b,a)
        shift=((phi if phi>0 else phi+2*math.pi)/theta if C else None)
        rho=C/mu if mu else None
        assert not C or (0<shift<=2*math.pi/theta and 0<=rho<=1+1e-9)
        divisor=128 if l==4 else d
        out.append(dict(mode=m,layer=l,head=h,kv_head=h//3,i=i,theta=theta,C=C,a=shift,rho=rho,
                        mean_C=mu,A=a,B=b,divisor_sq=divisor,C_logit=C/math.sqrt(divisor),
                        mean_C_logit=mu/math.sqrt(divisor),n_pairs=n))
    assert len(out)==12*(5*len(planes)+16)
    return out
def main():
    details=[]; totals=[]
    for m in ORDER:
        rows=each(m)
        details+=rows
        for layer in ['SWA',1,2,3,4,5,6]:
            group=[r for r in rows if (r['layer']!=4 if layer=='SWA' else r['layer']==layer)]
            n=60 if layer=='SWA' else 12
            heads={}
            for r in group:
                heads.setdefault((r['layer'],r['head']),[]).append(r)
            assert len(heads)==n
            wins=sum(max(g,key=lambda r:r['C'])['i']==7 for g in heads.values())
            tab=[r for r in group if r['i']==7]
            assert len(tab)==n
            a=sum(r['C'] for r in group)
            totals.append(dict(mode=m,layer=layer,head_count=n,heads_peak_7=wins,
                    C7_mean=np.mean([r['C'] for r in tab]),C7_logit_mean=np.mean([r['C_logit'] for r in tab]),
                    C7_fraction=sum(r['C'] for r in tab)/a,
                    C5to8_fraction=sum(r['C'] for r in group if 5<=r['i']<=8)/a,
                    rho7_mean=np.mean([r['rho'] for r in tab]),
                    remaining_sum_C_per_head=a/n,
                    sum_C_logit_per_head=sum(r['C_logit'] for r in group)/n))
            if layer=='SWA':print(m,wins,*(round(totals[-1][k],5) for k in ('C7_fraction','C5to8_fraction','C7_mean','C7_logit_mean','rho7_mean')))
    write('frequencies.csv',details)
    write('amplitude_summary.csv',totals)
if __name__=='__main__':main()
