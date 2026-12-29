"""Secondary, descriptive i=0 check. Peaks are computed on coefficient curves."""
from predictions import P,tab
from validate import read
from collections import defaultdict,Counter
import numpy as np
def main():
    groups=defaultdict(list)
    for suffix in ('reference/window8.csv','frequencies.csv'):
        for r in read(suffix):
            l,g,w=[int(r[k]) for k in ('layer','head','window')]
            if l==4 or r.get('mode')=='w512':continue
            m=r.get('mode','w'+str(w))
            groups[m,w,r['sample'],l,g].append(r)
    out=[];summary=[]
    for (m,w,s,l,g),arr in groups.items():
        arr.sort(key=lambda r:int(r['i']))
        assert len(arr)==16 and float(arr[0]['theta'])==1
        A,B,C,theta=[np.array([float(r[k]) for r in arr]) for k in ('A','B','C','theta')]
        d=np.arange(w+1)[:,None]
        f=(np.cos(theta*d)*A+np.sin(theta*d)*B)/128**.5
        total=f.sum(1)
        out.append(dict(mode=m,window=w,sample=s,layer=l,head=g,kv=g//3,peak_i=int(C.argmax()),C0=C[0],
                        a0=float(arr[0]['a']),rho0=float(arr[0]['rho']),max_C=C.max(),
                        fixed_peak=int(total.argmax()),no_i0_fixed_peak=int(f[:,1:].sum(1).argmax()),
                        margin_self=total[1]-total[0],contrib_i0_self=f[1,0]-f[0,0],
                        margin_d2=total[1]-total[2],contrib_i0_d2=f[1,0]-f[2,0]))
    assert len(out)==12*2*60
    for m,w,s in dict.fromkeys((r['mode'],r['window'],r['sample']) for r in out):
        R=[r for r in out if (r['mode'],r['sample'])==(m,s)]
        heads=[r for r in R if r['peak_i']==0]
        top=max(R,key=lambda r:r['C0'])
        first,=[r for r in R if r['layer']==2 and r['head']==0]
        label=lambda r:f"L{r['layer']:02d}Q{r['head']:02d}"
        row=dict(mode=m,window=w,sample=s,max_C0_head=label(top),max_C0=top['C0'],a0=top['a0'],rho0=top['rho0'],
                 high=top['peak_i'],fixed_peak=top['fixed_peak'],without0=top['no_i0_fixed_peak'],
                 share_of_peak=top['C0']/top['max_C'],count=len(heads),i0_heads=' '.join(map(label,heads)),
                 layer2_count=sum(r['layer']==2 for r in heads),L02Q00_C0=first['C0'],L02Q00_a0=first['a0'])
        summary.append(row)
        if s=='visible':print(m,*[row[k] for k in ['max_C0_head','high','fixed_peak','without0','i0_heads']],round(top['C0'],3),round(top['a0'],3))
    tab('i0_heads.csv',out);tab('i0_by_window.csv',summary)
if __name__=='__main__':main()
