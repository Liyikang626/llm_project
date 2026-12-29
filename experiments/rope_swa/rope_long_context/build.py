"""Generate an offline, fixed-coefficient RoPE extrapolation diagnostic, without inference."""
import csv, json, math
from pathlib import Path
from collections import defaultdict
import numpy as np
p=Path(__file__).resolve().parent
def read(name):
    with (p.parent/name).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(name,rows):
    with (p/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
w=1e5**(-np.arange(16)/16)
S=math.sqrt(128)
lmax=16384
bins=[(0,1024),(7168,8192),(15360,16384),(31744,32768),(64512,65536)]
points=[0,8192,16383,32767,65535]
freq=[];agg=[];individual=[];summary=[];jsondata={}
for label,name,tag in [('0.8B','rope08/data/rope.csv','partial08'),('0.1B','data/summary.csv','baseline')]:
    source=read(name)
    selected=[r for r in source if r['model']==tag and int(r['layer'])%4==0]
    selected.sort(key=lambda r:tuple(int(r[k]) for k in ('layer','head','i')))
    def vec(k):return np.array([float(r[k]) for r in selected]).reshape(-1,16)
    A,B,C,a,rho=map(vec,['A','B','C','a','rho'])
    assert A.shape[0]==(120 if label=='0.8B' else 12)
    names=[f"L{int(r['layer']):02d} Q{int(r['head']):02d}" for r in selected[::16]]
    assert len(set(names))==len(names) and (vec('n_pairs')==658159463).all()
    np.testing.assert_allclose(vec('theta'),np.broadcast_to(w,A.shape),rtol=1e-7)
    np.testing.assert_allclose(np.hypot(A,B),C,atol=1e-10)
    np.testing.assert_allclose(A,C*np.cos(a*w),atol=1e-8)
    np.testing.assert_allclose(B,C*np.sin(a*w),atol=1e-8)
    jsondata[label]=dict(names=names,A=A.tolist(),B=B.tolist())
    for j in range(16):
        freq.append(dict(model=label,i=j,theta=w[j],period=2*math.pi/w[j],rotation_16k=w[j]*lmax,peak_count=int(np.sum(C.argmax(1)==j)),n_heads=len(A),mean_C=C[:,j].mean(),median_C=np.median(C[:,j]),median_rho=np.median(rho[:,j])))
    for kind,ranges in [('point',[(d,d+1) for d in points]),('bin',bins)]:
        cached={}
        for lo,hi in ranges:
            x=np.arange(lo,hi)[:,None]*w
            t=(A*np.cos(x).mean(0)+B*np.sin(x).mean(0))/S
            cached[hi]=t
            def row(head,u):
                return dict(model=label,head=head,stat=kind,d_min=lo,d_max=hi-1,**{f'f{i}':float(v) for i,v in enumerate(u)},f11_12=float(u[11]+u[12]),all16=float(u.sum()))
            agg.append(row('mean',t.mean(0)))
            individual.extend(row(h,v) for h,v in zip(names,t))
        change=cached[32768]-cached[16384]
        for channel,idx in [('11',[11]),('12',[12]),('11+12',[11,12]),('all16',list(range(16)))]:
            diff=change[:,idx].sum(1)
            summary.append(dict(model=label,stat=kind,channel=channel,n_heads=len(A),mean_diff_32k_minus_16k=diff.mean(),median_diff=np.median(diff),positive_heads=int(np.sum(diff>0)),positive_heads_if_alpha_1=int(np.sum(diff>1))))
write('frequencies.csv',freq);write('scores.csv',agg);write('per_head.csv',individual);write('changes.csv',summary)
print(*[r for r in summary if r['stat']=='bin'],sep='\n')
(p/'index.html').write_text((p/'template.html').read_text().replace('__PAYLOAD__',json.dumps(jsondata,separators=(',',':'))),encoding='utf-8')
