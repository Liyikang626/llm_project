"""Render a local score explorer and check perturbations of the fixed-coefficient curves."""
from pathlib import Path
import csv,numpy as np,json
root=Path(__file__).resolve().parent
source=root.parent/'rope08_fixed'/'data'/'rope.csv'
with source.open() as f:
    a=np.zeros((20,24,16));b=a.copy();used=a.copy()
    for r in csv.DictReader(f):
        idx=(int(r['layer'])-1,int(r['head']),int(r['i']))
        a[idx]=float(r['A']);b[idx]=float(r['B']);used[idx]+=1
assert (used==1).all()
theta=np.array([100000.**(-i/16)for i in range(16)])
slots=np.flatnonzero(np.arange(1,21)%4)
u=a[slots].reshape(-1,16);v=b[slots].reshape(-1,16)
d=np.arange(513);t=theta[:,None]*d
cores=u[:,:,None]*np.cos(t)+v[:,:,None]*np.sin(t)
base=cores.sum(1)
with np.load(root.parent/'rope08_fixed'/'curves_visible.npz') as z:
    np.testing.assert_allclose(base,np.vstack([z[f'L{i+1:02d}']for i in slots]),atol=1e-9)
heads={f'L{l+1:02d}Q{h:02d}':[a[l,h].tolist(),b[l,h].tolist()] for l in slots for h in range(24)}
rows=[];summary=[]
for band,ids in [('high012',[0,1,2]),('i7',[7]),('all',list(range(16)))]:
    part=cores[:,ids].sum(1)
    for half in [32,64,128,256,512]:
        y=base+part*(2.**(-d/half)-1.)
        peak=y.argmax(1);original=base.argmax(1)
        margin=lambda f:f[:,1]-f[:,256:].max(1)
        z=margin(y)-margin(base)
        q=original==1
        summary.append(dict(band=band,half=half,heads=len(y),peak_1=int((peak==1).sum()),previous_1_retained=int((peak[q]==1).sum()),previous_1_count=int(q.sum()),original_1_gap_better=int((z[q]>0).sum()),original_1_gap_change_median=float(np.median(z[q])),all_peak_unchanged=int((peak==original).sum())))
        for j,h in enumerate(heads):
            rows.append(dict(head=h,band=band,half=half,peak_before=int(original[j]),peak_after=int(peak[j]),original1=base[j,1],new1=y[j,1],original428=base[j,428],new428=y[j,428],original512=base[j,512],new512=y[j,512],margin_change=z[j]))
def write(n,r):
    with (root/n).open('w',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(r[0]));w.writeheader();w.writerows(r)
write('by_head.csv',rows);write('summary.csv',summary)
template=root/'template.html'
if template.exists():
    (root/'index.html').write_text(template.read_text().replace('@@DATA@@',json.dumps({'theta':theta.tolist(),'heads':heads},separators=(',',':'))))
