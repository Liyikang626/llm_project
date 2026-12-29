"""Collect the static pages and verify every panel against the full integer sweep."""
import csv,hashlib,zipfile
from PIL import Image
from analyze import *
samples=['P001','mean108','visible','mean90']
rows=read(P/'heads.csv')
for tag in samples:
    group=[r for r in rows if r['sample']==tag]
    assert len(group)==480
    with np.load(P/('curves_'+tag+'.npz')) as z:
        allcurves=[]
        for r in group:
            l,h=int(r['layer']),int(r['head'])
            y=z['L%02d'%l][h]
            assert len(y)==(16384 if l%4==0 else 513)
            assert y.argmax()==int(r['d_peak']) and y[1]==float(r['f1']) and np.max(y)==float(r['max'])
        for g in [False,True]:
            ys=np.vstack([z[k]for k in z.files if (int(k[1:])%4==0)==g]).mean(0)
            allcurves.append(dict(sample=tag,attention='Global' if g else 'SWA',cross_head_peak_d=ys.argmax(),f0=ys[0],f1=ys[1],f2=ys[2],max=ys.max()))
    if tag==samples[0]:results=[]
    results.extend(allcurves)
write('head_average.csv',results)
cnt=0
with zipfile.ZipFile(P/'RoPE_60_PNG.zip','w',compression=zipfile.ZIP_STORED) as archive:
    for mode in samples[:3]:
        for l in range(1,21):
            img=P/'figures'/mode/f'layer_{l:02d}.png'
            with Image.open(img) as im:
                assert im.size==(6200,4200)
                im.verify()
            archive.write(img,arcname=str(img.relative_to(P/'figures')))
            cnt+=1
with zipfile.ZipFile(P/'RoPE_60_PNG.zip') as z:assert z.testzip()==None and len(z.namelist())==60
print(cnt,'PNG, 4*480 peak and value checks passed')
