"""Frozen-coefficient RoPE analysis. Run from the directory containing data/."""
import csv
import os
import tempfile
from pathlib import Path
import numpy as np

OUT=Path('swa')
OUT.mkdir(exist_ok=True)
with open('data/summary.csv',encoding='utf-8',newline='') as f:
    rows=list(csv.DictReader(f))
x=np.arange(513)
local=np.array([0,1,2,4,5])
records=[]; removals=[]
curves={}
with np.load('data/fixed.npz',allow_pickle=False) as fixed:
    for model,F in [('baseline',16),('partial',16),('full',64)]:
        r=sorted((v for v in rows if v['model']==model),key=lambda v:tuple(int(v[k]) for k in ('layer','head','i')))
        def values(field):
            return np.asarray([float(v[field]) for v in r]).reshape(6,12,F)
        theta=values('theta')
        z=values('A')+1j*values('B')
        np.testing.assert_allclose(abs(z),values('C'),rtol=1e-12)
        zfixed=np.mean(fixed[model+'_C']*np.exp(1j*theta*fixed[model+'_a']),axis=0)
        for group,coefs in [('visible',z),('fixed108',zfixed)]:
            best=abs(coefs).argmax(-1)
            band=np.array([7]) if F==16 else np.array([27,28,29])
            for l,h in np.ndindex(6,12):
                records.append([model,group,l+1,h,'global' if l==3 else 'local',best[l,h],int(best[l,h] in band),float(abs(coefs[l,h,band]).max())])
            if F!=16: continue
            part=(coefs[...,None]*np.exp(-1j*theta[...,None]*x)).real
            total=part.sum(axis=2)
            peaks=total.argmax(-1)
            removed=(total[:,:,None,:]-part).argmax(-1)
            shift=(removed[local]>=256)&(peaks[local,:,None]<256)
            print(model,group,'i7 wins by layer',(best==7).sum(1),'peak shift by removed frequency',shift.sum((0,1)))
            for l in local:
                for h,i in np.ndindex(12,F):
                    removals.append([model,group,l+1,h,i,peaks[l,h],removed[l,h,i],int(peaks[l,h]<256<=removed[l,h,i])])
            if group=='visible':
                curves[model]=(total[1],total[1]-part[1,:,7],part[1,:,7])
                if model=='baseline':
                    assert (peaks[1]<=5).all() and (part[1,:,7].argmax(-1)==0).all()
                    assert (removed[1,:,7]>=256).sum()==9

def save(file,header,items):
    with (OUT/file).open('w',encoding='utf-8',newline='') as f:
        writer=csv.writer(f);writer.writerow(header.split());writer.writerows(items)
save('dominant.csv','model sample layer head mask dominant_i in_band max_band_C',records)
save('ablation.csv','model sample layer head removed_i original_peak new_peak moved_to_d_ge_256',removals)
save('layer2_curves.csv','model head distance all_terms without_i7 i7_only',
     ([m,h,d,g[h,d],without[h,d],term[h,d]] for m,(g,without,term) in curves.items() for h in range(12) for d in x))

with tempfile.TemporaryDirectory() as tmp:
    os.environ.setdefault('MPLCONFIGDIR',tmp)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    cn=FontProperties(fname='/System/Library/Fonts/Hiragino Sans GB.ttc')
    fig,axes=plt.subplots(3,4,figsize=(15,9.6))
    fig.subplots_adjust(left=.05,bottom=.095,right=.985,top=.84,hspace=.54,wspace=.22)
    col='#006b61'; red='#b75421'; ink='#162e40'
    fig.text(.05,.94,'第 2 层  ·  去掉第 7 号频率后，9 个头的位置曲线峰值移到远端',fontproperties=cn,fontsize=23,color=ink)
    fig.text(.05,.895,'原始 Partial RoPE     /     固定平均系数     /     横轴为相对距离，纵轴为旋转项内积之和',fontproperties=cn,fontsize=13,color=ink)
    fig.text(.705,.895,'●  保留全部频率',fontproperties=cn,fontsize=13,color=col)
    fig.text(.84,.895,'●  仅去除 i = 7',fontproperties=cn,fontsize=13,color=red)
    g,without,_=curves['baseline']
    for h,ax in enumerate(axes.flat):
        ax.axvspan(256,512,color='#f2f5f8')
        ax.axhline(0,linewidth=.65,color='#aebcc7')
        for y,c in [(without[h],red),(g[h],col)]:
            t=int(y.argmax())
            ax.plot(x,y,c=c,lw=1.05)
            ax.scatter(t,y[t],c=c,s=38,edgecolors='white',linewidths=.9,zorder=4)
        ax.set_title(f'Q {h:02d}',loc='left',fontsize=13,weight='bold',color=ink)
        ax.set_title(f'峰值距离   {g[h].argmax()} → {without[h].argmax()}',loc='right',fontproperties=cn,fontsize=11,color=ink)
        ax.set_xlim(-6,518);ax.set_xticks([0,128,256,384,512]);ax.margins(y=.10)
        ax.tick_params(axis='both',length=0,labelsize=9,labelcolor='#526574')
        for sp in ax.spines.values():sp.set_visible(False)
    fig.text(.05,.028,'圆点标出各自的最高点。各头纵轴独立。灰色区域为距离 256–512。曲线由汇总系数重建，不代表真实注意力概率。',fontproperties=cn,fontsize=12,color='#425c6e')
    fig.savefig(OUT/'layer2.png',dpi=160)
    plt.close(fig)
