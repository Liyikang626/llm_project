"""Post-hoc: compare grouped amplitude and conditional peak statistics by layer.
A sum of magnitudes describes a budget, not a sum of attention probabilities.
"""
import numpy as np
from collections import Counter
from predictions import P,tab,WINDOWS,LOCAL,CANDIDATES
from validate import read
def run():
    rs=read('frequencies.csv')
    peaks=read('heads.csv')
    groups=[]
    scores=[]
    for sample in ('visible','common'):
        for m in WINDOWS:
            C=np.zeros((6,12,16));U=np.zeros_like(C)
            for r in rs:
                if (r['mode'],r['sample'])!=(m,sample):continue
                key=(int(r['layer'])-1,int(r['head']),int(r['i']))
                C[key]=float(r['C']);U[key]=float(r['u'])
            band=(U>=6.5)&(U<=86/12+1e-9)
            assert np.all(band[LOCAL].sum(-1)==(1 if m=='w512' else 9))
            for l in [None]+list(LOCAL):
                ids=LOCAL if l is None else [l]
                subset=[r for r in peaks if r['mode']==m and r['sample']==sample and int(r['layer'])-1 in ids]
                n=len(subset)
                ins=[r for r in subset if 6.5<=float(r['u'])<=86/12+1e-9]
                mode=Counter(r['i'] for r in subset);v=max(mode.values())
                def ranks(z):return '/'.join(sorted([j for j in z if z[j]==max(z.values())],key=int))
                fraction=(C*band).sum(-1)/C.sum(-1)
                groups.append(dict(sample=sample,mode=m,layer='SWA' if l is None else l+1,n_heads=n,mode_i=ranks(mode),votes=v,
                                   inside=len(ins),in_band_median_x=np.median([float(r['x']) for r in ins]) if ins else '',
                                   all_median_x=np.median([float(r['x']) for r in subset]),
                                   mean_top_share=np.mean([float(r['top_share']) for r in subset]),
                                   mean_band_share=fraction[ids].mean(),
                                   median_band_share=np.median(fraction[ids]),
                                   same_sampling=sum(r['same_sampling']=='True' for r in subset)))
        M=('d480','d512','d544')
        chosen=[r for r in peaks if r['mode'] in M and r['layer']!='4' and r['sample']==sample]
        assert len(chosen)==180
        for rule,x in CANDIDATES.items():
            rr=[z for z in read('scores.csv') if z['mode'] in M and z['sample']==sample and z['rule']==rule]
            assert len(rr)==3
            dist=np.abs(np.log(np.array([float(a['x']) for a in chosen])/x))
            scores.append(dict(sample=sample,rule=rule,target=x,**{r['mode']:r['votes'] for r in rr},
                               votes=sum(int(r['votes']) for r in rr),mode_hit=sum(int(r['mode_hit']) for r in rr),
                               median_abs_log_error=np.median(dist),mean_abs_log_error=np.mean(dist)))
    tab('by_layer.csv',groups);tab('candidate_summary.csv',scores)
if __name__=='__main__':run()
