"""Compare pre-specified predictions with C peaks in both sampling regimes."""
import csv,math
import numpy as np
from predictions import P,WINDOWS,SPECIAL,THETA,SWA,K,CANDIDATES,tab,predictions
SAMPLES=('visible','common')
MODELS=('fixed','half_round','cos_round','cov_round','band','half_admissible','cos_grid','cov_grid')

def modes(v):
    counts=np.bincount(v,minlength=16)
    return np.flatnonzero(counts==counts.max()),counts

def read():
    shape=(2,len(WINDOWS),6,12,16)
    data={k:np.full(shape,np.nan) for k in ('C','mean_C','a','rho')}
    with (P/'frequencies.csv').open() as f:
        for r in csv.DictReader(f):
            ix=(SAMPLES.index(r['sample']),WINDOWS.index(int(r['window'])),int(r['layer'])-1,
                int(r['head']),int(r['i']))
            assert np.isnan(data['C'][ix])
            for k,v in data.items():
                v[ix]=float(r[k] or 'nan')
    for k in ('C','mean_C'):
        assert np.isfinite(data[k]).all()
    return data

def main():
    data=read()
    C=data['C']
    order=np.argsort(C,axis=-1)[...,::-1]
    peak=order[...,0]
    indiv=data['mean_C'].argmax(-1)
    pred=[predictions(w) for w in WINDOWS]
    tab('predictions.csv',pred)
    heads=[]
    for z,u,l,h in np.ndindex(peak.shape):
        ix=z,u,l,h
        w=WINDOWS[u]
        i=peak[ix]
        j=order[ix][1]
        v=C[ix]
        assert v[i]>v[j]
        p=ix+(i,)
        heads.append(dict(window=w,sample=SAMPLES[z],layer=l+1,head=h,kv_head=h//3,
            peak_i=i,theta=THETA[i],W_theta=w*THETA[i] if l!=3 else '',period=math.tau/THETA[i],
            C=v[i],a=data['a'][p],rho=data['rho'][p],mean_C=data['mean_C'][p],
            runner_up_i=j,runner_up_C=v[j],peak_ratio=v[i]/v[j],peak_fraction=v[i]/v.sum(),
            mean_C_peak_i=indiv[ix],same_peak_visible_common=bool(peak[0,u,l,h]==peak[1,u,l,h])))
    tab('heads.csv',heads)
    stats=[];scores=[];fits=[]
    for z,sample in enumerate(SAMPLES):
        for name,layers in [('SWA',SWA),*((str(l),[l]) for l in range(1,7))]:
            idx=np.array(layers)-1
            v=peak[z][:,idx].reshape(8,-1)
            raw=indiv[z][:,idx].reshape(8,-1)
            mag=C[z][:,idx].reshape(8,-1,16)
            coh=data['rho'][z][:,idx].reshape(8,-1,16)
            coh_max=np.take_along_axis(coh,v[...,None],axis=-1).squeeze(-1)
            modals=[]
            for u,w in enumerate(WINDOWS):
                m,count=modes(v[u])
                modals.append(m)
                stats.append(dict(sample=sample,layer=name,window=w,heads=len(v[u]),
                    mode='/'.join(map(str,m)),votes=int(count.max()),mean_i=v[u].mean(),
                    median_i=np.median(v[u]),mean_C_peak=mag[u].mean(0).argmax(),
                    E_C_mode='/'.join(map(str,modes(raw[u])[0])),
                    median_peak_rho=np.median(coh_max[u]),median_peak_share=np.median(mag[u].max(1)/mag[u].sum(1)),
                    same_common=int((peak[0,u,idx]==peak[1,u,idx]).sum()),
                    **{f'i{k}':n for k,n in enumerate(count)}))
            if name=='4':
                continue
            x=np.log2(WINDOWS)
            for label,y in [('mean_i',v.mean(1)),('median_i',np.median(v,axis=1)),('mode_i',np.array([np.mean(a) for a in modals]))]:
                slope,intercept=np.polyfit(x,y,1)
                err=y-(slope*x+intercept)
                ss=((y-y.mean())**2).sum()
                const=np.log(WINDOWS)-y/K
                fits.append(dict(sample=sample,layer=name,metric=label,slope=slope,intercept=intercept,
                    R2=1-(err@err)/ss if ss>0 else '',fixed_slope=K*math.log(2),c_geomean=np.exp(const.mean()),
                    c_round_lower=np.exp(const.max()-.5/K),c_round_upper=np.exp(const.min()+.5/K),
                    tied_windows=sum(len(m)>1 for m in modals)))
            for model in MODELS:
                target=np.array([p[model] for p in pred])
                diff=np.abs(v-target[:,None])
                ok=[int(value in m) for value,m in zip(target,modals)]
                use=np.isin(WINDOWS,SPECIAL)
                scores.append(dict(sample=sample,layer=name,model=model,head_hits=int((diff==0).sum()),
                    heads=diff.size,mode_hits=sum(ok),windows=len(WINDOWS),mae=diff.mean(),
                    special_hits=int((diff[use]==0).sum()),special_heads=diff[use].size,
                    mean_C_hits=int((raw==target[:,None]).sum()),
                    **{f'w{w}':int((diff[u]==0).sum()) for u,w in enumerate(WINDOWS)}))
    tab('modes.csv',stats);tab('theory_scores.csv',scores);tab('fits.csv',fits)
    print('SWA | all visible pairs')
    for r in stats[:8]:
        print(r['window'],r['mode'],r['votes'],'median rho',round(r['median_peak_rho'],3),
              'same peak',r['same_common'],'top E[C]',r['E_C_mode'])
    for r in scores[:8]:
        print(r['model'],r['head_hits'],r['mode_hits'],r['mae'])
    print(fits[2])
if __name__=='__main__':main()
