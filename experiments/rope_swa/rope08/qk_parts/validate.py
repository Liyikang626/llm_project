"""Check against the 108 original hand-picked pairs; keep this biased subset separate."""
import numpy as np
from report import read, stats, write, THETA, LAYERS, BASE

def fixed():
    with np.load(BASE.parent/'data'/'fixed.npz',allow_pickle=False) as raw:
        ds=raw['distance']
        waves=raw['C']*np.cos(THETA*(ds[:,None,None,None]-np.nan_to_num(raw['a'])))
        P=waves[...,7]
        N=np.nansum(raw['qk'][...,32:],axis=-1)
        R=waves.sum(-1)
        np.testing.assert_allclose(R,raw['rope_dot'],atol=1e-9)
        np.testing.assert_allclose(N,raw['nope_sum'],atol=1e-9)
        S=N+R
        np.testing.assert_allclose(S,raw['logit']*np.sqrt(128),atol=1e-9)
    labels=np.array([(l-1,h) for l in LAYERS for h in range(24)])
    C7=[float(r['C']) for r in read('rope.csv') if int(r['layer']) in LAYERS and r['i']=='7']
    groups={'SWA':labels,'top36':labels[np.argsort(-np.array(C7))[:36]],'L07':labels[labels[:,0]==6],
            'L07Q07':[[6,7]],'L07Q09':[[6,9]],'L06Q07':[[5,7]]}
    out=[]
    for name,group in groups.items():
        l,h=np.array(group).T
        components=[u[:,l,h] for u in [N,R,P,R-P,S]]
        z=np.array([components[0].size,*[c.sum() for c in components],
                    *[abs(c).sum() for c in components],*[np.square(c).sum() for c in components],
                    np.square((S-P)[:,l,h]).sum()])
        out.append(dict(group=name,**stats(z)))
    write('fixed108_only.csv',out)
    print('108 sample pairs, mean distance',ds.mean(),'d<=64',sum(ds<=64))
    print([(v['group'], round(v['nope_share'],5)) for v in out])

if __name__=='__main__': fixed()
