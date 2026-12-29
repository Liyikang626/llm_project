"""Hold mean coefficients fixed while changing only the tested distance or bias."""
import math

import numpy as np

from analysis import DATA, MODES, B, P, N, A, read, write

def scan(mode):
    folder = DATA/mode
    coeffs = read(folder/'rope.csv')
    d = np.arange(513)
    result = []
    for row in read(folder/'heads.csv'):
        l,h = int(row['layer']),int(row['head'])
        if l==4:
            continue
        values = [r for r in coeffs if int(r['layer'])==l and int(r['head'])==h]
        values.sort(key=lambda r:int(r['i']))
        assert int(values[7]['i'])==7
        def col(k):
            return np.array([float(r[k]) for r in values])[:,None]
        phase = col('theta')*d
        curves = (col('A')*np.cos(phase)+col('B')*np.sin(phase))/math.sqrt(128)
        term7 = curves[7]
        bias = -float(row['slope'])*d
        # Unrotated content products are fixed w.r.t. d and cancel in all contrasts.
        rope = curves.sum(axis=0)
        full = rope+bias
        profile = [full,full-term7,rope,rope-term7]
        result.append([mode,l,h,float(values[7]['C']),float(values[7]['a']),float(row['slope']),
                       term7[0]-term7[-1],-bias[-1],full[0]-full[-1],*[x.argmax() for x in profile]])
    return result

def report(modes):
    combined = []
    for m in modes:
        rows=scan(m)
        combined+=rows
        for layer in [None,2]:
            a=np.array([x[1:] for x in rows if layer is None or x[1]==layer],float)
            full,drop7,nobias,dropboth=a[:,-4:].T
            changes=[int(np.sum((u<256)&(v>=256))) for u,v in [(full,drop7),(nobias,dropboth),(full,nobias),(full,dropboth)]]
            print(m,layer,len(a),'shifts',changes,'mean i7 delta',a[:,5].mean(),'mean bias delta',a[:,6].mean())
            if not layer and m in (B,P):
                assert changes[0]==(47 if m==B else 27)
    if tuple(modes)==MODES:
        write(DATA/'window_effect.csv','model layer head C7 a7 slope contrast_7 contrast_bias contrast_all peak_all peak_drop_7 peak_drop_bias peak_drop_both',combined)

if __name__=='__main__':
    report(MODES)
