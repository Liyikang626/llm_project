"""Cluster progress check: print only complete 32-row measurements, no interpolation."""
import sys,json
import numpy as np
from probe_steps import HERE, ANCHORS, GRID, REUSED
job=int(sys.argv[1])
with np.load(HERE.parent/'aggregates.npz',allow_pickle=False) as x:
    old=x['sums']
for run,steps in [('original',ANCHORS),(f'replay-{job}',GRID)]:
    print(run,'step SWA% L1% L2% L3% L4% L5% L6% R N')
    for s in steps:
        d=HERE/run/'rows'/f'trajectory_{s:04}'
        if run=='original' and s in REUSED:
            a=old[s//200]
        elif run!='original' and s==0:
            assert json.loads((HERE/run/'check_0000.json').read_text())['different']==0
            a=old[0]
        elif len(list(d.glob('[0-9][0-9].npy')))==32:
            a=np.stack([np.load(d/f'{i:02}.npy',allow_pickle=False) for i in range(32)])
        else:continue
        assert a.shape==(32,6,12,18)
        a=a.sum((0,2))
        assert np.all(a[[0,1,2,4,5],0]==195817384*12) and a[3,0]==658159463*12
        sw=a[[0,1,2,4,5]].sum(0)
        fmt=lambda v:f'{100*v[5]/(v[4]+v[5]):.2f}'
        print(s,fmt(sw),*map(fmt,a),*(round(v,2) for v in sw[4:6]/sw[0]))
