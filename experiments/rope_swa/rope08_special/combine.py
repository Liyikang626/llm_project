"""Compact the 32 row-level accumulators on the cluster before transfer."""
from pathlib import Path
import numpy as np, json, hashlib,csv
P=Path(__file__).resolve().parent
sources=['climbmix','megamath-web-pro','swallowcode-v2']
info=json.loads((P/'data/metadata.json').read_text())
N=len(sources)
d=np.zeros((N,20,24,6,514))
a=np.zeros((N,20,24,2,5,13))
g=np.zeros((N,20,24,4,514))
manifest=[]
for j,r in enumerate(csv.DictReader(open(P/'data/validation_rows.csv'))):
    path=P/'attention'/f'row_{j:02d}.npz'
    assert int(r['order'])==j
    ix=sources.index(r['source'])
    with np.load(path) as t:
        assert str(t['sha'])==info['sha256'] and str(t['source'])==r['source']
        assert int(t['row'])==int(r['row'])
        D,A,G=t['dist'],t['aux'],t['content']
        assert np.isfinite(D).all() and np.isfinite(A).all()
        assert (D>=0).all() and (G>=0).all()
        np.testing.assert_allclose(D.sum(-1),np.repeat(A[:,:,1,:1,0],6,axis=-1),atol=1e-7)
        d[ix]+=D;a[ix]+=A;g[ix]+=G
        manifest.append(dict(index=j,source=r['source'],row=r['row'],sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                     local=len(t['loc']),local_long=int(A[0,0,1,0,0]),global_q=len(t['glob']),global_long=int(A[3,0,1,0,0])))
assert len(manifest)==32
np.savez_compressed(P/'attention_by_source.npz',dist=d,aux=a,content=g,sources=sources,sha=info['sha256'])
with open(P/'row_checks.csv','w') as f:
    w=csv.DictWriter(f,list(manifest[0]))
    w.writeheader();w.writerows(manifest)
print('Complete',a.sum(0)[0,0,:,0,0],a.sum(0)[3,0,:,0,0],hashlib.sha256((P/'attention_by_source.npz').read_bytes()).hexdigest())
