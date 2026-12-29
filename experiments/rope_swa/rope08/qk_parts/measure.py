"""A separate CPU forward pass using the verified 0.8B measurement path."""
import os, sys, time, json, ctypes, hashlib
from pathlib import Path
import numpy as np
BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE.parent))
LAYERS=[i for i in range(1,21) if i%4]
THETA=100000.**(-np.arange(16)/16.)
def kernel(path):
    fn=ctypes.CDLL(str(path)).parts
    fn.argtypes=[ctypes.c_int]+[ctypes.c_void_p]*6
    fn.restype=None
    def run(q,k,lo):
        t=len(q)
        assert q.shape==(t,24,128) and k.shape==(t,4,128) and lo.shape==(t,)
        assert q.dtype==k.dtype==np.float32 and lo.dtype==np.int64
        assert all(x.flags.c_contiguous for x in (q,k,lo))
        assert np.all((np.arange(t)>=lo)&(np.arange(t)-lo<=512)&(lo>=0))
        ang=np.arange(t)[:,None]*THETA[None,:]
        trig=np.concatenate([np.cos(ang),np.sin(ang)],axis=1)
        d=np.zeros((24,513,17)); a=np.zeros((24,11))
        fn(t,*(x.ctypes.data for x in (q,k,lo,trig,d,a)))
        assert np.isfinite(d).all() and np.isfinite(a).all()
        assert np.all(d[:,:,0].sum(1)==(np.arange(t)+1-lo).sum())
        return d,a
    return run

def test(run):
    t=539
    rng=np.random.default_rng(125)
    q=rng.normal(size=(t,24,128)).astype('f')
    k=rng.normal(size=(t,4,128)).astype('f')
    lo=np.maximum(np.where(np.arange(t)<12,0,12),np.arange(t)-512).astype('int64')
    out,stats=run(q,k,lo)
    m,n=np.where((np.arange(t)[None,:]>=lo[:,None])&(np.arange(t)[None,:]<=np.arange(t)[:,None]))
    start=np.flatnonzero(m==n)+1; start=np.r_[0,start[:-1]]
    for h in (0,9,23):
        a,b=q[:,h].astype(float),k[:,h//6].astype(float)
        N=np.einsum('ij,kj->ik',a[:,32:],b[:,32:])[m,n]
        z=(a[m,:16]-1j*a[m,16:32])*(b[n,:16]+1j*b[n,16:32])
        waves=(z*np.exp(-1j*(m-n)[:,None]*THETA)).real
        P,R=waves[:,7],waves.sum(1)
        X,S=R-P,N+R
        cols=[N,R,P,X,S]
        ref=[np.ones(len(S)),*cols,*map(abs,cols),*(x*x for x in [*cols,S-P])]
        expected=np.stack([np.bincount(m-n,weights=x,minlength=513) for x in ref],axis=1)
        np.testing.assert_allclose(out[h],expected,rtol=1e-10,atol=2e-8)
        def winners(v):
            return np.array([v[j:i].argmax() for j,i in zip(start,np.r_[start[1:],len(m)])])
        expected2=[(lo<np.arange(t)).sum(),*((winners(v)!=winners(S)).sum() for v in [R,N+P,N,N+X]),
                   *((np.add.reduceat(x,start)**2/np.bincount(m)).sum() for x in [*cols,S-P])]
        np.testing.assert_allclose(stats[h],expected2,rtol=1e-10,atol=2e-8)
    print('Dense check passed, including d=512, masked gap and reset.',flush=True)

def main():
    import collect as c
    import torch
    shard=int(sys.argv[1]); shards=int(sys.argv[2])
    torch.set_num_threads(int(os.environ['OMP_NUM_THREADS']))
    torch.set_num_interop_threads(1)
    run=kernel(BASE/'parts.so')
    if not shard: test(run)
    info=json.loads((BASE.parent/'data/metadata.json').read_text())
    xs,meta=c.dataset(c.VAL)
    assert {k:meta[k]['sha256'] for k in xs}==info['validation_sha256']
    if not shard:
        with c.CHECKPOINT.open('rb') as fp: assert hashlib.file_digest(fp,'sha256').hexdigest()==info['sha256']
    net=c.load(c.CHECKPOINT)
    def hook(q,k,lo,nf):
        nonlocal layer
        layer+=1
        if layer in LAYERS:
            d,a=run(q,k,lo)
            distances.append(d);queries.append(a)
        return np.zeros((24,1))
    c.rolling=hook
    for j in range(shard,32,shards):
        source,index=c.schedule()[j]
        dest=BASE/'rows'/f'{j:02d}.npz'
        if dest.exists(): continue
        layer=0; distances=[]; queries=[]
        now=time.monotonic()
        with torch.inference_mode():
            z=c.forward(net,xs[source][index],[dict(m=0,n=0)])
        assert layer==20 and len(queries)==15
        assert np.all(np.array(distances)[:,:,:,0].sum(2)==z['count'][0,0])
        tmp=dest.with_suffix('.part.npz')
        np.savez(tmp,dist=distances,query=queries,source=source,index=index,sha=info['sha256'])
        tmp.replace(dest)
        print('finished row',j,source,index,round(time.monotonic()-now,2),'seconds',flush=True)

if __name__=='__main__':main()
