"""Real softmax, conditional distance distributions and frozen Q/K counterfactuals."""
from pathlib import Path
import os,sys,ctypes,time,json,csv,hashlib
import numpy as np
import collect as c
import torch
P=Path(__file__).resolve().parent

def setup():
    f=ctypes.CDLL(str(P/'attention.so')).measure
    f.argtypes=[ctypes.c_int]*3+[ctypes.c_void_p]*10
    f.restype=None
    ang=np.arange(16384)[:,None]*c.THETA
    tab=np.ascontiguousarray(np.c_[np.cos(ang),np.sin(ang)])
    def run(q,k,ids,x,start,peaks,wide):
        L=len(x)
        assert q.dtype==k.dtype==np.float32 and q.shape==(L,24,128) and k.shape==(L,4,128)
        assert x.dtype==ids.dtype==start.dtype==peaks.dtype==np.int32 and peaks.shape==(24,)
        assert ((ids>=0)&(ids<L)&(ids>start[ids])).all() and peaks.max()<16 and peaks.min()>=0
        dist,stats,content=np.zeros((24,6,514)),np.zeros((24,2,5,13)),np.zeros((24,4,514))
        args=ids,x,start,q,k,peaks,tab,dist,stats,content
        assert all(a.flags.c_contiguous for a in args)
        f(L,len(ids),int(wide),*(a.ctypes.data for a in args))
        assert np.isfinite(stats).all()
        np.testing.assert_allclose(dist.sum(-1),(ids-start[ids]>=512).sum(),atol=1e-8)
        np.testing.assert_allclose(stats[:,0,:,0],len(ids))
        if not wide: assert (dist[:,:,513]==0).all()
        return dist,stats,content
    return run

def test(run):
    rng=np.random.default_rng(37);T=580
    q=rng.normal(size=(T,24,128)).astype('f');k=rng.normal(size=(T,4,128)).astype('f')
    x=rng.integers(0,42,T,dtype='i');start=np.where(np.arange(T)<9,0,9).astype('i')
    idx=np.array([1,5,10,15,250,521,541,579],dtype='i');peaks=np.arange(24,dtype='i')%16
    for wide in [False,True]:
        d,a,g=run(q,k,idx,x,start,peaks,wide)
        for h in (0,5,7,18,20,23):
            hist=np.zeros((6,514)); tags=np.zeros((4,514))
            for t in idx:
                if t-start[t]<512:continue
                ix=np.arange(t,max(start[t],0 if wide else t-512)-1,-1)
                u=q[t,h].astype('d');v=k[ix,h//6].astype('d')
                prod=(u[:16]-1j*u[16:32])*(v[:,:16]+1j*v[:,16:32])
                p=(prod*np.exp(-1j*(t-ix)[:,None]*c.THETA)).real
                r=p.sum(-1);s=r+v[:,32:]@u[32:];i=peaks[h]
                b=np.minimum(513,t-ix)
                for m,z in enumerate([s,s-p[:,i],s-p[:,i]+prod[:,i].real,s-p[:,7],r]):
                    prob=np.exp((z-z.max())/np.sqrt(128))
                    np.add.at(hist[m],b,prob/prob.sum())
                hist[5,b[s.argmax()]]+=1
                np.add.at(tags[0],b,(ix<t)&(x[ix]==x[t]))
                np.add.at(tags[1],b,(ix<t)&(ix>start[t])&(x[ix-1]==x[t]))
                if t+1<T:np.add.at(tags[2],b,(ix<t)&(x[ix]==x[t+1]))
                np.add.at(tags[3],b,ix==start[t])
            np.testing.assert_allclose(tags,g[h],atol=1e-12)
            np.testing.assert_allclose(hist,d[h],atol=1e-11)
    print('Softmax and intervention checks passed',flush=True)

def main():
    shard,shards=map(int,sys.argv[1:3])
    torch.set_num_threads(int(os.environ['OMP_NUM_THREADS']));torch.set_num_interop_threads(1)
    run=setup();test(run)
    info=json.loads((P/'data/metadata.json').read_text())
    xs,meta=c.dataset(c.VAL)
    assert {k:meta[k]['sha256'] for k in xs}==info['validation_sha256']
    if not shard:
        with c.CHECKPOINT.open('rb') as fp: assert hashlib.file_digest(fp,'sha256').hexdigest()==info['sha256']
    model=c.load(c.CHECKPOINT)
    peaks=np.full((20,24),-1,dtype='i')
    for r in csv.DictReader(open(P/'data/peaks.csv')):
        peaks[int(r['layer'])-1,int(r['head'])]=int(r['peak_i'])
    assert (peaks>=0).all()
    def hook(q,k,low,n):
        layer=len(layers);wide=layer%4==3
        assert np.array_equal(low,start if wide else np.maximum(start,t-512))
        layers.append(run(q,k,glob if wide else loc,x,start,peaks[layer],wide))
        return np.zeros((24,1))
    c.rolling=hook
    (P/'attention').mkdir(exist_ok=True)
    for j in range(shard,32,shards):
        src,row=c.schedule()[j]
        x=xs[src][row].astype('i');t=np.arange(len(x))
        edges=c.segments(x);start=np.repeat(edges[:-1],np.diff(edges)).astype('i')
        rng=np.random.default_rng(18471+j)
        ids=(np.arange(0,len(x),16)+rng.integers(0,16,len(x)//16)).astype('i')
        loc=ids[ids>start[ids]]
        glob=ids[::4];glob=glob[glob>start[glob]]
        layers=[];now=time.monotonic()
        with torch.inference_mode(): c.forward(model,x,[dict(m=0,n=0)])
        assert len(layers)==20
        d,a,g=map(np.stack,zip(*layers))
        dest=P/'attention'/f'row_{j:02d}.npz'
        tmp=dest.with_suffix('.part.npz')
        np.savez_compressed(tmp,dist=d,aux=a,content=g,source=src,row=row,loc=loc,glob=glob,sha=info['sha256'])
        tmp.replace(dest)
        print('row',j,src,row,round(time.monotonic()-now,2),flush=True)
if __name__=='__main__':main()
