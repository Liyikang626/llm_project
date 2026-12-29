"""Compare scaled dot products and ALiBi on all causal keys, using the original probe."""
import os,sys,ctypes,time,json,csv
from pathlib import Path
import numpy as np
BASE=Path(__file__).resolve().parent
ROOT=BASE.parent
MODE='swa16_alibi'
DATA=ROOT/'data'/MODE
sys.path.insert(0,str(ROOT))
import probe as p

def engine(path):
    fn=ctypes.CDLL(str(path)).compare_scores
    fn.argtypes=[ctypes.c_int]+[ctypes.c_void_p]*7
    fn.restype=None
    def measure(q,k,lo,nf,sl):
        t=len(q)
        assert q.shape==(t,12,128) and k.shape==(t,4,128) and lo.shape==(t,) and sl.shape==(12,)
        assert q.dtype==k.dtype==np.float32 and lo.dtype==np.int64 and sl.dtype==np.float64
        assert all(u.flags.c_contiguous for u in (q,k,lo,sl))
        assert (lo>=0).all() and (lo<=np.arange(t)).all()
        assert nf in (8,16) and (nf==16 or (np.arange(t)-lo<=512).all())
        a=np.arange(t)[:,None]*p.THETA[None,:]
        a[:,nf:]=0
        trig=np.concatenate([np.cos(a),np.sin(a)],axis=1)
        dist=np.zeros((12,514,12)); rows=np.zeros((12,7))
        fn(t,*(x.ctypes.data for x in (q,k,lo,trig,sl,dist,rows)))
        assert np.isfinite(dist).all() and np.isfinite(rows).all()
        np.testing.assert_allclose(dist[:,:,8].sum(1),t,rtol=2e-10)
        assert (dist[:,:,0].sum(1)==(np.arange(t)+1-lo).sum()).all()
        return dist,rows
    return measure

def test(run):
    rng=np.random.default_rng(511)
    T=537
    q,k=(rng.normal(size=(T,h,128)).astype('f') for h in (12,4))
    slopes=np.array([2.**(-j) for j in range(1,9)]+[2.**(-j-.5) for j in range(4)])
    for nf,sl in [(8,slopes),(16,np.zeros(12))]:
        lo=np.where(np.arange(T)<11,0,11).astype('int64')
        if nf==8: lo=np.maximum(lo,np.arange(T)-512)
        out,rows=run(q,k,lo,nf,sl)
        delta=np.arange(T)[:,None]-np.arange(T)[None,:]
        mask=(delta>=0)&(np.arange(T)[None,:]>=lo[:,None])
        for h in (0,7,11):
            def rotate(x):
                x=x.astype(float)
                z=x[:,:nf]+1j*x[:,16:16+nf]
                z*=np.exp(1j*np.arange(T)[:,None]*p.THETA[None,:nf])
                x[:,:nf],x[:,16:16+nf]=z.real,z.imag
                return x
            dots=np.einsum('ij,kj->ik',rotate(q[:,h]),rotate(k[:,h//3]))*p.SCALE
            bias=sl[h]*delta
            content=np.where(mask,dots,-np.inf)
            logit=content-bias
            probs=np.exp(logit-logit.max(1,keepdims=True))
            probs/=probs.sum(1,keepdims=True)
            x,b,d,w=[obj[mask] for obj in (dots,bias,delta,probs)]
            vals=[x*0+1,x,abs(x),b,b>abs(x),x*x,b*b,d,w,w*abs(x),w*b,w*(b>abs(x))]
            ref=np.stack([np.bincount(np.minimum(d,513),weights=a,minlength=514) for a in vals],axis=1)
            np.testing.assert_allclose(out[h],ref,rtol=1e-9,atol=2e-7)
            m=np.arange(T);u=content.argmax(1);v=logit.argmax(1)
            row=[(m>lo).sum(),(u!=v).sum(),(m-u).sum(),(m-v).sum(),
                 *[((z*mask).sum(1)**2/mask.sum(1)).sum() for z in (dots,bias)],T]
            np.testing.assert_allclose(rows[h],row,rtol=1e-9,atol=1e-7)
    print('Dense score, mask, top-1 and softmax checks passed.',flush=True)

def main(shard,parts):
    import torch
    p.torch=torch
    torch.set_num_threads(int(os.environ['OMP_NUM_THREADS']))
    torch.set_num_interop_threads(1)
    run=engine(BASE/'scores.so')
    if shard==0:test(run)
    net,info=p.load_checkpoint(MODE,ROOT/'runs'/MODE/'184899'/'final.pt')
    old=json.loads((DATA/'metadata.json').read_text())
    for key in ('sha256','nfreq','slopes','model','frequencies'):
        assert info[key]==old[key]
    xs,meta=p.dataset(Path('/cfs/datasets/course-llm-pretrain/val'))
    metrics=json.loads((ROOT/'metrics'/f'{MODE}.json').read_text())
    assert {key:meta[key]['sha256'] for key in xs}==metrics['validation_sha256']
    nf=np.asarray(info['nfreq']); slopes=np.asarray(info['slopes'])
    pairs=list(csv.DictReader((DATA/'pairs.csv').open()))
    with np.load(DATA/'fixed.npz',allow_pickle=False) as z:
        previous=z['logit']
        assert np.array_equal(z['pair_id'],[r['pair_id'] for r in pairs])
    def hook(q,k,lo,num):
        i=len(stats)
        assert num==nf[i]
        d,r=run(q,k,lo,num,slopes[i])
        stats.append(d);qr.append(r)
        return np.zeros((12,1))
    p.rolling=hook
    for j in range(shard,32,parts):
        src,index=p.schedule()[j]
        start=time.monotonic()
        stats=[];qr=[]
        ids=[n for n,r in enumerate(pairs) if r['source']==src and int(r['row'])==index]
        chosen=[dict(m=int(pairs[n]['m']),n=int(pairs[n]['n'])) for n in ids]
        res=p.row_pass(net,xs[src][index],chosen,nf,slopes)
        assert len(stats)==6
        err=0.
        for i in range(6):
            assert (stats[i][:,:,0].sum(1)==res['count'][i,0]).all()
            assert (stats[i][:,:,7].sum(1)==res['count'][i,1]).all()
            if not ids:continue
            q=res['q'][:,i].astype(float); k=res['k'][:,i,np.arange(12)//3,:].astype(float)
            d=np.array([a['m']-a['n'] for a in chosen])[:,None]
            a=d[:,:,None]*p.THETA[None,None,:];a[:,:,nf[i]:]=0
            z=(q[:,:,:16]-1j*q[:,:,16:32])*(k[:,:,:16]+1j*k[:,:,16:32])
            dot=(z*np.exp(-1j*a)).real.sum(-1)+(q[:,:,32:]*k[:,:,32:]).sum(-1)
            err=max(err,abs(dot*p.SCALE-d*slopes[i]-previous[ids,i]).max())
        assert err<0.002,err
        np.savez(BASE/'rows'/f'{j:02}.npz',dist=stats,query=qr,source=src,row=index,
                 err=err,count=len(ids),sha=info['sha256'])
        print('row',j,src,index,'sec',round(time.monotonic()-start,2),'check',err,flush=True)

if __name__=='__main__':
    import torch
    with torch.inference_mode():main(int(sys.argv[1]),int(sys.argv[2]))
