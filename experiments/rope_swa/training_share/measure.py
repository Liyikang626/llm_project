"""Run inside a child directory of the previous Task 3 measurement project."""
from pathlib import Path
import os,sys,csv,ctypes,json,time
import numpy as np
BASE=Path(__file__).resolve().parent
ROOT=BASE.parent
if not (ROOT/'probe.py').exists():ROOT=ROOT/'swa16'
sys.path.insert(0,str(ROOT))
import probe as p
CHECKPOINT=Path.home()/'checkpoints'/'assignment-3'
STEPS=list(range(0,3801,200))+[3815]
JOBS=[('trajectory',step) for step in STEPS]+[('baseline_final',3815)]
def checkpoint(tag,step):
    if tag=='baseline_final':return CHECKPOINT/'baseline_0.1b_final.pt'
    extra=f'_step{step:06d}' if step!=3815 else ''
    return CHECKPOINT/'rope_01b'/'trajectory-47172'/f'rope_0.1b_partial_seed42_3815steps_47172{extra}.pt'

def kernel(path):
    fun=ctypes.CDLL(str(path)).partition
    fun.argtypes=[ctypes.c_int]+[ctypes.c_void_p]*5
    fun.restype=None
    trig={}
    def calc(q,k,lo,nf):
        T=len(q)
        assert nf==16 and q.shape==(T,12,128) and k.shape==(T,4,128)
        assert q.dtype==k.dtype==np.float32 and lo.dtype==np.int64 and lo.shape==(T,)
        assert all(x.flags.c_contiguous for x in [q,k,lo])
        assert ((lo>=0)&(lo<=np.arange(T))).all()
        if T not in trig:
            z=np.arange(T)[:,None]*p.THETA[None,:]
            trig[T]=np.concatenate([np.cos(z),np.sin(z)],axis=1)
        out=np.zeros((12,18))
        fun(T,*(arr.ctypes.data for arr in (q,k,lo,trig[T],out)))
        return out
    return calc

def test(calc):
    rng=np.random.default_rng(33)
    t=543
    q,k=[rng.normal(size=(t,h,128)).astype('f') for h in (12,4)]
    for local in (False,True):
        lo=np.where(np.arange(t)<15,0,15).astype('int64')
        if local:lo=np.maximum(lo,np.arange(t)-512)
        M=(np.arange(t)[:,None]>=np.arange(t))&(lo[:,None]<=np.arange(t))
        out=calc(q,k,lo,16)
        i,j=np.where(M)
        for h in (0,5,11):
            x,y=q[:,h].astype(float),k[:,h//3].astype(float)
            z=(x[i,:16]-1j*x[i,16:32])*(y[j,:16]+1j*y[j,16:32])
            rotated=(z*np.exp(-1j*(i-j)[:,None]*p.THETA)).real
            R=rotated.sum(1)
            N=np.einsum('ij,kj->ik',x[:,32:],y[:,32:])[M]
            P=np.einsum('ij,kj->ik',x,y)[M]
            ref=[R,N,R+N]
            truth=[len(i),*(u.sum() for u in ref),*(abs(u).sum() for u in ref),
                   *((u*u).sum() for u in ref),*((np.bincount(i,weights=u)**2/np.bincount(i)).sum() for u in ref),
                   P.sum(),abs(P).sum(),(P*P).sum(),abs(rotated[:,7]).sum(),(i-j).sum()]
            np.testing.assert_allclose(out[h],truth,atol=1e-7,rtol=1e-10)
    print('Dense verification passed',flush=True)

def run(task):
    import torch
    p.torch=torch
    torch.set_num_threads(int(os.environ['OMP_NUM_THREADS']))
    torch.set_num_interop_threads(1)
    tag,step=JOBS[task]; path=checkpoint(tag,step)
    calc=kernel(BASE/'partition.so')
    if not task:test(calc)
    p.rolling=calc
    if tag=='trajectory':
        ck=torch.load(path,weights_only=True,map_location='cpu',mmap=True)
        assert ck['step']==step and ck['rope_mode']=='partial'
        recipe=ck['training']
        assert (recipe['seed'],recipe['steps'],recipe['rope_dim'],recipe['rope_theta'])==(42,3815,32,100000)
        del ck
    else:recipe={}
    net,info=p.load_checkpoint('baseline' if tag=='baseline_final' else 'partial',path)
    old=json.loads((ROOT/'data/baseline/metadata.json').read_text())
    metrics=json.loads((ROOT/'metrics/baseline.json').read_text())
    xs,meta=p.dataset(Path('/cfs/datasets/course-llm-pretrain/val'))
    assert {k:meta[k]['sha256'] for k in xs}==metrics['validation_sha256']
    if tag=='baseline_final':assert info['sha256']==old['sha256']
    nf=np.asarray(info['nfreq']); slopes=np.asarray(info['slopes'])
    assert (nf==16).all() and not slopes.any()
    manifest=list(csv.DictReader((ROOT/'data/baseline/validation_rows.csv').open()))
    outdir=BASE/'rows'/f'{tag}_{step:04d}'
    outdir.mkdir(exist_ok=True)
    info.update(run=tag,step=step,recipe=recipe,validation=metrics['validation_sha256'])
    (outdir/'info.json').write_text(json.dumps(info,indent=2))
    print(tag,step,info['sha256'],recipe,flush=True)
    for j,(src,row) in enumerate(p.schedule()[:32]):
        r=manifest[j];assert r['source']==src and int(r['row'])==row
        out=outdir/f'{j:02d}.npy'
        if out.exists():continue
        t0=time.monotonic()
        z=p.row_pass(net,xs[src][row],[dict(m=0,n=0)],nf,slopes)
        stats=z['sums']
        assert stats.shape==(6,12,18) and np.isfinite(stats).all()
        assert np.all(stats[:,:,0]==z['count'][:,0:1]) and np.all(stats[:,:,17]==z['count'][:,1:])
        assert np.all(stats[[0,1,2,4,5],:,0]==int(r['local_pairs']))
        assert np.all(stats[3,:,0]==int(r['global_pairs']))
        tmp=outdir/f'temp{j:02d}.npy'
        np.save(tmp,stats);tmp.replace(out)
        print('row',j,src,row,round(time.monotonic()-t0,2),'seconds',flush=True)

if __name__=='__main__':
    import torch
    with torch.inference_mode():run(int(sys.argv[1]))
