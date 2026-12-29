"""FP32 baseline forward, FP64 decomposition and softmax after each score edit."""
from pathlib import Path
import ctypes,sys,time,hashlib,os,json
import numpy as np
import collect as c
import torch
P=Path(__file__).resolve().parent
def run(ids,q,k,qr,kr):
    fn=ctypes.CDLL(str(P/'distance.so')).evaluate
    fn.argtypes=[ctypes.c_int,ctypes.c_int]+[ctypes.c_void_p]*9
    fn.restype=None
    n=len(ids);jobs=2
    assert n and ids.min()>=512 and ids.max()<len(k)
    assert q.shape==qr.shape==(len(k),6,128) and k.shape==kr.shape==(len(k),128)
    args=[np.ascontiguousarray(ids,dtype='i')]+[np.ascontiguousarray(x,dtype='f') for x in (q,k,qr,kr)]
    out=[np.zeros((6,jobs,*s),dtype='d') for s in ((18,513),(40,513),(40,513),(40,4))]
    fn(n,jobs,*(a.ctypes.data for a in args+out))
    sums,probs,rank,stats=[a.sum(1) for a in out]
    for a in (probs,rank):
        np.testing.assert_allclose(a.sum(-1),n,atol=1.e-7,rtol=1e-10)
    np.testing.assert_allclose(sums[:,:17].sum(1),sums[:,17],atol=1.e-7,rtol=1.e-10)
    assert np.isfinite(stats).all()
    return dict(sums=sums,probs=probs,rank=rank,stats=stats)
def oracle():
    rng=np.random.default_rng(107)
    q,k,qr,kr=[rng.normal(size=s).astype('f') for s in ((541,6,128),(541,128))*2]
    ids=np.array([512,513,515,537,540])
    got=run(ids,q,k,qr,kr)
    for h in (0,4,5):
        a=np.zeros((40,513));p=np.zeros_like(a);t=np.zeros_like(a);tv=np.zeros(40)
        for j in ids:
            K=j-np.arange(513)
            r=qr[j,h].astype(float)*kr[K];w=q[j,h].astype(float)*k[K]
            f=(r[:,:16]+r[:,16:32]).T;u=(w[:,:16]+w[:,16:32]).T
            base=r.sum(1);nx=r[:,32:].sum(1)
            a=np.vstack((base,base-f,f.sum(0),nx+f[0]+f[7],nx+f[:8].sum(0),nx+f[0],nx+f[7],nx,base-f[0]-f[7],base-f+u))/128**.5
            z=np.exp(a-a.max(1,keepdims=True));z/=z.sum(1,keepdims=True)
            tv+=np.abs(z-z[0]).sum(1)/2
            p+=z;t[np.arange(40),a.argmax(1)]+=1
        np.testing.assert_allclose(got['probs'][h],p,atol=1.e-11)
        np.testing.assert_allclose(got['rank'][h],t)
        np.testing.assert_allclose(got['stats'][h,:,0],tv,atol=1.e-11)
    print('independent numpy check for all 40 modes passed',flush=True)
def measure(net,x):
    edges=c.segments(x);t=np.arange(len(x));pos=t-np.repeat(edges[:-1],np.diff(edges))
    ids=t[pos>=512]
    co,si=net.rotary_emb(torch.from_numpy(pos[:,None]))
    h=net.embed(torch.tensor(x.astype(np.int64)))
    for l,block in enumerate(net.layers,1):
        z=block.attn_norm(h);a=block.attn
        q=a.q_norm(a.q_proj(z).reshape(-1,24,128)).contiguous()
        k=a.k_norm(a.k_proj(z).reshape(-1,4,128)).contiguous()
        qr=c.rotate(q,co,si);kr=c.rotate(k,co,si)
        if l==2:
            return dict(**run(ids,q[:,18:],k[:,3],qr[:,18:],kr[:,3]),queries=len(ids))
        res=c.attention(qr,kr,a.v_proj(z).reshape(-1,4,128),edges,False)
        h=h+a.o_proj(res*torch.sigmoid(a.g_proj(z)))
        h=h+block.mlp(block.mlp_norm(h))
def main():
    torch.set_num_threads(12);torch.set_num_interop_threads(1)
    oracle()
    data,meta=c.dataset(c.VAL)
    info=json.loads((P/'data/metadata.json').read_text())
    assert {k:meta[k]['sha256'] for k in data}==info['validation_sha256']
    with c.CHECKPOINT.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==info['sha256']
    net=c.load(c.CHECKPOINT)
    (P/'rows').mkdir(exist_ok=True)
    for j in range(int(sys.argv[1]),32,4):
        s,r=c.schedule()[j]
        now=time.monotonic()
        v=measure(net,data[s][r])
        np.savez_compressed(P/'rows'/f'{j:02d}.npz',source=s,row=r,sha=info['sha256'],**v)
        print(j,s,r,v['queries'],round(time.monotonic()-now,2),flush=True)
if __name__=='__main__':
    with torch.inference_mode():main()
