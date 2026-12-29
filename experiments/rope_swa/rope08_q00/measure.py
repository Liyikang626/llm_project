"""Direct unscaled 128-d dots for all Q00 and first-layer KV0 siblings."""
from pathlib import Path
import ctypes,sys,time,hashlib,os,json
import numpy as np
import collect as c
import torch
P=Path(__file__).resolve().parent
def run(ids,pos,x,q,k,qr,kr,wide,modes):
    fn=ctypes.CDLL(str(P/'distance.so')).evaluate
    fn.argtypes=[ctypes.c_int]*4+[ctypes.c_void_p]*9
    fn.restype=None
    n=len(ids);jobs=12
    assert n and pos[ids].min()>=512 and ids.max()<len(k)
    assert q.shape==qr.shape==k.shape==kr.shape==(len(x),128)
    args=[np.ascontiguousarray(z,dtype='i') for z in (ids,pos,x)]+[np.ascontiguousarray(z,dtype='f') for z in (q,k,qr,kr)]
    width=int(pos.max()+1) if wide else 513
    out=[np.zeros((jobs,*s),dtype='d') for s in ((width,26),(22,16))]
    fn(n,jobs,width,modes,*(a.ctypes.data for a in args+out))
    a,b=[v.sum(0) for v in out]
    expected=np.bincount(pos[ids])[::-1].cumsum()[::-1][:width]
    np.testing.assert_array_equal(a[:,0],expected)
    np.testing.assert_allclose(a[:,4:6].sum(0),n,atol=1.e-7,rtol=1e-10)
    np.testing.assert_allclose(a[:,10:].sum(1)+a[:,3],a[:,1],atol=1.e-7,rtol=1.e-10)
    assert np.isfinite(b).all()
    return a,b
def oracle():
    rng=np.random.default_rng(107)
    q,k,qr,kr=[rng.normal(size=(541,128)).astype('f') for _ in range(4)]
    qr[:,32:]=q[:,32:];kr[:,32:]=k[:,32:]
    x=rng.integers(0,13,541)
    ids=np.array([512,513,515,537,540])
    for wide in (False,True):
        a,b=run(ids,np.arange(541),x,q,k,qr,kr,wide,0 if wide else 22)
        z=np.zeros_like(a);y=np.zeros_like(b)
        for m in ids:
            d=np.arange(m+1 if wide else 513);K=m-d
            r=qr[m].astype(float)*kr[K];u=q[m].astype(float)*k[K]
            f=(r[:,:16]+r[:,16:32]).T;base=r.sum(1);nx=r[:,32:].sum(1)
            vals=np.vstack((base,base-nx,nx,u.sum(1),base-f[7],base-f[6],base-f))
            if wide:vals=vals[:1]
            w=np.exp((vals-vals.max(1,keepdims=True))/128**.5);w/=w.sum(1,keepdims=True)
            same=(x[K]==x[m])&(d>0);top=d==base.argmax()
            z[d]+=np.column_stack((d**0,base,u.sum(1),nx,w[0],top,same,same*base,w[0]*same,top&same,f.T))
            y[:len(vals),:6]+=np.column_stack((w[:,0],w[:,1],w[:,:17].sum(1),w[:,65:].sum(1),w@d,w[:,same].sum(1)))
        np.testing.assert_allclose(a,z,atol=1.e-10)
        np.testing.assert_allclose(b[:,:6],y[:,:6],atol=1.e-10)
    print('local/global dots, repeats, attention and edits vs numpy passed',flush=True)
def measure(net,x):
    edges=c.segments(x);t=np.arange(len(x));pos=t-np.repeat(edges[:-1],np.diff(edges))
    ids=t[pos>=512]
    co,si=net.rotary_emb(torch.from_numpy(pos[:,None]))
    h=net.embed(torch.tensor(x.astype(np.int64)))
    out=dict(queries=len(ids),edges=edges)
    stats=[]
    for l,block in enumerate(net.layers,1):
        wide=l%4==0
        z=block.attn_norm(h);a=block.attn
        q=a.q_norm(a.q_proj(z).reshape(-1,24,128)).contiguous()
        k=a.k_norm(a.k_proj(z).reshape(-1,4,128)).contiguous()
        qr=c.rotate(q,co,si);kr=c.rotate(k,co,si)
        for j in range(6 if l==1 else 1):
            label=f'L{l:02d}Q{j:02d}'
            out[label],stat=run(ids,pos,x,q[:,j],k[:,0],qr[:,j],kr[:,0],wide,(22 if j==1 else 6) if l==1 else 0)
            stats.append(stat)
        if l==20:break
        res=c.attention(qr,kr,a.v_proj(z).reshape(-1,4,128),edges,wide)
        h=h+a.o_proj(res*torch.sigmoid(a.g_proj(z)))
        h=h+block.mlp(block.mlp_norm(h))
    return dict(**out,stats=np.stack(stats))
def main():
    torch.set_num_threads(12);torch.set_num_interop_threads(1)
    oracle()
    data,meta=c.dataset(c.VAL)
    info=json.loads((P/'data/metadata.json').read_text())
    assert {k:meta[k]['sha256'] for k in data}==info['validation_sha256']
    with c.CHECKPOINT.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==info['sha256']
    net=c.load(c.CHECKPOINT)
    (P/'rows').mkdir(exist_ok=True)
    for j in range(int(sys.argv[1]),32,int(sys.argv[2])):
        s,r=c.schedule()[j]
        now=time.monotonic()
        v=measure(net,data[s][r])
        np.savez_compressed(P/'rows'/f'{j:02d}.npz',source=s,row=r,sha=info['sha256'],**v)
        print(j,s,r,v['queries'],round(time.monotonic()-now,2),flush=True)
if __name__=='__main__':
    with torch.inference_mode():main()
