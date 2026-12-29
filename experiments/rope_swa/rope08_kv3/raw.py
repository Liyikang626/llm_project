"""Direct unscaled QK, before and after applying RoPE."""
from pathlib import Path
import ctypes,sys,time,hashlib,os,json
import numpy as np
import collect as c
import torch
P=Path(__file__).resolve().parent
def run(ids,q,k,qr,kr):
    fn=ctypes.CDLL(str(P/'raw.so')).raw
    fn.argtypes=[ctypes.c_int]*2+[ctypes.c_void_p]*6
    fn.restype=None
    args=[np.ascontiguousarray(ids,dtype='i')]+[np.ascontiguousarray(x,dtype='f') for x in (q,k,qr,kr)]
    assert ids.min()>=512 and ids.max()<len(k)
    raw=np.zeros((6,2,6,513))
    fn(len(ids),2,*(a.ctypes.data for a in args+[raw]))
    val=raw.sum(1)
    np.testing.assert_allclose(val[:,4,1],val[:,1,1]-val[:,1,0],atol=1.e-7)
    return dict(values=val)
def oracle():
    a=np.random.default_rng(123)
    q,k,qr,kr=[a.normal(size=s).astype('f') for s in ((530,6,128),(530,128))*2]
    ids=np.array([512,513,517,518,519])
    v=run(ids,q,k,qr,kr)['values']
    for h in range(6):
        for i,(x,y) in enumerate(((q,k),(qr,kr))):
            r=np.stack([y[t-np.arange(513)]@x[t,h].astype(float) for t in ids])
            np.testing.assert_allclose(r.sum(0),v[h,i],atol=1.e-9)
            np.testing.assert_allclose((r*r).sum(0),v[h,i+2],atol=1.e-9)
    print('direct dot-products vs numpy passed',flush=True)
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
    (P/'raw_rows').mkdir(exist_ok=True)
    for j in range(int(sys.argv[1]),32,4):
        s,r=c.schedule()[j]
        now=time.monotonic()
        v=measure(net,data[s][r])
        np.savez_compressed(P/'raw_rows'/f'{j:02d}.npz',source=s,row=r,sha=info['sha256'],**v)
        print(j,s,r,v['queries'],round(time.monotonic()-now,2),flush=True)
if __name__=='__main__':
    with torch.inference_mode():main()
