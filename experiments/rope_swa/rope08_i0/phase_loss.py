"""Second-layer routing: four-head phase and value-read counterfactuals."""
from intervene import *
import intervene as iv
import csv
def centroids():
    q=k=n=0
    for j,(s,r) in enumerate(p.schedule()[:32]):
        if r<4:continue
        with np.load(HERE/'moments'/f'{j:02d}.npz') as f:
            q=q+f['Q'][1,20:,:2,0];k=k+f['K'][1,3,:2,0];n+=int(f['tokens'])
    return torch.tensor(q/n,dtype=torch.float32),torch.tensor(k/n,dtype=torch.float32)
def run(net,tokens,fixed):
    x=tokens[:-1];edges=p.segments(x)
    ids=torch.tensor(x.astype('int64'));n=len(ids)
    valid=ids!=EOD
    y=torch.tensor(tokens[1:].astype('int64')).masked_fill(~valid,-100)
    idx=torch.arange(n)
    start=torch.from_numpy(np.repeat(edges[:-1],np.diff(edges)))
    pos=idx-start
    ctx=(edges,*net.rotary_emb(pos[:,None]))
    h=net.embed(ids)
    a,b=net.layers[:2]
    h=finish(a,h,gated_heads(a,h,1,ctx))
    ori=gated_heads(b,h,2,ctx)
    att=b.attn
    z=b.attn_norm(h)
    vs=att.v_proj(z).view(n,4,128)[:,3]
    gate=att.g_proj(z).sigmoid().view(n,24,128)[:,20:]
    q=att.q_norm(att.q_proj(z).view(n,24,128))[:,20:]
    k=att.k_norm(att.k_proj(z).view(n,4,128))[:,3:4]
    d=idx[:,None]-idx
    allow=(d>=0)&(d<=512)&(idx[None,:]>=start[:,None])
    def weights(u,w):
        S=p.rotate(u,*ctx[1:]).transpose(0,1)@p.rotate(w,*ctx[1:])[:,0].T/128**.5
        return S.masked_fill(~allow,-torch.inf).softmax(-1)
    def apply(P):return (P@vs).transpose(0,1)*gate
    P=weights(q,k)
    assert (apply(P)-ori[:,20:]).norm()/ori[:,20:].norm()<5.e-5
    def alternatives():
        yield 'baseline',ori[:,20:]
        # K rotation added before RoPE. Only Q20–23 scores are modified.
        for label,r in [('phase_minus1',-1.),('phase_plus1',1.)]:
            w=k.clone()
            w[:,:,0]=k[:,:,0]*np.cos(r)-k[:,:,16]*np.sin(r)
            w[:,:,16]=k[:,:,0]*np.sin(r)+k[:,:,16]*np.cos(r)
            yield label,apply(weights(q,w))
        u=q.clone();w=k.clone()
        u[:,:,[0,16]]=fixed[0];w[:,:,[0,16]]=fixed[1]
        yield 'centroid_i0',apply(weights(u,w))
        # Share the probability distribution but preserve the gates and output projections.
        yield 'average_probs',apply(P.mean(0,keepdim=True).expand(4,-1,-1))
        yield 'force_prev',vs[torch.maximum(idx-1,start),None,:]*gate
        yield 'force_self',vs[:,None,:]*gate
    saved=[]
    for mode,value in alternatives():
        gated=ori.clone();gated[:,20:]=value
        x2=finish(b,h,gated)
        for l,block in enumerate(net.layers[2:],3):
            x2=finish(block,x2,gated_heads(block,x2,l,ctx))
        nll=float(F.cross_entropy(net.lm_head(net.norm(x2)),y,reduction='none').sum(dtype=torch.float64))
        if mode=='baseline':base=nll
        assert np.isfinite(nll) and nll>0
        saved.append(dict(mode=mode,targets=int(valid.sum()),nll=nll,delta=nll-base))
    return saved
if __name__=='__main__':
    torch.set_num_threads(int(os.getenv('OMP_NUM_THREADS','12')));torch.set_num_interop_threads(1)
    with torch.inference_mode():
        net,data,rows,meta=inputs()
        fixed=centroids()
        out=HERE/'phase_loss';out.mkdir(exist_ok=True)
        for j in range(int(sys.argv[1]),12,int(sys.argv[2])):
            order,source,row=rows[j];st=time.time()
            values=run(net,data[source][row,:PREFIX+1],fixed)
            with (out/f'row_{j:03d}.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=['order','source','row',*values[0]])
                w.writeheader();w.writerows(dict(order=order,source=source,row=row,**v) for v in values)
            print(order,source,row,round(time.time()-st,1),flush=True)
