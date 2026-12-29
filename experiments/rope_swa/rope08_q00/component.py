"""L01Q01. 2x2 removal and phase alignment. Causal band, all 32 rows."""
import numpy as np
import torch
from intervene import p,HERE
def detail(net,x,shifts):
    edge=p.segments(x);t=np.arange(len(x));pos=t-np.repeat(edge[:-1],np.diff(edge))
    ids=torch.from_numpy(t[pos>=512]);tokens=torch.tensor(x.astype(np.int64))
    co,si=net.rotary_emb(torch.from_numpy(pos[:,None]))
    block=net.layers[0];a=block.attn;z=block.attn_norm(net.embed(tokens))
    q=p.rotate(a.q_norm(a.q_proj(z).reshape(-1,24,128)),co,si)[:,1].contiguous()
    k=p.rotate(a.k_norm(a.k_proj(z).reshape(-1,4,128)),co,si)[:,0].contiguous()
    modes=['original','drop6','drop7','drop67','align6','align7','align67','drop_nope']
    out=torch.zeros(len(modes),6,513,dtype=torch.float64)
    for j in range(0,len(tokens),512):
        m=ids[(ids>=j)&(ids<j+512)]
        if len(m)==0:continue
        lo=max(j-512,0);hi=j+512
        d=torch.arange(513);idx=m[:,None]-lo-d
        def dot(q,k):return (q@k.T).gather(1,idx).double()
        Q=q[m];K=k[lo:hi]
        same=(tokens[m,None]==tokens[lo+idx])&(d>0)
        full=dot(Q,K);no=dot(Q[:,32:],K[:,32:])
        shifted=[];pair=[]
        for i in (6,7):
            u=Q[:,[i,16+i]];v=K[:,[i,16+i]]
            c,s=np.cos(shifts[i]),np.sin(shifts[i])
            w=torch.stack([c*u[:,0]-s*u[:,1],s*u[:,0]+c*u[:,1]],1)
            pair.append(dot(u,v));shifted.append(dot(w,v)-pair[-1])
        scores=torch.stack([full,full-pair[0],full-pair[1],full-pair[0]-pair[1],
                            full+shifted[0],full+shifted[1],full+shifted[0]+shifted[1],full-no])
        w=(scores/128**.5).softmax(-1)
        out[:,0]+=scores.sum(1);out[:,1]+=w.sum(1)
        out[:,2].scatter_add_(1,w.argmax(2),torch.ones_like(w[:,:,0]))
        out[:,3]+=(w*same).sum(1)
        out[:,4]+=(w-w[:1]).abs().sum(1)*0.5
        out[:,5]+=((w.argmax(2)!=w[0].argmax(1)).double().sum(1)[:,None])/513
    np.testing.assert_allclose(out[:,1:3].sum(2).numpy(),len(ids),atol=1.e-7)
    return dict(modes=modes,n=len(ids),sums=out.numpy())
