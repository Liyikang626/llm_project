"""Single-head edits only to Layer 1. Replay all downstream layers for each edit."""
import sys,time,math,csv
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from intervene import inputs,p,EOD,PREFIX,finish,gated_heads,HERE

def run(net,tokens,shifts):
    ids=torch.tensor(tokens[:-1].astype('int64'));valid=(ids!=EOD);n=len(ids)
    targets=torch.tensor(tokens[1:].astype('int64')).masked_fill(~valid,-100)
    edges=p.segments(tokens[:-1])
    t=torch.arange(n);start=torch.from_numpy(np.repeat(edges[:-1],np.diff(edges)))
    ctx=(edges,*net.rotary_emb((t-start)[:,None]))
    d=t[:,None]-t;low=torch.maximum(start,t-512)
    allowed=(d>=0)&(t[None,:]>=low[:,None])
    same=allowed&(d>0)&(ids[:,None]==ids[None,:])
    u,b=same.nonzero(as_tuple=True)
    shifted=torch.zeros_like(same)
    shifted[u,torch.where(b>low[u],b-1,u-1)]=True
    assert not (shifted&~allowed).any() and not shifted.diag().any() and (shifted.sum(1)==same.sum(1)).all()
    h=net.embed(ids);block=net.layers[0];a=block.attn;z=block.attn_norm(h)
    gated=gated_heads(block,h,1,ctx)
    q=p.rotate(a.q_norm(a.q_proj(z).reshape(n,24,128)),*ctx[1:])[:,1]
    k=p.rotate(a.k_norm(a.k_proj(z).reshape(n,4,128)),*ctx[1:])[:,0]
    v=a.v_proj(z).reshape(n,4,128)[:,0]
    gate=a.g_proj(z).reshape(n,24,128)[:,1].sigmoid()
    def prob(q,allow=allowed):return ((q@k.T)/math.sqrt(128)).masked_fill(~allow,-torch.inf).softmax(-1)
    def value(w):return (w@v)*gate
    w=prob(q)
    rel=float((value(w)-gated[:,1]).norm()/gated[:,1].norm())
    folded=w.masked_fill(same,0)
    folded.diagonal().add_((w*same).sum(1))
    fold_err=float((value(folded)-value(w)).norm()/value(w).norm())
    assert max(rel,fold_err)<5.e-5,(rel,fold_err)
    result=[]
    for mode in ['original','zero_Q00','zero_Q01','align7','align6','align67','mask_same','mask_shift']:
        edit=gated.clone();new=w
        if mode.startswith('zero'):edit[:,int(mode[-1])]=0
        elif mode.startswith('align'):
            alt=q.clone()
            for i in map(int,mode[5:]):
                c,s=math.cos(shifts[i]),math.sin(shifts[i])
                alt[:,i]=q[:,i]*c-q[:,16+i]*s
                alt[:,16+i]=q[:,16+i]*c+q[:,i]*s
            new=prob(alt);edit[:,1]=value(new)
        elif mode.startswith('mask'):
            m=same if mode=='mask_same' else shifted
            new=prob(q,allowed&~m);idx=m.any(1);edit[idx,1]=value(new)[idx]
        x=finish(block,h,edit)
        for l,bl in enumerate(net.layers[1:],2):
            x=finish(bl,x,gated_heads(bl,x,l,ctx))
        nll=F.cross_entropy(net.lm_head(net.norm(x)),targets,reduction='none').double()
        assert torch.isfinite(nll).all()
        if mode=='original':base=nll
        rep=valid&same.any(1);hist=valid&(t-start>=512)
        result.append(dict(mode=mode,n=int(valid.sum()),n_rep=int(rep.sum()),n_hist=int(hist.sum()),
            nll=float(nll.sum()),diff=float((nll-base).sum()),diff_rep=float((nll-base)[rep].sum()),
            diff_hist=float((nll-base)[hist].sum()),rel=rel,fold_err=fold_err,
            distance_sum=float((new[hist]*d[hist]).sum()) if mode!='zero_Q01' else '',
            same_sum=float((new[hist]*same[hist]).sum()) if mode!='zero_Q01' else ''))
    return result
def main():
    torch.set_num_threads(12);torch.set_num_interop_threads(1)
    net,data,rows,meta=inputs()
    phases={(int(r['head']),int(r['i'])):float(r['a'])*float(r['theta']) for r in csv.DictReader(open(HERE/'data/rope.csv')) if r['layer']=='1'}
    shifts={i:phases[1,i]-phases[0,i] for i in (6,7)}
    print('Q rotation shifts in radians',shifts,flush=True)
    dest=HERE/'tests';dest.mkdir(exist_ok=True)
    from component import detail
    for j in range(int(sys.argv[1]),32,int(sys.argv[2])):
        s,r=p.schedule()[j];v=detail(net,data[s][r],shifts)
        np.savez_compressed(dest/f'component_{j:02d}.npz',source=s,row=r,**v)
    print('component check complete',flush=True)
    for j in range(int(sys.argv[1]),len(rows),int(sys.argv[2])):
        order,src,row=rows[j];now=time.monotonic()
        res=run(net,data[src][row,:PREFIX+1],shifts)
        with (dest/f'row_{j:03d}.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=['order','source','row',*res[0]])
            w.writeheader();w.writerows(dict(order=order,source=src,row=row,**r) for r in res)
        print(j,src,row,round(time.monotonic()-now,2),flush=True)
if __name__=='__main__':
    with torch.inference_mode():main()
