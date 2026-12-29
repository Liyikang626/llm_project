"""Causal masked-key interventions; recompute later layers and NLL on the same prefixes."""
from intervene import *
import intervene as iv
GROUPS=[(2,(20,21,22,23),('d1','d2')),
        (5,(18,),('band8','band17','same','shift_same','same8','shift_same8')),
        (5,(12,),('same','shift_same')),
        (6,(0,),('after','shift_after','zero'))]
def maskset(ids,edges):
    n=len(ids)
    start=torch.tensor(np.repeat(edges[:-1],np.diff(edges)))
    t=torch.arange(n);d=t[:,None]-t
    low=torch.maximum(start,t-512)
    allowed=(d>=0)&(t[None,:]>=low[:,None])
    before=allowed&(d>0)
    match=(ids[:,None]==ids[None,:])&before
    after=(ids[:,None]==ids.roll(1)[None,:])&(t[None,:]>start[:,None])&before
    bands=(d>=8)&(d<=16)
    masks=dict(d1=before&(d==1),d2=before&(d==2),band8=before&bands,band17=before&(d>=17)&(d<=25),
               same=match,same8=match&bands,after=after)
    for role in ('same','same8','after'):
        # Each removed key moves one position toward the past. At the oldest
        # eligible key wrap inside the current candidate set (never to self).
        lo,hi=(torch.maximum(low,t-16),t-8) if role=='same8' else (low,t-1)
        a,b=masks[role].nonzero(as_tuple=True)
        z=torch.where(b>lo[a],b-1,hi[a])
        control=torch.zeros_like(before)
        control[a,z]=True
        assert not (control&~before).any() and (control.sum(1)==masks[role].sum(1)).all()
        masks['shift_'+role]=control
    return allowed,masks

def run(net,tokens):
    x=tokens[:-1];edges=p.segments(x)
    ids=torch.tensor(x.astype('int64'));n=len(ids)
    valid=ids!=EOD
    y=torch.tensor(tokens[1:].astype('int64')).masked_fill(~valid,-100)
    pos=np.arange(n)-np.repeat(edges[:-1],np.diff(edges))
    ctx=(edges,*net.rotary_emb(torch.from_numpy(pos[:,None])))
    allowed,masks=maskset(ids,edges)
    cache={}
    def finish_model(h,layer):
        for l in range(layer+1,21):
            block=net.layers[l-1]
            gated=gated_heads(block,h,l,ctx)
            if layer==0 and l in [2,5,6]:cache[l]=(h,gated)
            h=finish(block,h,gated)
        return F.cross_entropy(net.lm_head(net.norm(h)),y,reduction='none').double()
    base=finish_model(net.embed(ids),0)
    result=[]
    for l,heads,cases in GROUPS:
        h,gated=cache[l]
        block=net.layers[l-1];att=block.attn
        z=block.attn_norm(h)
        q=p.rotate(att.q_norm(att.q_proj(z).reshape(n,24,128)),*ctx[1:])[:,heads].transpose(0,1)
        k=p.rotate(att.k_norm(att.k_proj(z).reshape(n,4,128)),*ctx[1:])[:,heads[0]//6]
        v=att.v_proj(z).reshape(n,4,128)[:,heads[0]//6]
        gate=torch.sigmoid(att.g_proj(z)).reshape(n,24,128)[:,heads]
        logits=(q@k.T)/128**.5
        prob=logits.masked_fill(~allowed,-torch.inf).softmax(-1)
        value=(prob@v).transpose(0,1)*gate
        rel=float((value-gated[:,heads]).norm()/gated[:,heads].norm())
        assert rel<5.e-5,rel
        for mode in cases:
            edit=gated.clone()
            if mode=='zero':
                edit[:,heads]=0
                affected=valid
                mass=float('nan')
            else:
                mask=masks[mode]
                assert not mask.diag().any()
                update=(logits.masked_fill(~(allowed&~mask),-torch.inf).softmax(-1)@v).transpose(0,1)*gate
                # Leave all untouched queries bitwise identical at this layer.
                edit[:,heads]=torch.where(mask.any(1)[:,None,None],update,gated[:,heads])
                affected=valid&mask.any(1)
                mass=float((prob*mask)[:,valid].sum()/len(heads))
            nll=finish_model(finish(block,h,edit),l)
            delta=nll-base
            assert torch.isfinite(delta).all()
            result.append(dict(label=f'L{l:02d}Q{heads[0]:02d}'+('-23' if len(heads)>1 else ''),
                 mode=mode,valid=int(valid.sum()),affected=int(affected.sum()),mass=mass,
                 baseline=float(base.sum()),nll=float(nll.sum()),delta=float(delta.sum()),
                 delta_affected=float(delta[affected].sum()),rel=rel))
    return result
def main():
    torch.set_num_threads(int(os.getenv('OMP_NUM_THREADS','12')));torch.set_num_interop_threads(1)
    net,data,rows,meta=iv.inputs()
    dest=HERE/'masks';dest.mkdir(exist_ok=True)
    for j in range(int(sys.argv[1]),len(rows),int(sys.argv[2])):
        order,src,row=rows[j];start=time.monotonic()
        res=run(net,data[src][row,:PREFIX+1])
        with (dest/f'row_{j:03d}.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=['order','source','row',*res[0]])
            w.writeheader();w.writerows(dict(order=order,source=src,row=row,**r) for r in res)
        print('done',j,round(time.monotonic()-start,2),flush=True)
if __name__=='__main__':
    with torch.inference_mode():main()
