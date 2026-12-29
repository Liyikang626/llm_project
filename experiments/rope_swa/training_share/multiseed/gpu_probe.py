"""Measure dense prefix samples on the training node. No early weights in the home filesystem.

Validation forward uses FP32 tensors. Each visibility tile contains the inner products
of the two blocks separately in FP64. Accumulate absolute values before summing over pairs.
"""
from pathlib import Path
import csv,os,sys,time,json,math
import numpy as np
import torch
from grid import HERE, SEEDS, EARLY, ANCHORS,original
sys.path.insert(0,str(HERE.parent))
import measure as m
p=m.p
p.torch=torch
D=128
def plan(seq,device):
    T=len(seq)
    B=256
    assert T%B==0
    edges=p.segments(seq)
    dist=np.arange(T,dtype=np.int64)-np.repeat(edges[:-1],np.diff(edges))
    angles=torch.as_tensor(dist[:,None]*p.THETA,device=device)
    pos=torch.arange(T,device=device)
    work=[]
    for wide in (False,True):
        low=np.arange(T)-(dist if wide else np.minimum(dist,512))
        low_gpu=torch.as_tensor(low,device=device)
        groups={}
        for a in range(0,T,B):
            count=int(a+B-low[a])
            cols=((count+255)//256)*256 if count<=1024 else 1<<(count-1).bit_length()
            groups.setdefault(cols,[]).append(a)
        chunks=[]
        for cols,starts in groups.items():
            stride=max(1,49152//cols)
            for ix in range(0,len(starts),stride):
                begin=torch.tensor(starts[ix:ix+stride],device=device)
                qr=begin[:,None]+pos[None,:B]
                key=low_gpu[begin][:,None]+pos[None,:cols]
                valid=(key[:,None,:]>=low_gpu[qr][:,:,None])&(key[:,None,:]<=qr[:,:,None])
                chunks.append((qr.flatten(),key.clamp_max(T-1).flatten(),valid[:,None,None],len(begin),cols))
        work.append(chunks)
    return (angles.cos()[:,None],angles.sin()[:,None]),work,p.counts(edges)
def rot(z,cos,sin):
    u=z[:,:,:16].double()
    v=z[:,:,16:32].double()
    return torch.cat((u*cos-v*sin,v*cos+u*sin),dim=-1)
def attend(q,k,v,cs,chunks,last):
    # X is the unscaled score R+N. Grouping 3 query heads per K/V head avoids broadcasting K/V.
    T=len(q);B=256
    qr=rot(q,*cs); kr=rot(k,*cs)
    qn=q[:,:,32:].double();kn=k[:,:,32:].double()
    out=None if last else torch.empty_like(q)
    acc=torch.zeros((12,6),device=q.device,dtype=torch.float64)
    for ix,jx,valid,G,C in chunks:
        def dot(a,b):
            x=a.index_select(0,ix).view(G,B,12,-1).transpose(1,2).reshape(G*4,3*B,-1)
            y=b.index_select(0,jx).view(G,C,4,-1).permute(0,2,3,1).reshape(G*4,-1,C)
            return torch.bmm(x,y).view(G,4,3,B,C)
        r,n=dot(qr,kr),dot(qn,kn)
        r.masked_fill_(~valid,0.)
        n.masked_fill_(~valid,0.)
        raw=r+n
        for j,part in enumerate((r,n,raw)):
            acc[:,j].add_(part.sum(dim=(0,3,4)).flatten())
            acc[:,j+3].add_(part.abs().sum(dim=(0,3,4)).flatten())
        del r,n,part
        if not last:
            scores=raw.float().mul_(128.**-.5)
            scores.masked_fill_(~valid,-torch.inf)
            prob=scores.view(G*4,3*B,C).softmax(-1)
            values=v.index_select(0,jx).view(G,C,4,-1).transpose(1,2).reshape(G*4,C,-1)
            y=torch.bmm(prob,values).view(G,12,B,D).transpose(1,2).reshape(G*B,12,D)
            out.index_copy_(0,ix,y)
            del scores,prob,values,y
        del raw
    return out,acc

def row_pass(net,tokens,layout,device):
    cs,work,cnt=layout
    h=net.embed(torch.as_tensor(tokens,dtype=torch.long,device=device))
    stats=[]
    for l,block in enumerate(net.layers):
        a=block.attn
        z=block.attn_norm(h)
        q=a.q_norm(a.q_proj(z).view(-1,12,D)).contiguous()
        k=a.k_norm(a.k_proj(z).view(-1,4,D)).contiguous()
        v=a.v_proj(z).view(-1,4,D) if l!=5 else None
        out,stat=attend(q,k,v,cs,work[int(l==3)],l==5)
        stats.append(stat)
        if l!=5:
            h=h+a.o_proj(out.reshape(-1,12*D)*torch.sigmoid(a.g_proj(z)))
            h=h+block.mlp(block.mlp_norm(h))
    count=np.broadcast_to(cnt[:,0,None,None],(6,12,1))
    return np.concatenate((count,torch.stack(stats).cpu().numpy()),-1)
def load_data(device):
    xs,data=p.dataset(Path('/cfs/datasets/course-llm-pretrain/val'))
    hashes={k:data[k]['sha256'] for k in xs}
    assert hashes==json.loads((m.ROOT/'metrics/baseline.json').read_text())['validation_sha256']
    manifest=list(csv.DictReader((m.ROOT/'data/baseline/validation_rows.csv').open()))
    batch=[]
    for j,(src,r) in enumerate(p.schedule()[:32]):
        row=manifest[j]
        assert (src,r)==(row['source'],int(row['row']))
        x=xs[src][r].astype(np.int64)
        layout=plan(x,device)
        sizes=layout[2][:,0]
        assert np.all(sizes[[0,1,2,4,5]]==int(row['local_pairs'])) and sizes[3]==int(row['global_pairs'])
        batch.append((x,layout))
    return batch,hashes
def measure(file,seed,step,batch,hashes,device):
    t0=time.monotonic()
    ck=torch.load(file,mmap=True,weights_only=True,map_location='cpu')
    recipe=ck['training']
    check=dict(seed=seed,steps=3815,rope_dim=32,rope_theta=100000,global_batch=32,data_seed=42,
               world_size=4,microbatch=2,grad_accum=4,seq_len=16384,warmup=382,peak_lr=.01,min_lr=3e-5)
    assert ck['step']==step and ck['rope_mode']=='partial'
    assert all(recipe[k]==v for k,v in check.items()),recipe
    weight_comparison={}
    if step in ANCHORS and original(seed,step).resolve()!=file.resolve():
        other=torch.load(original(seed,step),mmap=True,weights_only=True,map_location='cpu')
        assert recipe==other['training'] and other['model'].keys()==ck['model'].keys()
        match=all(torch.equal(t,other['model'][key]) for key,t in ck['model'].items())
        if step==0:assert match
        weight_comparison=dict(same_weights=match,original_sha256=p.digest(original(seed,step)))
        del other
    del ck
    net,info=p.load_checkpoint('partial',file)
    net=net.to(device)
    info.update(run='prefix',step=step,seed=seed,recipe=recipe,validation=hashes,probe='gpu_fp32_fp64',**weight_comparison)
    z=np.stack([row_pass(net,x,layout,device) for x,layout in batch])
    assert z.shape==(32,6,12,7) and np.isfinite(z).all()
    np.testing.assert_allclose(z[...,1]+z[...,2],z[...,3],atol=1.e-5,rtol=1.e-9)
    assert np.all(z[...,4:]+1.e-5>=np.abs(z[...,1:4])) and np.all(z[...,6]<=z[...,4]+z[...,5]+1.e-5)
    sw=z[:,[0,1,2,4,5]].sum((0,1,2))
    print('measured',seed,step,sw[5]/(sw[4]+sw[5]),'seconds',round(time.monotonic()-t0,2),'GB',round(torch.cuda.max_memory_allocated()/1e9,2),flush=True)
    return z,info
def self_test(device):
    # Include document resets both inside and at the edge of a tile; check actual output vectors too.
    rng=np.random.default_rng(93)
    x=np.ones(2048,dtype=np.int64)
    x[[21,255,311,1801,2047]]=32770
    (c,s),work,counts=plan(x,device)
    q,k,v=[torch.tensor(rng.standard_normal((len(x),h,128),dtype='f'),device=device) for h in (12,4,4)]
    cos,sin=c.cpu().numpy(),s.cpu().numpy()
    edges=p.segments(x)
    t=np.arange(len(x))
    low=np.repeat(edges[:-1],np.diff(edges))
    y=rot(q,c,s);z=rot(k,c,s)
    for wide in [False,True]:
        out,raw=attend(q,k,v,(c,s),work[int(wide)],False)
        vis=(t[None,:]>=((low if wide else np.maximum(low,t-512))[:,None])) & (t[None,:]<=t[:,None])
        assert vis.sum()==counts[3 if wide else 0,0]
        mask=torch.as_tensor(vis,device=device)
        for h in (0,3,8,11):
            R=y[:,h]@z[:,h//3].T
            N=q[:,h,32:].double()@k[:,h//3,32:].double().T
            P=(R+N).masked_fill(~mask,-torch.inf).div(math.sqrt(128)).softmax(-1)
            ref=P@v[:,h//3].double()
            torch.testing.assert_close(ref,out[:,h].double(),atol=3e-6,rtol=3e-5)
            a=[u[mask] for u in (R,N,R+N)]
            check=torch.stack([u.sum() for u in a]+[u.abs().sum() for u in a])
            torch.testing.assert_close(raw[h],check,rtol=1e-10,atol=1.e-6)
    print('Dense check passed',flush=True)
def main():
    rank=int(os.environ.get('LOCAL_RANK',0))
    world=int(os.environ.get('WORLD_SIZE',1))
    device=torch.device('cuda',rank)
    torch.cuda.set_device(device)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_float32_matmul_precision('highest')
    if rank==0:self_test(device)
    batch,hashes=load_data(device)
    if sys.argv[1]=='test':
        with np.load(HERE.parent/'aggregates.npz',allow_pickle=False) as old:
            saved=old['sums'][:3]
        for step in [0,200,400]:
            z,info=measure(original(42,step),42,step,batch,hashes,device)
            def shares(data):
                t=data.sum(0)
                return t[...,5]/(t[...,4]+t[...,5])
            old=saved[step//200]
            delta=abs(shares(z)-shares(old)).max()
            diff=np.max(abs(z-old[...,:7])/z[...,0:1])
            print('CPU check',step,'largest per-head gap in pp',delta*100,'max per-row mean gap',diff,flush=True)
            assert delta<3e-5 and diff<.003
        return
    seed=int(sys.argv[1])
    folder=HERE/'stats'/'prefix'/str(seed)
    folder.mkdir(parents=True,exist_ok=True)
    for step in EARLY[rank::world]:
        file,=Path(sys.argv[2]).glob(f'rope_0.1b_partial_seed{seed}_3815steps_*_step{step:06d}.pt')
        z,info=measure(file,seed,step,batch,hashes,device)
        dest=folder/f'{step:04}.npz'
        tmp=dest.with_suffix('.tmp.npz')
        np.savez_compressed(tmp,sums=z,metadata=json.dumps(info))
        tmp.replace(dest)
if __name__=='__main__':
    with torch.inference_mode():main()
