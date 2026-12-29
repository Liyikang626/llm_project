"""Evaluate the Task 4 0.8B Partial checkpoint. CPU FP32 forward and FP64 accumulators."""
import argparse,ctypes,hashlib,json,os,sys,time
from pathlib import Path
from dataclasses import asdict
import numpy as np
import torch
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'src'))
import reference_model as ref
from samples import L,schedule,segments,samples,dataset
CHECKPOINT=Path.home()/'checkpoints'/'assignment-3'/'task4_0.8b_packed_proj_tile_deepgemm_batched_muon_bf16_master_fused_qk_rope_gate_epilogue_grouped_optim_aligned_buffers_direct_wgrad_sharded_optim_pad_lm_head_bf16_pe8_gate_fwd_fused_ce_final.pt'
VAL=Path('/cfs/datasets/course-llm-pretrain/val')
TOKENIZER=Path('/cfs/tokenizers/course-qwen-tokenizer/tokenizer.json')
ARGS=ref.ModelArgs(32801,1536,4096,24,4,128,32,20,100000)
W,D,WIDTH=512,128,304
REDUCER=None
THETA=np.array([100000.**(-i/16) for i in range(16)])
def rolling(q, k, low, nf):
    """q, k are contiguous CPU FP32 arrays. Accumulate with doubles."""
    global REDUCER
    if REDUCER is None:
        REDUCER = ctypes.CDLL(str(ROOT / 'reduce.so')).reduce08
        REDUCER.argtypes = [ctypes.c_int] * 2 + [ctypes.c_void_p] * 4
        REDUCER.restype = None
    assert nf == 16
    assert q.shape == (len(low), 24, D) and k.shape == (len(low), 4, D)
    assert q.dtype == k.dtype == np.float32 and low.dtype == np.int64
    assert all(x.flags.c_contiguous for x in (q, k, low))
    result = np.empty((24, WIDTH), dtype=np.float64)
    REDUCER(len(q), int(nf), q.ctypes.data, k.ctypes.data, low.ctypes.data, result.ctypes.data)
    return result


def dense_test():
    """Check the rolling window independently, including d=512 and a reset."""
    rng = np.random.default_rng(42)
    T = 553
    q = rng.standard_normal((T, 24, D), dtype=np.float32)
    k = rng.standard_normal((T, 4, D), dtype=np.float32)
    t = np.arange(T)
    start = np.where(t < 15, 0, 15)
    errs = []
    for wide, nf in [(False, 16), (True, 16)]:
        low = start if wide else np.maximum(start, t - W)
        vis = ((t[:, None] >= t) & (low[:, None] <= t)).astype(float)
        res = rolling(q, k, low, nf)
        for h in (0, 5, 6, 11, 17, 18, 23):
            u = q[:, h].astype(float)
            w = k[:, h // 6].astype(float)
            sk = vis @ w
            ref = np.zeros(WIDTH)
            x, y = u[:, :nf], u[:, 16:16+nf]
            a, b = sk[:, :nf], sk[:, 16:16+nf]
            ref[:nf] = (x*a + y*b).sum(0)
            ref[16:16+nf] = (x*b - y*a).sum(0)
            ref[32:32+nf] = (np.hypot(x, y) * (vis @ np.hypot(w[:, :nf], w[:, 16:16+nf]))).sum(0)
            ref[48:176] = (u * sk).sum(0)
            ref[176:] = (np.abs(u) * (vis @ np.abs(w))).sum(0)
            errs.append(float(np.max(abs(ref - res[h])) / vis.sum()))
    assert max(errs) < 1e-10
    return max(errs)


def attention(q,k,v,edges,wide):
    # Same-document causality. Local chunks get exactly 512 left positions, plus
    # earlier positions within the chunk. SDPA uses an explicit banded mask.
    T,H,_=q.shape
    q=q.transpose(0,1).unsqueeze(0)
    k=k.transpose(0,1).repeat_interleave(6,dim=0).unsqueeze(0)
    v=v.transpose(0,1).repeat_interleave(6,dim=0).unsqueeze(0)
    out=torch.empty_like(q)
    if wide:
        for a,b in zip(edges[:-1],edges[1:]):
            out[:,:,a:b]=F.scaled_dot_product_attention(q[:,:,a:b],k[:,:,a:b],v[:,:,a:b],is_causal=True)
    else:
        block=512
        pos=torch.arange(T)
        doc=torch.from_numpy(np.repeat(np.arange(len(edges)-1),np.diff(edges)))
        for a in range(0,T,block):
            b=min(a+block,T)
            l=max(0,a-512)
            dist=pos[a:b,None]-pos[None,l:b]
            mask=((dist>=0)&(dist<=512)&(doc[a:b,None]==doc[None,l:b]))
            out[:,:,a:b]=F.scaled_dot_product_attention(q[:,:,a:b],k[:,:,l:b],v[:,:,l:b],attn_mask=mask)
    return out[0].transpose(0,1).reshape(T,-1)

def rotate(x,c,s):
    f=c.shape[-1]
    a,b=x[...,:f],x[...,f:2*f]
    return torch.cat([a*c-b*s,b*c+a*s,x[...,2*f:]],-1)

def counts(edges):
    """Independent count and distance sum over each packed segment."""
    d = np.diff(edges)
    n = np.minimum(d-1, W)
    local = (d*(n+1)-n*(n+1)//2).sum()
    global_ = (d*(d+1)//2).sum()
    dl = (d*n*(n+1)//2-n*(n+1)*(2*n+1)//6).sum()
    dg = ((d-1)*d*(d+1)//6).sum()
    return np.array([[global_, dg] if l % 4 == 3 else [local, dl] for l in range(20)], dtype=np.int64)



def forward(net,x,chosen):
    edges=segments(x)
    t=np.arange(len(x),dtype=np.int64)
    start=np.repeat(edges[:-1],np.diff(edges))
    local=np.maximum(start,t-W)
    c,s=net.rotary_emb(torch.from_numpy((t-start)[:,None]))
    h=net.embed(torch.tensor(x.astype(np.int64)))
    qm=torch.tensor([p['m'] for p in chosen],dtype=torch.long)
    kn=torch.tensor([p['n'] for p in chosen],dtype=torch.long)
    count=counts(edges)
    Q,K,S=[],[],[]
    for l,block in enumerate(net.layers):
        z=block.attn_norm(h)
        att=block.attn
        q=att.q_norm(att.q_proj(z).reshape(-1,24,D)).contiguous()
        k=att.k_norm(att.k_proj(z).reshape(-1,4,D)).contiguous()
        wide=(l+1)%4==0
        low=start if wide else local
        offset=t-low
        assert (offset+1).sum()==count[l,0]
        assert (offset*(offset+1)//2).sum()==count[l,1]
        S.append(rolling(q.numpy(),k.numpy(),low,16))
        Q.append(q[qm].numpy())
        K.append(k[kn].numpy())
        if l==19: break
        a=attention(rotate(q,c,s),rotate(k,c,s),att.v_proj(z).reshape(-1,4,D),edges,wide)
        h=h+att.o_proj(a*torch.sigmoid(att.g_proj(z)))
        h=h+block.mlp(block.mlp_norm(h))
    assert np.isfinite(S).all()
    return dict(q=np.stack(Q,1),k=np.stack(K,1),sums=np.stack(S),count=count,edges=edges)

def load(path):
    state=torch.load(path,weights_only=True,mmap=True,map_location='cpu')
    assert len(state)==243 and sum(w.numel() for w in state.values())==792892928
    assert all(w.dtype==torch.float32 for w in state.values())
    with torch.device('meta'):
        net=ref.Transformer(ARGS)
    net.load_state_dict(state,strict=True,assign=True)
    net.rotary_emb=ref.RotaryEmbedding(32,100000)
    np.testing.assert_array_equal(net.rotary_emb.inv_freq.numpy(),THETA.astype(np.float32))
    return net.eval()

def parity(net,x):
    # A packed sequence is measured separately within each document. Test both
    # reference masks, including the position at distance 513 and every KV group.
    n=547
    x=x[:n].copy()
    x[x==32770]=1
    seen={'q':[],'k':[]}
    def hook(name):
        def save(mod,inp,out):
            seen[name].append(out[0].transpose(0,1).numpy())
        return save
    handles=[getattr(block.attn,key+'_norm').register_forward_hook(hook(key)) for block in net.layers for key in seen]
    net(input_ids=torch.tensor(x[None].astype('int64')))
    for h in handles: h.remove()
    measured=forward(net,x,[dict(m=j,n=j) for j in range(n)])
    errs={key:float(np.linalg.norm(np.stack(val,axis=1)-measured[key])/np.linalg.norm(val)) for key,val in seen.items()}
    print('relative errors vs reference model',errs,flush=True)
    assert max(errs.values())<1e-4
    return errs

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--shard',type=int,default=0)
    p.add_argument('--split',type=int,default=1)
    p.add_argument('--raw',type=Path,default=ROOT/'raw')
    p.add_argument('--checkpoint',type=Path,default=CHECKPOINT)
    a=p.parse_args()
    assert 0<=a.shard<a.split<=32
    a.raw.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(int(os.getenv('OMP_NUM_THREADS','12')))
    torch.set_num_interop_threads(1)
    err=dense_test()
    xs,meta=dataset(VAL)
    pairs=samples(xs,TOKENIZER)
    net=load(a.checkpoint)
    stat=a.checkpoint.stat()
    tag=f'{stat.st_size}-{stat.st_mtime_ns}-{stat.st_ino}'
    print('strict load, dense error',err,'task',a.shard,flush=True)
    if a.shard==0:
        checks=parity(net,xs['climbmix'][0])
        with a.checkpoint.open('rb') as handle: digest=hashlib.file_digest(handle,'sha256').hexdigest()
        info=dict(model='partial08',file=a.checkpoint.name,sha256=digest,tag=tag,args=asdict(ARGS),
                  torch_version=str(torch.__version__),num_parameters=792892928,checkpoint_tensors=243,
                  validation_sha256={key:meta[key]['sha256'] for key in xs},
                  qk_precision='FP32',aggregation_precision='FP64',local_max_distance=W,
                  global_layers=[4,8,12,16,20],frequencies=THETA.tolist(),max_abs_dense_mean_error=err,
                  reference_rel_l2=checks)
        (a.raw/'model.json').write_text(json.dumps(info,indent=2))
        (a.raw/'pairs.json').write_text(json.dumps([{k:v for k,v in p.items() if not k.endswith('_context')} for p in pairs],ensure_ascii=False))
    for j in range(a.shard,32,a.split):
        source,row=schedule()[j]
        dest=a.raw/f'row_{j:03d}.npz'
        if dest.exists():
            with np.load(dest,allow_pickle=False) as old: assert str(old['tag'])==tag
            continue
        chosen=[r for r in pairs if r['source']==source and r['row']==row]
        t0=time.perf_counter()
        arrays=forward(net,xs[source][row],chosen)
        tmp=dest.with_suffix(f'.tmp.{os.getpid()}.npz')
        np.savez(tmp,**arrays,ids=np.array([r['pair_id'] for r in chosen],dtype='U4'),source=source,row=row,tag=tag)
        tmp.replace(dest)
        print('row',j,source,row,'pairs',len(chosen),'seconds',round(time.perf_counter()-t0,2),flush=True)

if __name__=='__main__':
    with torch.inference_mode():
        main()
