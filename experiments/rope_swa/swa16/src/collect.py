"""CPU reference pass. Uses the assignment's actual pre-RoPE, post-QK RMSNorm vectors."""
import os,sys,ctypes,time,csv,json,hashlib,argparse,platform
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from samples import SOURCES, dataset, segments, schedule, samples, L
import reference_model as ref

HERE=Path(__file__).resolve().parent
ROOT=Path.home()/'checkpoints'/'assignment-3'
FILES={'baseline':'baseline_0.1b_final.pt',
       'full':'rope_01b/rope_0.1b_full_seed42_3815steps_34641.pt',
       'partial':'rope_01b/rope_0.1b_partial_seed42_3815steps_34639.pt'}
VAL=Path('/cfs/datasets/course-llm-pretrain/val')
TOK=Path('/cfs/tokenizers/course-qwen-tokenizer/tokenizer.json')
def digest(path):
    with open(path,'rb') as file:
        return hashlib.file_digest(file,'sha256').hexdigest()

def load(name,root):
    p=root/FILES[name]
    d=torch.load(p,weights_only=True,map_location='cpu')
    dim=128 if name=='full' else 32
    base=100000
    if name!='baseline':
        assert d['format']=='assignment3-rope-01b-v1'
        assert d['rope_mode']==name and d['training']['rope_dim']==dim
        assert d['training']['rope_theta']==base and d['training']['steps']==3815
        assert not d['training'].get('rope_local_only',False)
    else:
        assert 'embed.weight' in d and 'model' not in d
    with torch.device('meta'):
        net=ref.Transformer(ref.ModelArgs(32801,768,2048,12,4,128,dim,6,base))
    net.load_state_dict(d.get('model',d),strict=True,assign=True)
    net.rotary_emb=ref.RotaryEmbedding(dim,base)
    assert all(x.dtype==torch.float32 for x in net.parameters())
    meta=dict(file=str(p),sha256=digest(p),format=d.get('format','state_dict'),
              training=d.get('training'),parameters=sum(p.numel() for p in net.parameters()),
              args=vars(net.args),inv_freq_fp32=net.rotary_emb.inv_freq.tolist())
    return net.eval(),meta

def attention(q,k,v,edges,wide):
    # Same-document causality. Local chunks get exactly 512 left positions, plus
    # earlier positions within the chunk. SDPA uses an explicit banded mask.
    T,H,_=q.shape
    q=q.transpose(0,1).unsqueeze(0)
    k=k.transpose(0,1).repeat_interleave(3,dim=0).unsqueeze(0)
    v=v.transpose(0,1).repeat_interleave(3,dim=0).unsqueeze(0)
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

def rolling(q,k,left,f):
    assert q.shape==(len(left),12,128) and k.shape==(len(left),4,128)
    assert q.dtype==k.dtype==torch.float32 and q.is_contiguous() and k.is_contiguous()
    assert left.dtype==np.int64 and left.flags.c_contiguous
    y=np.zeros((12,3*f+1),dtype=np.float64)
    reduce_pairs(len(left),f,q.data_ptr(),k.data_ptr(),left.ctypes.data,y.ctypes.data)
    return y

def brute_check(q,k,left,f):
    # Reset this test at an artificial boundary and check complete window and global sums.
    n=min(len(left),560)
    j=np.arange(n)
    low=np.where(j<16,0,16)
    if (np.arange(len(left))-left).max()<=512: low=np.maximum(low,j-512)
    computed=rolling(q[:n],k[:n],low.astype(np.int64),f)
    vis=(j[:,None]>=j)&(low[:,None]<=j)
    u=q[:n].double().numpy()
    v=k[:n].double().numpy()
    errs=[]
    for h in (0,5,11):
        z=u[:,h]; w=v[:,h//3]
        k1=vis.astype(np.float64)@w
        aa=(z[:,:f]*k1[:,:f]+z[:,f:2*f]*k1[:,f:2*f]).sum(0)
        bb=(z[:,:f]*k1[:,f:2*f]-z[:,f:2*f]*k1[:,:f]).sum(0)
        cc=(np.hypot(z[:,:f],z[:,f:2*f])*(vis.astype(np.float64)@np.hypot(w[:,:f],w[:,f:2*f]))).sum(0)
        rr=(z[:,2*f:]*k1[:,2*f:]).sum()
        truth=np.r_[aa,bb,cc,rr]
        np.testing.assert_allclose(computed[h]/vis.sum(),truth/vis.sum(),atol=1e-10,rtol=1e-10)
        errs.append(float(np.max(abs(computed[h]-truth))/vis.sum()))
    return max(errs)

@torch.inference_mode()
def run_row(net,x,chosen,check=False):
    edges=segments(x)
    t=np.arange(len(x),dtype=np.int64)
    start=np.repeat(edges[:-1],np.diff(edges))
    pos=torch.from_numpy(t-start)
    local=np.maximum(start,t-512)
    ids=torch.tensor(x.astype(np.int64))
    h=net.embed(ids)
    c,s=net.rotary_emb(pos[:,None])
    f=c.shape[-1]
    qm=torch.tensor([p['m'] for p in chosen],dtype=torch.long)
    kn=torch.tensor([p['n'] for p in chosen],dtype=torch.long)
    Q=[];K=[];S=[];err=[];N=[]
    for l,block in enumerate(net.layers):
        z=block.attn_norm(h)
        att=block.attn
        q=att.q_norm(att.q_proj(z).reshape(-1,12,128))
        k=att.k_norm(att.k_proj(z).reshape(-1,4,128))
        wide=(l==3)
        low=start if wide else local
        if check and l in (0,3): err.append(brute_check(q,k,low,f))
        S.append(rolling(q,k,low,f))
        N.append(int((t-low+1).sum()))
        Q.append(q[qm].numpy()); K.append(k[kn].numpy())
        if l==5: break
        a=attention(rotate(q,c,s),rotate(k,c,s),att.v_proj(z).reshape(-1,4,128),edges,wide)
        h=h+att.o_proj(a*torch.sigmoid(att.g_proj(z)))
        h=h+block.mlp(block.mlp_norm(h))
    return dict(q=np.stack(Q,1),k=np.stack(K,1),sums=np.stack(S),count=np.asarray(N),error=np.asarray(err),
                boundaries=edges)

@torch.inference_mode()
def reference_check(net,x):
    # Compare Q/K on 550 positions (two documents, incl. keys beyond the local window)
    # with the unmodified assignment PyTorch attention equations and forward hooks.
    x=np.array(x[:550],copy=True)
    x[19]=32770
    x[20:][x[20:]==32770]=123
    n=len(x)
    ii=np.arange(n)
    lo=np.repeat(segments(x)[:-1],np.diff(segments(x)))
    mask=torch.from_numpy((ii[:,None]>=ii)&(ii[None,:]>=lo[:,None])).unsqueeze(0)
    cap={'q':[],'k':[]}
    def hook(key):
        def record(module,args,out):
            cap[key].append(out[0].transpose(0,1).numpy())
        return record
    hooks=[getattr(b.attn,key+'_norm').register_forward_hook(hook(key)) for b in net.layers for key in ('q','k')]
    # Transformer.forward accepts only padding masks; pass the dense 3D causal
    # document mask directly to its original blocks (skip unused LM logits).
    h=net.embed(torch.tensor(x.astype(np.int64))[None])
    pos_emb=net.rotary_emb(torch.from_numpy(ii-lo)[None])
    for block in net.layers:
        h=block(h,attention_mask=mask,position_embeddings=pos_emb)
    for handle in hooks: handle.remove()
    res=run_row(net,x,[dict(m=m,n=m) for m in range(n)])
    errors={}
    for key in ['q','k']:
        ref_arr=np.stack(cap[key],axis=1)
        errors[key]=dict(max_abs=float(abs(ref_arr-res[key]).max()),
                         rel_l2=float(np.linalg.norm(ref_arr-res[key])/np.linalg.norm(ref_arr)))
        assert errors[key]['rel_l2']<0.0001,errors
    return errors

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--rows',type=int,default=32)
    parser.add_argument('--offset',type=int,default=0)
    parser.add_argument('--out',type=Path,default=Path('raw'))
    parser.add_argument('--root',type=Path,default=ROOT)
    parser.add_argument('--val',type=Path,default=VAL)
    parser.add_argument('--tokenizer',type=Path,default=TOK)
    parser.add_argument('--models',nargs='+',default=list(FILES),choices=list(FILES))
    args=parser.parse_args()
    assert 0<=args.offset<args.rows<=256
    out=args.out
    out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(int(os.getenv('OMP_NUM_THREADS','8')))
    torch.set_num_interop_threads(1)
    print('torch',torch.__version__,torch.get_num_threads(),torch.backends.cpu.get_cpu_capability(),flush=True)
    reduce_pairs=ctypes.CDLL(str(HERE/'moments.so')).reduce_pairs
    reduce_pairs.restype=None
    reduce_pairs.argtypes=[ctypes.c_int]*2+[ctypes.c_void_p]*4
    xs,meta=dataset(args.val)
    probes=samples(xs,args.tokenizer)
    stem=args.models[0]
    with open(out/f'pairs_{stem}.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(probes[0]))
        w.writeheader();w.writerows(probes)
    for name in args.models:
        net,info=load(name,args.root)
        info.update(torch_version=str(torch.__version__),data=meta,tokenizer_sha256=digest(args.tokenizer),
                    reference_errors=reference_check(net,xs[SOURCES[0]][0]))
        print(name,info['reference_errors'],flush=True)
        (out/f'{name}.json').write_text(json.dumps(info,indent=2))
        for j,(source,row) in enumerate(schedule()[args.offset:args.rows],args.offset):
            dest=out/f'{name}_{j:03d}.npz'
            if dest.exists(): continue
            t0=time.perf_counter()
            chosen=[p for p in probes if p['source']==source and p['row']==row]
            data=run_row(net,xs[source][row],chosen,j==0)
            assert np.isfinite(data['sums']).all()
            tmp=dest.with_suffix('.tmp.npz')
            np.savez(tmp,**data,ids=[p['pair_id'] for p in chosen],source=source,row=row)
            tmp.replace(dest)
            print(name,j,source,row,len(chosen),'pairs',data['count'][[0,3]],'%.2f sec'%(time.perf_counter()-t0),flush=True)
        del net
