"""Compare the fused QK, FA3 path and derivatives with an independent dense PyTorch score."""
from pathlib import Path
import sys, math
import torch
from check_tables import configs,frequencies
from model_01b_optimized import model_args_01b,Transformer
from qk_rope_optimized import fused_qk_norm_rope
from flash_attn_interface import flash_attn_varlen_func

torch.manual_seed(42)
torch.backends.cuda.matmul.allow_tf32=False
torch.set_default_device('cuda')
def relative(u,v):
    return float((u.float()-v.float()).norm()/v.float().norm())
def check(name,active,d):
    args=model_args_01b(name,dtype=torch.bfloat16)
    args.vocab_size=111
    args.embed_dim=64
    args.inter_dim=128
    net=Transformer(args).eval()
    win=int(name[1:])
    t=win+39
    cu=torch.tensor([0,19,t],dtype=torch.int32)
    idx=torch.arange(t)
    pos=torch.where(idx<19,idx,idx-19)
    # Inspect the real positional tables using the same forward entry point as training.
    class Captured(Exception):pass
    tables=[]
    def capture(attn,inp,kw):
        tables.append(kw['position_embeddings'])
        raise Captured()
    net.layers[0].attn.register_forward_pre_hook(capture,with_kwargs=True)
    try:net(input_ids=(idx%args.vocab_size)[None,:],cu_seqlens=cu,max_seqlen=t-19)
    except Captured:pass
    c,s=tables[0]
    attn=net.layers[0].attn
    x=torch.randn(1,t,4096,dtype=torch.bfloat16)[...,:2048].requires_grad_()
    v=torch.randn(t,4,128,dtype=torch.bfloat16,requires_grad=True)
    qw,kw=attn.q_norm.weight,attn.k_norm.weight
    assert attn._can_fuse_qk_rope(x,c,s)
    q,k=fused_qk_norm_rope(x,qw,kw,c,s,12,4,1.e-6)
    out=flash_attn_varlen_func(q,k,v,cu_seqlens_q=cu,cu_seqlens_k=cu,max_seqlen_q=t-19,max_seqlen_k=t-19,
                              seqused_q=None,seqused_k=None,causal=True,window_size=(win,0))
    if isinstance(out,tuple):out=out[0]
    # Explicitly divide each rotated dot by sqrt(d), the complement by sqrt(128).
    a,b=x[0].float().view(t,16,128).split([12,4],dim=1)
    def norm(a,w):return a*torch.rsqrt(a.square().mean(-1,keepdim=True)+1e-6)*w.float()
    a,b=norm(a,qw),norm(b,kw).repeat_interleave(3,dim=1)
    a,b=a.transpose(0,1),b.transpose(0,1)
    inactive=[j for j in range(128) if j not in active and j-16 not in active]
    score=a[...,inactive]@b[...,inactive].transpose(-1,-2)/math.sqrt(128)
    delta=pos[:,None]-pos
    for i in active:
        qi,qj,ki,kj=a[...,i,None],a[...,16+i,None],b[...,None,:,i],b[...,None,:,16+i]
        angle=delta*frequencies(name)[i]
        score=score+((qi*ki+qj*kj)*angle.cos()+(qi*kj-qj*ki)*angle.sin())/math.sqrt(d)
    allowed=((idx[:,None]<19)==(idx<19))&(delta>=0)&(delta<=win)
    ref=(score.masked_fill(~allowed,-torch.inf).softmax(-1)@v.float().repeat_interleave(3,1).transpose(0,1)).transpose(0,1)
    dy=torch.randn_like(out)
    grad=torch.autograd.grad((out.float()*dy.float()).sum(),(x,qw,kw,v))
    gref=torch.autograd.grad((ref*dy.float()).sum(),(x,qw,kw,v))
    errs=[relative(out,ref)]+[relative(g,h) for g,h in zip(grad,gref)]
    print(name,'relative l2: out, dx, dqgain, dkgain, dv',*errs,flush=True)
    assert all(math.isfinite(e) for e in errs) and errs[0]<0.04 and max(errs)<0.08
for cfg in configs():
    if len(sys.argv)==1 or cfg[0]==sys.argv[1]:check(*cfg)
