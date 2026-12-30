"""Check packed attention vs dense FP32 with a document break and d=512 and 513."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent / 'train'))
from window_bias import *
from model_08b_optimized import _alibi_slopes
from kerple_packed import packed_power_attention,build_power_masks
torch.manual_seed(2026)
torch.backends.cuda.matmul.allow_tf32=False
total=768
cu=torch.tensor([0,131,total],dtype=torch.int32,device='cuda')
masks=build_power_masks(cu,total,windows=((512,0),))
slopes=_alibi_slopes(24,torch.device('cuda'))
t=torch.arange(total,device='cuda')
d=t[:,None]-t[None,:]
allowed=(d>=0)&(d<=512)&((t[:,None]<131)==(t[None,:]<131))
assert allowed[643,131] and not allowed[644,131] and not allowed[131,130]
q,k,v=[torch.randn(total,h,128,dtype=torch.bfloat16,device='cuda',requires_grad=True) for h in (24,4,4)]
dy=torch.randn_like(q)
def relerr(a,b):
    return ((a.float()-b.float()).norm()/b.float().norm().clamp_min(1.e-6)).item()
for mode in ['B08']:
    p=parameters_for(mode,'cuda')
    if p is not None:
        with torch.no_grad():
            p.uniform_(-.4,.4)
    table=tables(mode,p,slopes,total)[3]
    from linear_reduce import linear_reduce
    out=linear_reduce(q,k,v,masks[512,0],table,masks["b08_doc_ids"])
    args=(q,k,v,p) if p is not None else (q,k,v)
    grad=torch.autograd.grad(out,args,dy,retain_graph=True)
    Q,K,V=[a.float().transpose(0,1) for a in (q,k,v)]
    score=Q@K.repeat_interleave(6,0).transpose(1,2)/128**.5 + table[:,d.clamp_min(0)]
    prob=score.masked_fill(~allowed,-torch.inf).softmax(-1)
    ref=(prob@V.repeat_interleave(6,0)).transpose(0,1)
    grad_ref=torch.autograd.grad(ref,args,dy.float())
    errs=[relerr(out,ref)]+[relerr(a,b) for a,b in zip(grad,grad_ref)]
    print(mode,'rel_l2(out,dQ,dK,dV,dbias)',errs,flush=True)
    assert all(x<.04 for x in errs)
print('packed mask, numerical outputs and gradients passed')
