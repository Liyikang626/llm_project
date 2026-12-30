"""Required GPU reference check before launching the full training recipe."""
import torch
from kerple_packed import build_power_masks, packed_power_attention
from linear_reduce import linear_reduce
from model_08b_optimized import _alibi_slopes

def reference(q,k,v,eta,docs):
    n,h,d=q.shape
    kk=k.float().repeat_interleave(h//k.size(1),dim=1)
    vv=v.float().repeat_interleave(h//v.size(1),dim=1)
    slopes=_alibi_slopes(h,q.device,(0,1,2,3,4,5))
    slopes=torch.cat((slopes[:6]*eta.exp(),slopes[6:]))
    distance=torch.arange(n,device=q.device)[:,None]-torch.arange(n,device=q.device)[None,:]
    allowed=(distance>=0)&(docs[:,None]==docs[None,:])
    scores=torch.einsum("mhd,nhd->hmn",q.float(),kk)*(d**-.5)-slopes[:,None,None]*distance.float()
    prob=scores.masked_fill(~allowed,-float("inf")).softmax(-1)
    return torch.einsum("hmn,nhd->mhd",prob,vv).to(q.dtype)

def verify_gpu_kernel(device):
    # >512-token document verifies this is full attention, with a ragged tail
    # and non-tile-aligned document boundaries to check isolation.
    torch.manual_seed(127)
    n=769
    cu=torch.tensor([0,19,660,n],dtype=torch.int32,device=device)
    docs=torch.bucketize(torch.arange(n,device=device),cu[1:],right=True,out_int32=True)
    starts=cu[docs.long()].contiguous()
    mask=build_power_masks(cu,n,windows=((-1,-1),))[(-1,-1)]
    q=torch.randn(n,12,128,device=device,dtype=torch.bfloat16,requires_grad=True)
    k=torch.randn(n,4,128,device=device,dtype=torch.bfloat16,requires_grad=True)
    v=torch.randn_like(k,requires_grad=True)
    eta=torch.linspace(-.2,.2,6,device=device,requires_grad=True)
    initial=_alibi_slopes(12,device,(0,1,2,3,4,5))
    slopes=torch.cat((initial[:6]*eta.exp(),initial[6:]))
    table=-slopes[:,None]*torch.arange(n,device=device,dtype=torch.float32)[None,:]
    out=linear_reduce(q,k,v,mask,table,docs,starts)
    dy=torch.randn_like(out)
    got=torch.autograd.grad(out,(q,k,v,eta),dy)
    ref=reference(q,k,v,eta,docs)
    wanted=torch.autograd.grad(ref,(q,k,v,eta),dy)
    errors={}
    for name,a,b in zip(("output","q_grad","k_grad","v_grad","slope_grad"),(out,*got),(ref,*wanted)):
        rel=(a.float()-b.float()).norm()/b.float().norm().clamp_min(1e-8)
        errors[name]=rel.item()
        if not torch.isfinite(rel) or rel>.05:
            raise RuntimeError(f"GPU preflight failed: {name} relative norm error {rel.item()}")
    fixed=packed_power_attention(q.detach(),k.detach(),v.detach(),mask,table.detach())
    torch.testing.assert_close(fixed,out.detach(),atol=.01,rtol=.02)
    torch.cuda.synchronize(device)
    print(f"GPU preflight PASSED: {errors}",flush=True)
