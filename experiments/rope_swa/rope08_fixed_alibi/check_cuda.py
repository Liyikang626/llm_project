"""Check the exact 24Q/4KV packed SWA512 ALiBi forward/backward against dense attention."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).parent/"train"))
import torch
from model_08b_optimized import _alibi_slopes
from alibi_packed import linear_bias_table
from kerple_packed import build_power_masks,packed_power_attention

torch.manual_seed(42)
torch.set_float32_matmul_precision("highest")
device="cuda"
ends=[0,19,546,1091]
cu=torch.tensor(ends,dtype=torch.int32,device=device)
q=torch.randn(1091,24,128,device=device,dtype=torch.bfloat16,requires_grad=True)
k=torch.randn(1091,4,128,device=device,dtype=torch.bfloat16,requires_grad=True)
v=torch.randn_like(k,requires_grad=True)
slopes=_alibi_slopes(24,device)
table=linear_bias_table(slopes,1091)
assert not table.requires_grad
assert torch.equal(table[:,1],-slopes) and torch.equal(table[:,512],-512*slopes)
out=packed_power_attention(q,k,v,build_power_masks(cu,1091,windows=((512,0),))[(512,0)],table)
terms=[]
for a,b in zip(ends,ends[1:]):
    qi=q[a:b].transpose(0,1).float()
    ki=k[a:b].transpose(0,1).float().repeat_interleave(6,0)
    vi=v[a:b].transpose(0,1).float().repeat_interleave(6,0)
    pos=torch.arange(b-a,device=device)
    distance=pos[:,None]-pos[None,:]
    scores=(qi@ki.mT)/(128**.5)-slopes[:,None,None]*distance
    scores=scores.masked_fill((distance<0)|(distance>512),-torch.inf)
    terms.append((scores.softmax(-1)@vi).transpose(0,1))
ref=torch.cat(terms)
torch.testing.assert_close(out.float(),ref,atol=.025,rtol=.025)
direction=torch.randn_like(out)
actual=torch.autograd.grad((out*direction).sum(),(q,k,v),retain_graph=True)
expected=torch.autograd.grad((ref*direction).sum(),(q,k,v))
for x,y in zip(actual,expected):
    relative=(x.float()-y.float()).norm()/y.float().norm()
    assert relative<.035,relative
    assert torch.isfinite(x).all()
print("PASS packed ALiBi: GQA24/4, boundaries, causal window512, negative slope, forward/backward",flush=True)
