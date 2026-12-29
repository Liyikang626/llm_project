"""Check I and A with identical seeds, no bias, unchanged global layer and identity NoPE."""
import torch,sys,math
from dataclasses import replace
sys.path.insert(0,'train')
from model_01b_optimized import Transformer,model_args_01b
from window_bias import tables
from band_grid import LOCAL,GLOBAL
torch.set_num_threads(1)
def build(m):
    torch.manual_seed(42)
    a=replace(model_args_01b(m),embed_dim=32,inter_dim=64,head_dim=128,vocab_size=80)
    return Transformer(a)
a=build("A");i=build("I")
assert list(a.state_dict())==list(i.state_dict())
assert all(torch.equal(x,y) for x,y in zip(a.parameters(),i.parameters()))
assert i.bias_params is None and i.local_pairs==16 and not i.use_alibi
assert not any(t.count_nonzero() for t in tables('I',None,torch.ones(12),513))
w=torch.logspace(0,-35/16,steps=16,dtype=torch.float64).float()
torch.testing.assert_close(w,i.local_rotary.inv_freq,rtol=0,atol=0)
assert torch.equal(a.rotary_emb.inv_freq,i.rotary_emb.inv_freq)
assert torch.equal(i.local_rotary.inv_freq[-1],a.rotary_emb.inv_freq[7])
pos=torch.tensor([[0,1,5,512,513,16383]])
ids=torch.arange(6)[None]
captured=[]
def record(m,args,kw): captured.append(kw['position_embeddings'])
for layer in i.layers: layer.register_forward_pre_hook(record,with_kwargs=True)
out=i(input_ids=ids,position_ids=pos)
assert len(captured)==6
for l,tab in enumerate(captured,1):
    angle=pos.float().unsqueeze(-1)*(a.rotary_emb.inv_freq if l==4 else w)
    torch.testing.assert_close(tab,(angle.cos(),angle.sin()),rtol=0,atol=0)
assert not torch.equal(out,a(input_ids=ids,position_ids=pos))
out.square().mean().backward()
assert all(b.attn.q_proj.weight.grad.isfinite().all() for b in i.layers)
print('PASS exact FP32 endpoints, grid, layer routing, identical initialization, bias-free path and backward.')
