"""Check scalar YaRN equations, scale-one identity, and cached scaled inference."""
import copy
import math
import torch
from inference import architecture as m,attach,forward,reset
from yarn import YaRN,apply

torch.set_num_threads(1)
torch.manual_seed(42)
original=m.RotaryEmbedding(32,100000)
y=YaRN(original)
lo=max(0,math.floor(32*math.log(16384/(32*2*math.pi))/(2*math.log(100000))))
hi=min(31,math.ceil(32*math.log(16384/(2*math.pi))/(2*math.log(100000))))
reference=[]
for i in range(16):
    blend=min(1.,max(0.,(i-lo)/(hi-lo)))
    reference.append(100000.**(-2*i/32)*((1-blend)+blend/4))
torch.testing.assert_close(y.inv_freq,torch.tensor(reference),rtol=2e-7,atol=1e-10)
assert y.mscale==1.+.1*math.log(4)
pos=torch.tensor([[0,16383,32767,65535]])
c,s=y(pos)
torch.testing.assert_close(c.square()+s.square(),torch.full_like(c,y.mscale**2),rtol=2e-7,atol=2e-7)
cfg=m.ModelArgs(64,96,128,24,4,128,32,4,100000)
model=attach(m.Transformer(cfg).eval())
identical=apply(copy.deepcopy(model),1)
ids=torch.randint(0,64,(19,))
with torch.inference_mode():
    torch.testing.assert_close(forward(model,ids),forward(identical,ids),rtol=0,atol=0)
    scaled=apply(copy.deepcopy(model))
    reset(scaled)
    _=forward(scaled,ids[:-1])
    cached=forward(scaled,ids[-1:],start=18)
    reset(scaled)
    full=forward(scaled,ids)
    torch.testing.assert_close(cached,full,rtol=1e-4,atol=2e-5)
print("PASS YaRN reference equations, factor1 exact identity, FP32 tables through64K, factor4 cache")
