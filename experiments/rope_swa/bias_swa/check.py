import sys, torch, math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent/'train'))
from model_01b_optimized import model_args_01b, Transformer
from window_bias import *
from model_08b_optimized import _alibi_slopes
from alibi_packed import linear_bias_table
from dataclasses import replace
torch.set_num_threads(1)
torch.manual_seed(42)
slopes=_alibi_slopes(12,torch.device('cpu'))
def construct(mode):
    torch.manual_seed(42)
    a=replace(model_args_01b(mode),embed_dim=32,inter_dim=64,head_dim=32,vocab_size=80)
    return Transformer(a)
def sample(m):
    return m(input_ids=torch.arange(11)[None])
old=sample(construct('swa16_alibi')).detach()
old_b=sample(construct('swa16_nope')).detach()
old_a=sample(construct('partial')).detach()
for m in PAIRS:
    model=construct(m)
    p=model.bias_params
    assert (0 if p is None else p.numel())==dict(E=60,F=120,G=120,H=180).get(m,0)
    t=tables(m,p,slopes,32768)
    assert len(t)==5
    for x in t:
        target=linear_bias_table(slopes,513) if m in 'CDE' else torch.zeros(12,513)
        torch.testing.assert_close(x[:,:513],target,rtol=0,atol=0)
    y=sample(model)
    if m in 'ABCEF':
        torch.testing.assert_close(y,dict(A=old_a,B=old_b,C=old,E=old,F=old_b)[m],atol=1e-6,rtol=1e-6)
    if p is not None:
        y.square().sum().backward()
        assert p.grad is not None and torch.isfinite(p.grad).all()
        assert (p.grad.abs().sum((1,2))>0).all()
        if m=='H': assert torch.count_nonzero(p.grad[...,2])==0
        with torch.no_grad():
            p.copy_(torch.linspace(-0.4,0.7,p.numel()).view_as(p))
        p.grad=None
        vals=tables(m,p,slopes,32768)
        for j,x in enumerate(vals):
            for h in [0,11]:
                z=p[j,h].tolist()
                for d in [0,1,31,512]:
                    if m=='E': v=-d*slopes[h].item()*math.exp(z[0])
                    else:
                        a=(OMEGA0*math.exp(z[2]) if m=='H' else THETA7)*d
                        v=z[0]*(math.cos(a)-1)+z[1]*math.sin(a)
                    assert abs(v-x[h,d].item()) < 1.e-5*(1+abs(v))
        sum(x[:,1:513].sum() for x in vals).backward()
        assert (p.grad.abs().sum((0,1))>0).all()
    print(m,PAIRS[m],'passed',flush=True)
