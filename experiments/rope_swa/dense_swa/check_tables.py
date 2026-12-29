"""CPU-only independent checks for the SWA window experiments. No datasets or checkpoints."""
from pathlib import Path
import math
import sys
from types import SimpleNamespace
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / 'train'))
import model_08b_optimized as impl
from model_01b_optimized import Transformer, model_args_01b


def configs():
    for name in ("d480","d512","d544","r512"):
        yield name,list(range(16)),128

def frequencies(name):
    order = range(86,77,-1) if name=="r512" else range(78,87)
    return [10**(-5*i/16) for i in [*range(6),*(n/12 for n in order),8]]


def reference(x, wq, wk, active, divisor, positions, omega):
    # Independent coefficient formula in relative coordinates, after per-head RMSNorm.
    q, k = x.unflatten(-1,(16,128)).transpose(1,2).split([12,4], dim=1)
    def norm(a,w):
        return a * (a.square().mean(-1,keepdim=True)+1e-6).rsqrt() * w
    q, k = norm(q,wq), norm(k,wk).repeat_interleave(3,dim=1)
    inactive = [j for j in range(128) if j not in active and j-16 not in active]
    score = (q[...,inactive] @ k[...,inactive].transpose(-2,-1)) / math.sqrt(128)
    delta = positions[:,None].double()-positions[None,:].double()
    for i in active:
        angle = delta * omega[i]
        a,b = q[...,i,None], q[...,i+16,None]
        u,v = k[...,None,:,i], k[...,None,:,i+16]
        score = score + ((a*u+b*v)*angle.cos() + (a*v-b*u)*angle.sin())/math.sqrt(divisor)
    return score


def compare(attn, cs, active, d, omega):
    pos=torch.tensor([0,1,3,5,6,11,17,20])
    x=torch.randn(1,len(pos),16*128,dtype=torch.float64,requires_grad=True)
    q,k=attn._eager_qk_norm_rope(x, *(z[:,pos] for z in cs))
    actual=(q @ k.repeat_interleave(3,dim=1).transpose(-1,-2))/math.sqrt(128)
    args=(x,attn.q_norm.weight,attn.k_norm.weight)
    expected=reference(*args,active,d,pos,omega)
    torch.testing.assert_close(actual,expected,rtol=1e-5,atol=1e-5)
    factor=torch.randn_like(actual)
    grad1=torch.autograd.grad((actual*factor).sum(),args)
    grad2=torch.autograd.grad((expected*factor).sum(),args)
    for got,ref in zip(grad1,grad2):
        torch.testing.assert_close(got,ref,rtol=2e-5,atol=2e-5)
    v=torch.randn_like(k)
    mask=pos[None,:,None]>=pos[None,None,:]
    out=impl.scaled_dot_product_attention(q,k,v,mask)
    refout=expected.masked_fill(~mask.unsqueeze(1),-torch.inf).softmax(-1) @ v.repeat_interleave(3,dim=1)
    torch.testing.assert_close(out,refout,rtol=1e-5,atol=1e-5)
    return (actual-expected).abs().max().item()


def check(name,active,d):
    torch.manual_seed(42)
    args=model_args_01b(name)
    assert (args.head_dim,args.num_attention_heads,args.num_key_value_heads,args.n_layers)==(128,12,4,6)
    args.vocab_size,args.embed_dim,args.inter_dim=37,32,64
    net=Transformer(args).eval()
    assert not net.use_alibi and net.kerple_powers is None
    freq=torch.tensor([100000.**(-i/16) for i in range(16)],dtype=torch.float32)
    torch.testing.assert_close(net.rotary_emb.inv_freq,freq,rtol=0,atol=0)
    local=torch.tensor(frequencies(name),dtype=torch.float32)
    torch.testing.assert_close(net.local_rotary_emb.inv_freq,local,rtol=0,atol=0)
    win=int(name[1:])
    assert args.swa_window==win and net.local_planes is None
    seq=win+11
    tok=torch.randint(0,37,(1,seq))
    ar=torch.arange(seq)
    delta=ar[:,None]-ar[None,:]
    tables=[]
    def capture(attn,inputs,kwargs):
        assert attn.alibi_slopes is None and not attn.use_alibi
        assert kwargs.get('power_bias') is None
        tables.append(kwargs['position_embeddings'])
    for layer in net.layers:
        layer.attn.register_forward_pre_hook(capture,with_kwargs=True)
    masks=[]
    def checkmask(q,k,v,attention_mask,**kwargs):
        assert kwargs['alibi_slopes'] is None and kwargs['power_bias'] is None
        masks.append(attention_mask[0])
        return torch.zeros_like(q)
    with torch.no_grad(), patch.object(impl,'scaled_dot_product_attention',checkmask):
        net(input_ids=tok)
    assert len(tables)==len(masks)==6
    maxerr=0.
    for layer,cs in enumerate(tables):
        full=layer==3
        selected=list(range(16)) if full else active
        divisor=128 if full else d
        mask=delta>=0 if full else (delta>=0)&(delta<=win)
        assert torch.equal(masks[layer],mask)
        on=torch.tensor([i in selected for i in range(16)])
        ang=ar[:,None].float()*(freq if full else local)
        gain=(128/divisor)**0.25
        for z,expected in zip(cs,[torch.where(on,ang.cos()*gain,1.),torch.where(on,ang.sin()*gain,0.)]):
            torch.testing.assert_close(z[0],expected,rtol=1e-6,atol=1e-6)
        maxerr=max(maxerr,compare(net.layers[layer].attn,cs,selected,divisor, [100000.**(-i/16) for i in range(16)] if full else frequencies(name)))
    # Verify actual packed call arguments and per-document resets without calling CUDA.
    calls=[]
    cu=torch.tensor([0,9,seq],dtype=torch.int32)
    def flash_spy(q,k,v,**kw):
        assert kw['causal'] and kw.get('softmax_scale') in (None,128**-0.5)
        assert torch.equal(kw['cu_seqlens_q'],cu) and torch.equal(kw['cu_seqlens_k'],cu)
        calls.append(kw['window_size'])
        return torch.zeros_like(q)
    stub=SimpleNamespace(flash_attn_varlen_func=flash_spy)
    with torch.no_grad(),patch.dict(sys.modules,{'flash_attn_interface':stub}):
        net(input_ids=tok,cu_seqlens=cu,max_seqlen=seq-9)
    assert len(tables)==12 and calls==[(win,0)]*3+[(-1,-1)]+[(win,0)]*2
    reset=torch.cat([torch.arange(9),torch.arange(seq-9)])
    for original,packed in zip(tables[:6],tables[6:]):
        for z,w in zip(original,packed):
            torch.testing.assert_close(z[:,reset],w,rtol=0,atol=0)
    print(name,'CPU checks passed, max absolute logit error',maxerr,flush=True)


if __name__=='__main__':
    torch.set_num_threads(min(4,torch.get_num_threads()))
    for cfg in configs():
        if len(sys.argv)==1 or cfg[0]==sys.argv[1]:check(*cfg)
