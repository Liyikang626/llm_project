"""Compare training-module pre-RoPE Q,K with the independent CPU measurement implementation."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent/'train'))
import numpy as np
import torch
import probe
import reference_model
from model_01b_optimized import model_args_01b,Transformer
from model_08b_optimized import _alibi_slopes

@torch.no_grad()
def check(mode):
    torch.manual_seed(42)
    args=model_args_01b(mode)
    args.vocab_size=151
    args.embed_dim=64
    args.inter_dim=176
    net=Transformer(args).eval()
    ref=reference_model.Transformer(reference_model.ModelArgs(151,64,176,12,4,128,32,6,100000)).eval()
    ref.load_state_dict(net.state_dict(),strict=True)
    assert torch.equal(net.rotary_emb.inv_freq,ref.rotary_emb.inv_freq)
    t=547
    ids=torch.randint(151,(1,t))
    pos=torch.arange(t)
    sl=_alibi_slopes(12,'cpu')
    table=probe.layer_slopes(mode,{'alibi_slopes':sl.tolist()})
    nf=probe.groups(mode)[0]
    data={key:[] for key in ['q','k']}
    def record(key):
        def hook(mod,inputs,output):
            data[key].append(output[0].transpose(0,1).numpy())
        return hook
    def check_angles(layer):
        def hook(mod,args,kwargs):
            c,s=kwargs['position_embeddings']
            ang=pos[:,None].float()*ref.rotary_emb.inv_freq
            ang[:,nf[layer]:]=0
            torch.testing.assert_close(c[0],ang.cos(),atol=1e-6,rtol=0)
            torch.testing.assert_close(s[0],ang.sin(),atol=1e-6,rtol=0)
            b=mod.alibi_slopes
            if layer==3 or mode!='swa16_alibi':
                assert b is None
            else:
                assert torch.equal(b,sl)
        return hook
    for i,layer in enumerate(net.layers):
        layer.attn.register_forward_pre_hook(check_angles(i),with_kwargs=True)
        for key in data:
            getattr(layer.attn,key+'_norm').register_forward_hook(record(key))
    net(input_ids=ids)
    probe.torch=torch
    out=probe.row_pass(ref,ids[0].numpy(),[dict(m=j,n=j) for j in range(t)],nf,table)
    for key in data:
        a=np.stack(data[key],axis=1)
        err=np.linalg.norm(a-out[key])/np.linalg.norm(a)
        print(mode, key, 'rel_l2',err,flush=True)
        assert err<5e-5
if __name__=='__main__':
    for mode in ('partial','swa16_nope','swa16_alibi'):
        check(mode)
