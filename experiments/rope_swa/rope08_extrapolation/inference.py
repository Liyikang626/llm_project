"""Shared inference implementation. Cached decoding preserves absolute RoPE positions."""
import importlib.util
import os
from pathlib import Path
import sys
import types

import torch
import torch.nn.functional as F

BASE=Path(os.environ.get("ROPE08_CODE",str(Path(__file__).resolve().parents[1]/"b08_swa/continuation/train")))
sys.path.insert(0,str(BASE))
import model_08b_optimized as architecture

ORIGINAL="/home/15Cu2Plus/assignment-3/runs/2026-11-28_09:28:17/model.pt"
ALIBI="/home/15Cu2Plus/llm_project_rope_swa/experiments/rope_swa/rope08_fixed_alibi/runs/fixed_alibi/s42/193908/final.pt"

def configure_bias(model,enabled):
    model.local_linear_bias=enabled
    model.use_alibi=enabled
    for layer in model.layers:
        layer.attn.use_alibi=enabled and not architecture._is_full_attention_layer(layer.attn.layer_idx)
    return model


def attach(model):
    model.use_alibi=False  # The adapter prepares the shared packed mask directly.
    model._eval_masks={}
    for layer in model.layers:
        attn=layer.attn
        attn._original_forward=attn.forward
        attn._eval_owner=model._eval_masks
        attn._cached=None
        attn.forward=types.MethodType(attention,attn)
    return model


def reset(model):
    model._eval_masks.clear()
    for layer in model.layers:layer.attn._cached=None


def attention(self,x,attention_mask,position_embeddings,past_key_values=None,
              cu_seqlens=None,max_seqlen=None,**unused):
    qwidth=self.num_attention_heads*self.head_dim
    kvwidth=self.num_key_value_heads*self.head_dim
    packed=torch.cat([getattr(self,n).weight for n in ("q_proj","k_proj","v_proj","g_proj")])
    qkvg=architecture._packed_projection(x,packed)
    qk,v,g=qkvg.split((qwidth+kvwidth,kvwidth,qwidth),-1)
    q,k=self._eager_qk_norm_rope(qk,*position_embeddings)
    q,k=q.to(x.dtype),k.to(x.dtype)
    v=v.unflatten(-1,(self.num_key_value_heads,self.head_dim)).transpose(1,2)
    decode=self._cached is not None
    if decode:
        k=torch.cat((self._cached[0],k),-2)
        v=torch.cat((self._cached[1],v),-2)
    local=not architecture._is_full_attention_layer(self.layer_idx)
    window=512 if local else -1
    if x.is_cuda and not decode:
        if self.use_alibi:
            from kerple_packed import build_power_masks,packed_power_attention
            from alibi_packed import linear_bias_table
            key=(x.shape[1],str(x.device))
            if key not in self._eval_owner:
                masks=build_power_masks(cu_seqlens,x.shape[1],windows=((512,0),))
                self._eval_owner[key]=(masks[(512,0)],linear_bias_table(self.alibi_slopes,x.shape[1]))
            mask,table=self._eval_owner[key]
            out=packed_power_attention(q[0].transpose(0,1),k[0].transpose(0,1),
                                       v[0].transpose(0,1),mask,table).unsqueeze(0)
        else:
            from flash_attn_interface import flash_attn_varlen_func
            out=flash_attn_varlen_func(q[0].transpose(0,1),k[0].transpose(0,1),v[0].transpose(0,1),
                cu_seqlens_q=cu_seqlens,cu_seqlens_k=cu_seqlens,max_seqlen_q=x.shape[1],
                max_seqlen_k=x.shape[1],seqused_q=None,seqused_k=None,
                causal=True,window_size=(window,0))[0].unsqueeze(0)
        out=out.transpose(1,2)
    elif x.is_cuda and decode and not self.use_alibi:
        from flash_attn_interface import flash_attn_varlen_func
        cq=torch.tensor([0,q.size(-2)],device=x.device,dtype=torch.int32)
        ck=torch.tensor([0,k.size(-2)],device=x.device,dtype=torch.int32)
        out=flash_attn_varlen_func(q[0].transpose(0,1),k[0].transpose(0,1),v[0].transpose(0,1),
                cu_seqlens_q=cq,cu_seqlens_k=ck,max_seqlen_q=q.size(-2),
                max_seqlen_k=k.size(-2),seqused_q=None,seqused_k=None,
                causal=True,window_size=(window,0))[0].unsqueeze(0).transpose(1,2)
    else:
        qi=torch.arange(q.size(-2),device=x.device)+k.size(-2)-q.size(-2)
        ki=torch.arange(k.size(-2),device=x.device)
        distance=qi[:,None]-ki[None,:]
        mask=(distance>=0)&((distance<=512) if local else True)
        if self.use_alibi:
            bias=-self.alibi_slopes[:,None,None]*distance.float()
        else:
            bias=torch.zeros_like(distance,dtype=q.dtype).unsqueeze(0)
        bias=bias.masked_fill(~mask,float("-inf"))
        out=F.scaled_dot_product_attention(q.float(),
                  k.float().repeat_interleave(q.size(1)//k.size(1),1),
                  v.float().repeat_interleave(q.size(1)//v.size(1),1),
                  attn_mask=bias.float()).to(q.dtype)
    self._cached=(k[:,:,-512:].contiguous(),v[:,:,-512:].contiguous()) if local else (k,v)
    out=out.transpose(1,2).flatten(2)
    return self.o_proj(architecture.attention_gate(out,g))


def load(kind,device="cuda"):
    path=ORIGINAL if kind=="baseline36618" else ALIBI
    from torch.torch_version import TorchVersion
    with torch.serialization.safe_globals([TorchVersion]):
        state=torch.load(path,map_location="cpu",mmap=True,weights_only=True)
    if kind=="baseline36618":
        assert str(state["training_config"]["runtime"]["slurm_job_id"])=="36618"
    else:
        assert str(state["training"]["job_id"])=="193908"
    weights={k.replace(".attn.gate.",".attn.g_proj."):v for k,v in state["model"].items()}
    args=architecture.ModelArgs(32801,1536,4096,24,4,128,32,20,100000,
                   param_dtype=torch.bfloat16)
    with torch.device(device):model=architecture.Transformer(args)
    model.load_state_dict(weights,strict=True)
    return attach(configure_bias(model.eval(),kind!="baseline36618"))


@torch.inference_mode()
def forward(model,ids,start=0,tail=1):
    x=torch.as_tensor(ids,device=next(model.parameters()).device,dtype=torch.long).reshape(1,-1)
    cu=torch.tensor([0,x.numel()],device=x.device,dtype=torch.int32)
    pos=torch.arange(start,start+x.numel(),device=x.device).unsqueeze(0)
    hook=model.lm_head.register_forward_pre_hook(lambda mod,args:(args[0][:,-tail:],))
    try:
        return model(input_ids=x,position_ids=pos,cu_seqlens=cu,max_seqlen=x.numel())
    finally:hook.remove()


@torch.inference_mode()
def generate(model,ids,limit=128):
    reset(model)
    scores=forward(model,ids)
    output=[]
    for i in range(limit):
        token=int(scores[0,-1].argmax())
        output.append(token)
        if token in (32768,32769,32770):break
        scores=forward(model,[token],start=len(ids)+i)
    reset(model)
    return output
