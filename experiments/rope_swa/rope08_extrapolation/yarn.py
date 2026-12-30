"""Static YaRN for this checkpoint's original 32-coordinate rotary subspace."""
import math
import torch
from torch import nn

CONFIG=dict(rope_type="yarn",factor=4.,original_max_position_embeddings=16384,
            target_max_position_embeddings=65536,rope_theta=100000.,rotary_dim=32,
            beta_fast=32.,beta_slow=1.,extrapolation_factor=1.,
            attention_factor=1.+.1*math.log(4.),
            scope="all 20 layers, original 32 rotary coordinates; remaining 96 NoPE unchanged",
            policy="static factor 4 at every evaluated length, no additional training")


class YaRN(nn.Module):
    def __init__(self,original,factor=4.):
        super().__init__()
        if factor<1:raise ValueError("factor must be at least one")
        dim=original.inv_freq.numel()*2
        if dim!=32 or original.theta!=100000:
            raise ValueError("Expected original 32-coordinate base100000 RoPE")
        self.mscale=1.+.1*math.log(factor)
        self.factor=factor
        if factor==1:
            freq=original.inv_freq.detach().clone()
        else:
            low=max(0,math.floor(dim*math.log(16384/(32*2*math.pi))/(2*math.log(100000))))
            high=min(dim-1,math.ceil(dim*math.log(16384/(2*math.pi))/(2*math.log(100000))))
            ramp=((torch.arange(dim//2,device=original.inv_freq.device,dtype=torch.float32)-low)/
                  (high-low if high!=low else .001)).clamp(0,1)
            base=100000.**(torch.arange(0,dim,2,device=ramp.device,dtype=torch.float32)/dim)
            extrap=1./base
            interp=1./(factor*base)
            freq=extrap*(1-ramp)+interp*ramp
        self.register_buffer("inv_freq",freq,persistent=False)

    @torch.no_grad()
    def forward(self,position_ids):
        angle=position_ids.to(device=self.inv_freq.device,dtype=torch.float32).unsqueeze(-1)*self.inv_freq
        return angle.cos()*self.mscale,angle.sin()*self.mscale


def apply(model,factor=4.):
    model.rotary_emb=YaRN(model.rotary_emb,factor)
    return model
