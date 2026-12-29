"""Per-layer, per-query-head additive scores in scaled-logit units."""
import torch
from torch import nn

PAIRS = dict(A=16, B=8, C=8, D=16, E=8, F=8, G=7, H=7, I=16)
W=512
THETA7=100000.**(-7/16)
OMEGA0=3.325/W
LAYERS=(1,2,3,5,6)
NAMES={'E':['log_slope_ratio'], 'F':['u','v'], 'G':['u','v'], 'H':['u','v','delta']}

def parameters_for(mode,device):
    if mode in NAMES:
        return nn.Parameter(torch.zeros(5,12,len(NAMES[mode]),device=device,dtype=torch.float32))
    return None

def tables(mode, params, slopes, length):
    # Same packed input shape, distance index and score_mod as the historical C.
    # The SWA mask makes only the first 513 distances active.
    d=torch.arange(length, device=slopes.device, dtype=torch.float32)
    if mode in ('A','B','C','D','I'):
        base=slopes if mode in ('C','D') else torch.zeros_like(slopes)
        return (-base[:,None]*d,)*5
    x=d[:W+1]
    if mode=='E':
        bias=-(slopes[None,:]*params[:,:,0].exp()).unsqueeze(-1)*x
    else:
        u,v=params[:,:,0:1],params[:,:,1:2]
        angle=THETA7*x if mode!='H' else (OMEGA0*params[:,:,2:3].exp())*x
        bias=u*(angle.cos()-1)+v*angle.sin()
    if length>W+1:
        bias=torch.nn.functional.pad(bias,(0,length-W-1))
    return bias.contiguous().unbind(0)
