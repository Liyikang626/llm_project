"""Reproduce the four-microbatch comparison using one local B08 checkpoint.
No optimizer step is taken. The benchmark never modifies the checkpoint.
"""
import argparse
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path

base=Path(__file__).resolve().parent/'continuation'
sys.path.insert(0,str(base/'train'))
import torch
import deep_gemm
from train_b08 import configure_optimizers, make_recipe, model_args_b08, Transformer
from resume_b08 import _signature, _part, _digest
import model_08b_optimized, linear_reduce
from kerple_packed import packed_power_attention
from cross_entropy_optimized import cross_entropy_sum
from data import iter_train_microbatches

device=torch.device('cuda')
torch.manual_seed(315)
torch.backends.cuda.matmul.allow_tf32=False
torch.set_num_threads(1)

def errors(xs,ys):
    return [float((x.float()-y.float()).norm()/y.float().norm().clamp_min(1e-9)) for x,y in zip(xs,ys)]


@torch.no_grad()
def load_model(root,meta):
    assert meta['recipe']==_signature(make_recipe()) and meta['world']==8
    with torch.device(device):
        model=Transformer(model_args_b08(dtype=torch.bfloat16,pad_lm_head=True))
    named=dict(model.named_parameters())
    model.train()
    seen=set()
    for rank,part in enumerate(meta['parts']):
        path=_part(root/'resume',meta['slot'],rank)
        with path.open('rb') as f:
            assert _digest(f)==part['sha256']
            f.seek(0)
            state=torch.load(f,map_location='cpu',weights_only=True)
        assert state['rank']==rank and state['step']==meta['step'] and state['recipe']==meta['recipe']
        assert len(state['optimizers'])==2 and all(opt['state'] for opt in state['optimizers'])
        if rank==0:
            model.bias_params.copy_(state['bias'])
        assert torch.equal(model.bias_params.cpu(),state['bias'])
        for name,shape,offset in state['layout'][0]:
            assert name not in seen and named[name].shape==shape
            seen.add(name)
            p=named[name]
            p.copy_(state['main'][offset:offset+p.numel()].view_as(p))
        del state
    assert set(named)==seen|{'bias_params'}
    print('reloaded',len(named),'weight tensors from 8 verified shards at',meta['step'])
    return model

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True,help="B08 directory containing resume/latest.json and all eight shards")
    parser.add_argument('--data-root',type=Path,required=True)
    args=parser.parse_args()
    root=args.run
    assert Path(model_08b_optimized.__file__).resolve().parent==base/'train'
    assert __debug__
    deep_gemm.use_deterministic_algorithms(True)
    meta=json.loads((root/'resume/latest.json').read_text())
    model=load_model(root,meta)
    sharded,_=configure_optimizers(model,128,device)
    batches=iter_train_microbatches(args.data_root,16384,30520,0,8,
                                     seed=42,start_round=meta['step']*2)
    data=[]
    for _ in range(4):
        inputs,targets=next(batches)
        for k in ('input_ids','cu_seqlens'): inputs[k]=inputs[k].cuda()
        data.append((inputs,targets.cuda()))
    fast=linear_reduce.linear_reduce
    def count(*args):
        nonlocal count_fast
        count_fast+=1
        return fast(*args)
    linear_reduce.linear_reduce=count
    # Select the original implementation in this diagnostic process only.
    def reference(q,k,v,mask,table,docs):
        return packed_power_attention(q,k,v,mask,table)
    count_fast=0
    def run(mode,batches):
        nonlocal count_fast
        count_fast=0
        linear_reduce.linear_reduce=count if mode=='fast' else reference
        torch.cuda.synchronize()
        start=time.perf_counter()
        sharded.train()
        sharded.clear_main_grads()
        losses=[]
        for inputs,targets in batches:
            with torch.autocast('cuda',dtype=torch.bfloat16):
                logits=sharded(**inputs)
                loss=cross_entropy_sum(logits,targets,fused=True)
            sharded.backward(loss)
            losses.append(loss.detach()/(targets!=-100).sum())
            del loss,logits
        torch.cuda.synchronize()
        elapsed=time.perf_counter()-start
        assert count_fast==(15*len(batches) if mode=='fast' else 0)
        eta_grad=model.bias_params.grad.detach().clone()
        assert eta_grad.count_nonzero()==360 and torch.isfinite(eta_grad).all()
        q0=sharded._targets[model.layers[0].attn.q_proj.weight].view.detach().clone()
        assert q0.count_nonzero()>0 and torch.isfinite(q0).all()
        print(mode,len(batches),elapsed,[float(x) for x in losses],count_fast)
        return elapsed,torch.stack(losses),eta_grad,q0
    for mode in ('orig','fast'):
        run(mode,data[:1])
    ref=run('orig',data)
    old=run('orig',data)
    obs=[run('fast',data) for _ in range(3)]
    times=[t[0] for t in obs]
    checks=[dict(rel=errors(x[2:],ref[2:]),max_loss_gap=float((x[1]-ref[1]).abs().max())) for x in obs]
    report=dict(step=meta['step'],training_sha256=hashlib.sha256((base/'training.sha256').read_bytes()).hexdigest(),
                base_s=[ref[0],old[0]],fast_s=times,ratio=statistics.mean([ref[0],old[0]])/statistics.median(times),
                loss_by_microbatch=ref[1].tolist(),checks=checks,control_rel=errors(old[2:],ref[2:]),
                max_GB=torch.cuda.max_memory_allocated()/1e9)
    print('4x full model integration',report)
    assert all(x['max_loss_gap']<.00002 and x['rel'][0]<.005 and x['rel'][1]<.01 for x in checks)
    assert report['ratio']>1.5
    print(json.dumps(report,indent=2,allow_nan=False))
    print('PASS integrated training code')
if __name__=='__main__':
    main()
