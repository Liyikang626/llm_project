"""Read-only CPU rehearsal of the actual eight-rank B08 resume routine."""
import json, sys, hashlib, time, os
from pathlib import Path
import torch
import torch.distributed as dist
sys.path.insert(0,str((Path(__file__).resolve().parent/'continuation'/'train').resolve()))
from train_b08 import (make_recipe, Transformer, model_args_b08, configure_optimizers,
                       PEAK_LR, MIN_LR, WARMUP, STEPS, get_lr_linear_decay)
from resume_b08 import load_state
from data import iter_train_microbatches


def rehearsal(run, step):
    assert step >= 2000 and step%2000==0 and step < STEPS
    dist.init_process_group('gloo')
    rank=dist.get_rank()
    world=dist.get_world_size()
    assert world==8 and not torch.cuda.is_available()
    recipe=make_recipe()
    assert recipe==json.loads((run/'recipe.json').read_text())
    meta=(run/'resume/latest.json').read_bytes()
    assert json.loads(meta)['step']==step
    torch.manual_seed(42)
    args=model_args_b08(dtype=torch.bfloat16,pad_lm_head=True)
    model=Transformer(args)
    params,opts=configure_optimizers(model,args.head_dim,torch.device('cpu'))
    start,secs=load_state(run/'resume',params,opts,recipe)
    assert start==step and secs==json.loads(meta)['seconds']
    assert all(p.isfinite().all().item() for p in params.main_weights)
    assert all(torch.equal(p,fp.bfloat16()) for p,fp in params._local_main.items())
    assert model.bias_params.shape==(15,24,1) and model.bias_params.isfinite().all()
    expected=next(json.loads(line)['params'] for line in (run/'bias.jsonl').read_text().splitlines()
                  if json.loads(line)['step']==step)
    assert torch.equal(model.bias_params,torch.tensor(expected))
    lr=get_lr_linear_decay(step,PEAK_LR,MIN_LR,WARMUP,STEPS)
    nxt=get_lr_linear_decay(step+1,PEAK_LR,MIN_LR,WARMUP,STEPS)
    for i,opt in enumerate(opts):
        for group in opt.param_groups:
            assert abs(lr-group['lr'])<1e-12
            for p in group['params']:
                state=opt.state[p]
                keys=('momentum_buffer',) if i==0 else ('exp_avg','exp_avg_sq')
                assert all(state[k].shape==p.shape and state[k].isfinite().all() for k in keys)
                if i==1: assert int(state['step'])==step
    sampler=iter_train_microbatches('/cfs/datasets/course-llm-pretrain',16384,2*STEPS,rank,world,
                                     seed=42,start_round=2*start)
    sha=hashlib.sha256()
    for _ in range(4):
        x,y=next(sampler)
        for v in (x['input_ids'],x['cu_seqlens'],y):
            sha.update(v.contiguous().numpy().tobytes())
    summaries=[None]*world
    dist.all_gather_object(summaries,dict(rank=rank,samples_sha256=sha.hexdigest(),
                                         muon=len(opts[0].state),adamw=len(opts[1].state)))
    assert len({v['samples_sha256'] for v in summaries})==world
    assert (run/'resume/latest.json').read_bytes()==meta
    if rank==0:
        result=dict(step=start,next_step=start+1,lr=lr,next_lr=nxt,
                    manifest_sha256=hashlib.sha256(meta).hexdigest(),ranks=summaries,
                    job=os.environ['SLURM_JOB_ID'],completed=time.time())
        print('PASS actual CPU load_state, 8 BF16 replicas and FP32 weights, Muon/AdamW, data, LR',result)
        Path('restore-'+str(step)+'-'+result['job']+'.json').write_text(json.dumps(result,indent=2))
    dist.destroy_process_group()

if __name__=='__main__':
    assert __debug__
    torch.set_num_threads(1)
    rehearsal(Path(sys.argv[1]),int(sys.argv[2]))
