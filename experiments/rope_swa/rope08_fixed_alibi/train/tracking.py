"""Record provenance and durable rank-local optimizer checkpoints."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

import torch
import torch.distributed as dist


def atomic(path, value, save):
    temp = path.with_suffix(path.suffix+".tmp")
    save(value, temp)
    temp.replace(path)


def recipe_metadata(opts, args):
    root = Path(__file__).resolve().parents[4]
    commit = subprocess.check_output(["git","-C",str(root),"rev-parse","HEAD"],text=True).strip()
    base = "https://github.com/Liyikang626/llm_project/blob/"+commit
    return dict(git_commit=commit,code=base+"/experiments/rope_swa/rope08_fixed_alibi/train/train.py",
                launch_script=base+"/experiments/rope_swa/rope08_fixed_alibi/launch.sbatch",
                job_id=os.environ.get("SLURM_JOB_ID"),command=os.environ.get("LAUNCH_COMMAND"),
                initial_weights="random initialization, torch.manual_seed(seed), BF16 working weights",
                precision="BF16 forward/backward and PE8, sharded FP32 master and optimizer states",
                data_root=opts.data_root,data_split="official train / validation, same packed EOD masking",
                data_seed=42,mix={"climbmix":2,"megamath-web-pro":1,"swallowcode-v2":1},
                tokenizer="course-qwen-tokenizer, u16 pretokenized, vocab=32801, EOD=32770",
                optimizer=dict(muon="headwise QKV Moonlight PE8, momentum .95, weight decay .1",
                               adamw="betas (.9,.95), eps 1e-8, embedding/norm no decay"),
                schedule="linear warmup then linear decay, identical LR for Muon and AdamW",
                gpu=torch.cuda.get_device_name(),training_tokens=opts.steps*64*16384,
                source_recipe="0.1B D / 192264, adapted to original 0.8B shapes and 16B budget")


def checkpoint(sharded, optimizers, directory, step, recipe, rank, elapsed):
    directory.mkdir(parents=True,exist_ok=True)
    packet=dict(step=step,recipe=recipe,world_size=dist.get_world_size(),
                optimizers=[o.state_dict() for o in optimizers],
                master_buffer=sharded._main_buffer.detach().cpu(),
                rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),elapsed=elapsed)
    atomic(directory/f"latest-rank{rank}.pt",packet,torch.save)
    dist.barrier()
    # Rank shards preserve every FP32 main parameter and optimizer state.
    # Named model weights are also retained for ordinary evaluation tools.
    weights=sharded.model_state_dict()
    if rank==0:
        weights={k:v.clone() for k,v in weights.items()}
        weights["lm_head.weight"]=weights["lm_head.weight"][:32801].clone()
        atomic(directory/"latest.pt",dict(format="rope08-full-original-fixed-alibi-v1",
               step=step,recipe=recipe,model=weights),torch.save)
        atomic(directory/"checkpoint.json",dict(step=step,shards=8,elapsed=elapsed),
               lambda x,p:p.write_text(json.dumps(x)))
    dist.barrier()


class Tracker:
    def __init__(self,directory,recipe,rank,enabled):
        self.directory,self.enabled=directory,enabled and rank==0
        self.start=time.monotonic()
        self.failed=False
        if not self.enabled:return
        import swanlab
        self.sw=swanlab
        self.run=swanlab.init(workspace="liyikang24",project="llm_from_scratch",
            name="rope08-original-fixed-alibi-seed42-"+os.environ.get("SLURM_JOB_ID","local"),
            mode="online",config=recipe,log_dir=str(directory/"swanlog"))
        (directory/"swanlab.json").write_text(json.dumps(dict(url=str(getattr(self.run,"url",None)))))

    def log(self,metrics,step):
        if self.enabled:
            self.sw.log({k:v for k,v in metrics.items() if k!="step"},step=step)

    def finish(self):
        if self.enabled:
            self.sw.log({"final/status":"completed","final/steps":15260,
                         "final/tokens":15260*64*16384,"final/wall_seconds":time.monotonic()-self.start})
            self.sw.finish()
