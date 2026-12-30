"""One B08 run on the Assignment 3 Task 4 schedule."""
import argparse
import random
import time
import json
import math
import os
import hashlib
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist

from model_b08 import model_args_b08, Transformer, CHECKPOINT_FORMAT
from model_08b_optimized import _alibi_slopes, USE_FUSED_GATE_EPILOGUE, USE_DEEP_GEMM
from window_bias import LAYERS
from cross_entropy_optimized import cross_entropy_sum
from data import iter_train_microbatches
from optim import get_lr_linear_decay
from optim_optimized import GroupedAdamW, Muon
from sharded_optim_optimized import ShardedMasterParams
from val_data import validate
from resume_b08 import save_state, load_state

SEQ_LEN, GLOBAL_BATCH, MICROBATCH, ACCUM = 16384, 64, 2, 4
STEPS, WARMUP, PEAK_LR, MIN_LR = 15260, 1526, 0.004, 0.00003
SEED = DATA_SEED = 42

def configure_optimizers(model, head_dim, device):
    # 和原版 0.8B 完全相同的四组参数；FP32 主权重和优化器状态按 rank 分片。
    head_matrices, whole_matrices = [], []
    no_decay = [model.embed.weight, model.norm.weight]
    for block in model.layers:
        attn, mlp = block.attn, block.mlp
        head_matrices.extend((attn.q_proj.weight, attn.k_proj.weight, attn.v_proj.weight))
        whole_matrices.extend((attn.o_proj.weight, attn.g_proj.weight,
                               mlp.gate_proj.weight, mlp.up_proj.weight, mlp.down_proj.weight))
        no_decay.extend((attn.q_norm.weight, attn.k_norm.weight,
                         block.attn_norm.weight, block.mlp_norm.weight))
    head_dims = dict.fromkeys(head_matrices, head_dim)
    head_dims.update(dict.fromkeys(whole_matrices, None))
    assert model.bias_params.dtype == torch.float32 and model.bias_params.shape == (15, 24, 1)
    replicated = [model.bias_params]
    sharded = ShardedMasterParams(model, muon_head_dims=head_dims, replicated_fp32=replicated)
    if USE_FUSED_GATE_EPILOGUE and device.type == "cuda" and torch.cuda.get_device_capability(device) == (9, 0):
        sharded.enable_direct_wgrad(block.attn.o_proj for block in model.layers)
    muon = Muon([
        {"params": sharded.local_main_weights(head_matrices), "head_dim": head_dim},
        {"params": sharded.local_main_weights(whole_matrices)},
    ], lr=PEAK_LR, momentum=0.95, weight_decay=0.1, variant="moonlight-pe8",
       group_parameters=True, bf16_pe8=True)
    adamw = GroupedAdamW([
        {"params": sharded.local_main_weights(no_decay) + replicated, "weight_decay": 0.0},
        {"params": sharded.local_main_weights([model.lm_head.weight]), "weight_decay": 0.1},
    ], lr=PEAK_LR, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1)
    return sharded, (muon, adamw)


def make_recipe():
    return dict(rope_mode="B08", model="0.8B", seed=SEED, data_seed=DATA_SEED,
        seq_len=SEQ_LEN, steps=STEPS, warmup=WARMUP, peak_lr=PEAK_LR, min_lr=MIN_LR,
        global_batch=GLOBAL_BATCH, world_size=8, microbatch=MICROBATCH, grad_accum=ACCUM,
        n_layers=20, num_attention_heads=24, num_key_value_heads=4, head_dim=128,
        embed_dim=1536, inter_dim=4096, vocab_size=32801,
        rope_dim=32, frequency_denominator=32, rope_theta=100000, swa_window=512,
        local_layers=list(LAYERS), alibi_layers=list(LAYERS),
        local_active_pairs=[[i,i+16] for i in range(8)],
        rope_dim_by_layer=[16 if i in LAYERS else 32 for i in range(1,21)],
        initial_slopes=_alibi_slopes(24,torch.device("cpu")).tolist(),
        bias_parameters=["log_slope_ratio"], bias_init=0.0, bias_optimizer="AdamW zero decay",
        bias_units="logits after qk/sqrt(128)", bias_shape=[15,24,1],
        kernel="packed FlexAttention Triton local, FA3 global",
        adamw_betas=[0.9,0.95], adamw_eps=1e-8, weight_decay=0.1,
        muon="moonlight-pe8", momentum=0.95, clip=1.0, mixed_precision="BF16 FP32 masters",
        validation_every=200, data_format="course-llm-pretrain", eod_id=32770,
        total_input_tokens=STEPS*GLOBAL_BATCH*SEQ_LEN)

def open_log(path, start):
    if not start:
        return path.open("x", buffering=1)
    # Archive a preemption's uncommitted tail before redoing those steps.
    lines = path.read_bytes().splitlines(keepends=True)
    valid = [b for b in lines if b.endswith(b"\n") and json.loads(b)["step"] <= start]
    if path.name == "train.jsonl":
        assert [json.loads(b)["step"] for b in valid] == list(range(1,start+1))
    if len(valid) != len(lines):
        path.with_suffix(".tail-"+os.environ["SLURM_JOB_ID"]).write_bytes(b"".join(lines[len(valid):]))
        temp = path.with_suffix(".new")
        temp.write_bytes(b"".join(valid))
        temp.replace(path)
    return path.open("a",buffering=1)

def write_json(f,row):
    f.write(json.dumps(row,allow_nan=False)+"\n")

def train(opts,device):
    rank,world = dist.get_rank(),dist.get_world_size()
    if world != 8 or int(os.environ["LOCAL_WORLD_SIZE"]) != 8 or "H100" not in torch.cuda.get_device_name(device):
        raise RuntimeError("B08 expects 8 H100 GPUs on one node")
    assert ACCUM*MICROBATCH*world == GLOBAL_BATCH
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    if USE_DEEP_GEMM:
        import deep_gemm
        deep_gemm.use_deterministic_algorithms(True)
    recipe = make_recipe()
    args = model_args_b08(dtype=torch.bfloat16,pad_lm_head=True)
    with torch.device(device):
        model = Transformer(args)
    sharded,optimizers = configure_optimizers(model,args.head_dim,device)
    out = opts.output_dir
    out.mkdir(parents=True,exist_ok=True)
    root = out/"resume"
    start,total_seconds = load_state(root,sharded,optimizers,recipe)
    # Refuse to start a new experiment when the snapshot is missing.
    assert 4000 <= start < STEPS
    receipt = json.loads((out/"recovery-check.json").read_text())
    if start == 4000:
        assert receipt["step"] == start and receipt["next_step"] == start+1
        assert hashlib.sha256((root/"latest.json").read_bytes()).hexdigest() == receipt["manifest_sha256"]
        digest = hashlib.sha256()
        check = iter_train_microbatches(opts.data_root, SEQ_LEN, 2*STEPS, rank, world,
                                        seed=DATA_SEED, start_round=2*start)
        for _ in range(ACCUM):
            xx,yy=next(check)
            for z in (xx["input_ids"], xx["cu_seqlens"], yy):
                digest.update(z.contiguous().numpy().tobytes())
        assert digest.hexdigest() == receipt["ranks"][rank]["samples_sha256"]
        assert abs(get_lr_linear_decay(start+1,PEAK_LR,MIN_LR,WARMUP,STEPS)-receipt["next_lr"]) < 1.e-12
    stop_at = int(os.environ.get("B08_STOP_AT","0"))
    job = os.environ.get("SLURM_JOB_ID","local")
    # Two sampler rounds per update. Always draw the full order before skipping.
    batches = iter_train_microbatches(opts.data_root,SEQ_LEN,2*STEPS,rank,world,
                                      seed=DATA_SEED,start_round=2*start)
    if rank==0:
        print(f"Starting B08 {job} from step {start}",recipe,flush=True)
        config = out/"recipe.json"
        if start:
            assert json.loads(config.read_text()) == recipe
        else:
            config.write_text(json.dumps(recipe,indent=2))
            # Same named tensors can be compared across machines, independent of RoPE tables.
            hashes = {n:hashlib.sha256(t.detach().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()
                      for n,t in model.named_parameters()}
            (out/"init_sha256.json").write_text(json.dumps(hashes,indent=2,sort_keys=True))
        metrics_file=open_log(out/"train.jsonl",start)
        bias_file=open_log(out/"bias.jsonl",start)
        tracked=model.layers[0].attn.q_proj.weight
        before=tracked.detach().clone()
        env=dict(job=job,local_backward="linear_reduce_v1",torch=str(torch.__version__),gpu=torch.cuda.get_device_name(device),
                 cuda=torch.version.cuda,start_step=start,host=os.uname().nodename,
                 code_sha256=hashlib.sha256(Path("training.sha256").read_bytes()).hexdigest())
        (out/f"environment-{job}.json").write_text(json.dumps(env,indent=2))
    times=[]
    start_slopes = _alibi_slopes(24,device)
    for step in range(start+1,STEPS+1):
        sharded.train()
        torch.cuda.synchronize(device)
        dist.barrier()
        t0=time.perf_counter()
        sharded.clear_main_grads()
        loss_sum=torch.zeros((),device=device)
        valid=torch.zeros((),device=device,dtype=torch.long)
        for _ in range(ACCUM):
            inputs,targets=next(batches)
            inputs["input_ids"]=inputs["input_ids"].to(device)
            inputs["cu_seqlens"]=inputs["cu_seqlens"].to(device)
            targets=targets.to(device)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                logits=sharded(**inputs)
                loss=cross_entropy_sum(logits,targets,fused=True)
            sharded.backward(loss)
            loss_sum+=loss.detach()
            valid+=(targets!=-100).sum()
            del logits,loss
        dist.all_reduce(loss_sum)
        dist.all_reduce(valid)
        norm=sharded.reduce_and_clip_grads(valid,max_norm=1.0)
        lr=get_lr_linear_decay(step,PEAK_LR,MIN_LR,WARMUP,STEPS)
        for opt in optimizers:
            for group in opt.param_groups:
                group["lr"]=lr
            opt.step()
        sharded.copy_to_model()
        torch.cuda.synchronize(device)
        dist.barrier()
        elapsed=time.perf_counter()-t0
        total_seconds+=elapsed
        if 21<=step-start<=70:
            times.append(elapsed)
        log={"step":step,"train/loss":(loss_sum/valid).item(),"train/lr":lr,
             "train/grad_norm_before_clip":norm.item(),"train/total_input_tokens":step*GLOBAL_BATCH*SEQ_LEN,
             "train/step_seconds":elapsed,"train/total_seconds":total_seconds,"job":job}
        if not math.isfinite(log["train/loss"]+log["train/grad_norm_before_clip"]):
            raise FloatingPointError(str(log))
        log["local_backward"]="linear_reduce_v1"
        if step-start==70:
            log["speed_21_70_s_per_step"]=sum(times)/len(times)
        do_val=step%200==0 or step==STEPS
        if do_val:
            tv=time.perf_counter()
            log["val/loss"]=validate(sharded,opts.data_root,SEQ_LEN,rank,world,device,
                                      loss_sum_fn=cross_entropy_sum).item()
            log["val/seconds"]=time.perf_counter()-tv
        if step in (1,2,3) or do_val or step==start+1:
            eta=model.bias_params.detach()
            assert model.bias_params.grad is not None and torch.isfinite(eta).all()
            other=eta.clone()
            dist.broadcast(other,src=0)
            assert torch.equal(other,eta) and eta.abs().max().item()>0
            log.update(peak_allocated_GiB=torch.cuda.max_memory_allocated(device)/2**30,
                       slope_grad_norm=model.bias_params.grad.norm().item(),bias_max_abs=eta.abs().max().item())
            if rank==0:
                write_json(bias_file,dict(step=step,params=eta.tolist(),
                                          slopes=(start_slopes*eta[:,:,0].exp()).tolist()))
                if step==start+1 and torch.equal(tracked.detach(),before):
                    raise RuntimeError("Q failed to update")
        if rank==0:
            write_json(metrics_file,log)
            if step<=start+3 or step==start+70 or step%50==0 or do_val:
                print(json.dumps(log),flush=True)
        if step<STEPS and step%10==0:
            stopping=torch.tensor(int(stop_at>0 and time.time()>=stop_at),device=device)
            dist.broadcast(stopping,src=0)
            if step%2000==0 or stopping.item():
                save_state(root,step,total_seconds,sharded,optimizers,recipe)
                if rank==0:
                    print(f"Committed resume state at step {step}",flush=True)
            if stopping.item():
                if rank==0:
                    (out/f"continue-{job}").write_text(str(step))
                    metrics_file.close()
                    bias_file.close()
                dist.barrier()
                return
    weights=sharded.model_state_dict()
    if rank==0:
        weights["lm_head.weight"]=weights["lm_head.weight"][:args.vocab_size]
        compact={k:v.clone() for k,v in weights.items()}
        tmp=out/"final.tmp"
        torch.save(dict(format=CHECKPOINT_FORMAT,model=compact,rope_mode="B08",training=recipe),tmp)
        tmp.replace(out/"final.pt")
        metrics_file.close()
        bias_file.close()
        print("B08 final checkpoint saved",flush=True)
    dist.barrier()

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root",default="/cfs/datasets/course-llm-pretrain")
    parser.add_argument("--output-dir",type=Path,required=True)
    opts=parser.parse_args()
    device=torch.device("cuda",int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl",device_id=device)
    try:
        train(opts,device)
    finally:
        dist.destroy_process_group()
