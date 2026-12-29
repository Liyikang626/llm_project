"""0.8B original 32-coordinate RoPE plus fixed ALiBi on SWA layers."""

import argparse
import json
import math
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist

from cross_entropy_optimized import cross_entropy_sum
from data import iter_train_microbatches
from model_08b_optimized import ModelArgs, Transformer
from tracking import Tracker, checkpoint, recipe_metadata
CHECKPOINT_FORMAT = 'rope08-full-original-fixed-alibi-v1'
ROPE_DIMS = dict(baseline=32, fixed_alibi=32)
def model_args_08b(mode, *, dtype, pad_lm_head):
    return ModelArgs(32801,1536,4096,24,4,128,32,20,100000,
                     param_dtype=dtype,pad_lm_head=pad_lm_head,local_fixed_alibi=mode=='fixed_alibi')
from model_08b_optimized import USE_DEEP_GEMM, USE_FUSED_GATE_EPILOGUE
from optim import get_lr_linear_decay
from optim_optimized import GroupedAdamW, Muon
from sharded_optim_optimized import ShardedMasterParams
from val_data import validate
from window_bias import PAIRS, NAMES, LAYERS, THETA7, OMEGA0
from model_08b_optimized import _alibi_slopes


SEQ_LEN = 16_384
GLOBAL_BATCH = 64
MICROBATCH = 2
DATA_SEED = 42
PEAK_LR = 4e-3
MIN_LR = 3e-5
TIMING_WARMUP = 20
TIMING_STEPS = 50


@torch.no_grad()
def project_kerple_powers_(powers):
    # Project after AdamW. A power at 2 still receives the full inward gradient.
    powers.clamp_(min=torch.finfo(powers.dtype).tiny, max=2.0)


def configure_optimizers(model, head_dim, device):
    # 和原版 0.1B 完全相同的四组参数；FP32 主权重和优化器状态按 rank 分片。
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
    # Only the learned variant registers a Parameter here. The fixed variant
    # exposes the same four values as a non-trainable buffer.
    power = model.kerple_powers
    replicated = [power] if isinstance(power, torch.nn.Parameter) else []
    if model.bias_params is not None:
        replicated.append(model.bias_params)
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


def train(opts, device):
    rank, world = dist.get_rank(), dist.get_world_size()
    # data.py 每轮每卡产出两个大小为 2 的 microbatch，分别含数学、代码。
    # 8 卡时每步正好消耗这两个。较少 GPU 时增加累积次数以保持全局 32 条。
    if GLOBAL_BATCH % (2 * MICROBATCH * world):
        raise ValueError("Use 1, 2, 4 or 8 GPU processes for global batch 32.")
    accumulation = GLOBAL_BATCH // (MICROBATCH * world)
    torch.manual_seed(opts.seed)
    if USE_DEEP_GEMM and torch.cuda.get_device_capability(device) == (9, 0):
        import deep_gemm
        deep_gemm.use_deterministic_algorithms(True)
    args = model_args_08b(opts.rope, dtype=torch.bfloat16, pad_lm_head=True)
    with torch.device(device):
        model = Transformer(args)
    sharded, optimizers = configure_optimizers(model, args.head_dim, device)
    # 即使短测也使用正式预算生成抽样顺序。改变 random.sample 的数量会改变抽样。
    train_iter = iter_train_microbatches(opts.data_root, SEQ_LEN, opts.steps * accumulation // 2,
                                         rank, world, seed=DATA_SEED)
    warmup = (opts.steps + 9) // 10
    run_steps = TIMING_WARMUP + TIMING_STEPS if opts.speed_test else opts.steps
    name = f"rope_0.8b_{opts.rope}_seed{opts.seed}_{opts.steps}steps"
    if opts.smoke_steps:
        # Preserve the full run's sampler and LR schedule above; only shorten execution.
        run_steps = opts.smoke_steps
        name += f"_smoke{run_steps}"
        tracked_q = model.layers[0].attn.q_proj.weight
        initial_q = tracked_q.detach().clone()
    recipe = {"rope_mode": opts.rope, "rope_dim": args.rope_dim, "rope_theta": args.rope_theta,
              "seed": opts.seed, "data_seed": DATA_SEED, "seq_len": SEQ_LEN,
              "global_batch": GLOBAL_BATCH, "world_size": world, "microbatch": MICROBATCH,
              "grad_accum": accumulation, "steps": opts.steps, "warmup": warmup,
              "peak_lr": PEAK_LR, "min_lr": MIN_LR}
    if args.kerple_initial_powers is not None:
        recipe.update(kerple_head_ids=list(args.alibi_head_ids),
                      kerple_initial_powers=list(args.kerple_initial_powers),
                      kerple_learnable=args.kerple_learnable)
    elif args.use_alibi:
        head_ids = args.alibi_head_ids if args.alibi_head_ids is not None else range(args.num_attention_heads)
        recipe["alibi_decaying_head_ids"] = list(head_ids)
    if args.rope_local_only:
        recipe["rope_local_only"] = True
    local_layers = [i+1 for i in range(args.n_layers) if (i+1)%4]
    recipe.update(rope_dim_by_layer=[args.rope_dim]*args.n_layers, frequency_denominator=args.rope_dim,
                  local_active_pairs=[[i,i+args.rope_dim//2] for i in range(args.rope_dim//2)],
                  swa_window=512,local_layers=local_layers,
                  alibi_layers=local_layers if args.local_fixed_alibi else [],
                  initial_slopes=_alibi_slopes(args.num_attention_heads,device).tolist(),
                  bias_parameters=[],bias_units="scaled attention logits",
                  kernel="packed FlexAttention Triton SWA, FlashAttention3 global",
                  model=dict(vocab_size=32801,embed_dim=1536,inter_dim=4096,
                             num_attention_heads=24,num_key_value_heads=4,head_dim=128,n_layers=20),
                  **recipe_metadata(opts, args))
    out = opts.output_dir
    if rank == 0:
        out.mkdir(parents=True,exist_ok=True)
        print(f"{name} | {recipe}",flush=True)
        (out/"recipe.json").write_text(json.dumps(recipe,indent=2))
        metric_file=(out/"train.jsonl").open("x",buffering=1)
        tracked_q=model.layers[0].attn.q_proj.weight
        initial_q=tracked_q.detach().clone()

    tracker = Tracker(out, recipe, rank, enabled=not (opts.smoke_steps or opts.speed_test))
    total_seconds = 0.0
    for step in range(1, run_steps + 1):
        sharded.train()
        torch.cuda.synchronize(device)
        dist.barrier()
        start = time.perf_counter()
        if opts.speed_test and step == TIMING_WARMUP + 1:
            window_start = start
        sharded.clear_main_grads()
        loss_sum = torch.zeros((), device=device)
        valid = torch.zeros((), dtype=torch.long, device=device)
        for _ in range(accumulation):
            inputs, targets = next(train_iter)
            inputs["input_ids"] = inputs["input_ids"].to(device)
            inputs["cu_seqlens"] = inputs["cu_seqlens"].to(device)
            targets = targets.to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = sharded(**inputs)
                loss = cross_entropy_sum(logits, targets, fused=True)
            sharded.backward(loss)
            valid += (targets != -100).sum()
            loss_sum += loss.detach()
            del logits, loss
        dist.all_reduce(loss_sum)
        dist.all_reduce(valid)
        norm = sharded.reduce_and_clip_grads(valid, max_norm=1.0)
        lr = get_lr_linear_decay(step, PEAK_LR, MIN_LR, warmup, opts.steps)
        for optimizer in optimizers:
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.step()
        if args.kerple_learnable:
            project_kerple_powers_(model.kerple_powers)
        sharded.copy_to_model()
        torch.cuda.synchronize(device)
        dist.barrier()
        end = time.perf_counter()
        step_seconds = end - start
        total_seconds += step_seconds

        if opts.speed_test:
            continue
        metrics = {}
        if step % 200 == 0 or step == opts.steps:
            val_loss = validate(sharded, opts.data_root, SEQ_LEN, rank, world, device,
                                loss_sum_fn=cross_entropy_sum)
            metrics["val/loss"] = val_loss.item()
            if rank == 0 and args.kerple_learnable:
                # One transfer for all four shared exponents, at each validation.
                powers = model.kerple_powers.detach().tolist()
                metrics.update({f"kerple/p_head_{h}": p for h, p in zip(args.alibi_head_ids, powers)})
                print(f"[kerple] step={step} powers={dict(zip(args.alibi_head_ids, powers))}", flush=True)
        if rank == 0:
            metrics.update({"train/loss": (loss_sum / valid).item(), "train/lr": lr,
                            "train/grad_norm_before_clip": norm.item(),
                            "train/total_input_tokens": step * GLOBAL_BATCH * SEQ_LEN,
                            "train/step_seconds": step_seconds, "train/total_seconds": total_seconds})
            metrics["step"]=step
            if step in (1,2,3) or "val/loss" in metrics:
                metrics["peak_allocated_GiB"]=torch.cuda.max_memory_allocated(device)/2**30
                if model.bias_params is not None:
                    raw = model.bias_params.detach()
                    assert model.bias_params.grad is not None
                    mx=raw.abs().amax(dim=(0,1)).tolist()
                    if step==2 and not all(x>0 and math.isfinite(x) for x in mx):
                        raise RuntimeError(f"no bias update: {mx}")
                    metrics["bias_max_abs"]=mx
                    with (out/"bias.jsonl").open("a") as bf:
                        bf.write(json.dumps(dict(step=step,params=raw.tolist()),allow_nan=False)+"\n")
            metric_file.write(json.dumps(metrics,allow_nan=False)+"\n")
            metrics["train/tokens_per_second"] = GLOBAL_BATCH * SEQ_LEN / step_seconds
            tracker.log(metrics, step)
            if step==1 and torch.equal(tracked_q.detach(), initial_q):
                raise RuntimeError("Step 1 failed to update Q")
            if step<=3 or step % 50==0 or "val/loss" in metrics:
                print(json.dumps(metrics),flush=True)
        if not opts.smoke_steps and not opts.speed_test and step % 1000 == 0:
            checkpoint(sharded, optimizers, out, step, recipe, rank, total_seconds)
        if opts.smoke_steps:
            # Every rank sees the same reduced loss and norm; fail the Slurm dependency on NaNs.
            loss_value = (loss_sum / valid).item()
            norm_value = norm.item()
            if not (math.isfinite(loss_value) and math.isfinite(norm_value)):
                raise FloatingPointError(f"Smoke step {step}: loss={loss_value}, grad_norm={norm_value}")
            if rank == 0:
                print(f"[smoke] step={step} loss={loss_value:.5f} grad_norm={norm_value:.5f}", flush=True)

    if opts.smoke_steps:
        if torch.equal(tracked_q.detach(), initial_q):
            raise RuntimeError("Smoke run completed without changing the first layer's Q projection.")
        if rank == 0:
            metric_file.close()
            print("[smoke] Q projection updated; checks passed", flush=True)
        return

    if opts.speed_test:
        seconds = torch.tensor(end - window_start, device=device, dtype=torch.float64)
        dist.all_reduce(seconds, op=dist.ReduceOp.MAX)
        if rank == 0:
            per_step = seconds.item() / TIMING_STEPS
            print(f"[speed] mode={opts.rope} steps=21-70 seconds/step={per_step:.4f} "
                  f"tokens/s={GLOBAL_BATCH * SEQ_LEN / per_step:,.0f}", flush=True)
        return

    checkpoint(sharded, optimizers, out, run_steps, recipe, rank, total_seconds)

    # 所有 rank 参与汇总。各位置编码的权重形状相同，checkpoint 需保存所选模式。
    weights = sharded.model_state_dict()
    if rank == 0:
        weights["lm_head.weight"] = weights["lm_head.weight"][:args.vocab_size]
        out = opts.output_dir
        out.mkdir(parents=True, exist_ok=True)
        job_id = os.environ.get("SLURM_JOB_ID") or str(os.getpid())
        path = out / "final.pt"
        # 分片收集得到的权重是大 buffer 的视图；逐参数复制，只写入真实词表和模型权重。
        compact = {key: value.clone() for key, value in weights.items()}
        temporary = path.with_suffix(".tmp")
        torch.save({"format": CHECKPOINT_FORMAT, "model": compact,
                    "rope_mode": opts.rope, "training": recipe}, temporary)
        temporary.replace(path)
        metric_file.close()
        print(f"最终 checkpoint 已保存到 {path}", flush=True)
    tracker.finish()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rope", "--position-encoding", choices=tuple(ROPE_DIMS), required=True,
                        help="Use the selected positional encoding for training and validation.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=15260,
                        help="Train a complete run with this budget and 10%% LR warmup.")
    short_run = parser.add_mutually_exclusive_group()
    short_run.add_argument("--speed-test", action="store_true",
                        help="Warm up for 20 steps, measure 50 steps, then exit.")
    short_run.add_argument("--smoke-steps", type=int, default=0,
                           help="Run a few optimizer updates under the full recipe and check their results.")
    parser.add_argument("--data-root", default="/cfs/datasets/course-llm-pretrain")
    parser.add_argument("--output-dir", type=Path,
                        default=Path(__file__).resolve().parent.parent / "runs")
    opts = parser.parse_args()
    if opts.steps < 2 or (opts.speed_test and opts.steps < TIMING_WARMUP + TIMING_STEPS):
        parser.error("--steps must be at least 2 (at least 70 for --speed-test)")
    if not 0 <= opts.smoke_steps <= opts.steps:
        parser.error("--smoke-steps must be between 0 and --steps")
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    try:
        train(opts, device)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
