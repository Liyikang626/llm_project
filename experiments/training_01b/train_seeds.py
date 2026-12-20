"""Replay the independent initialization arm through step 2000 of the 3815-step recipe."""

import argparse
import json
import math
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from train_01b_optimized import (
    Transformer,
    model_args_01b,
    configure_optimizers,
    save_checkpoint,
    validate,
    get_lr_linear_decay,
    iter_train_microbatches,
    cross_entropy_sum,
    USE_DEEP_GEMM,
    GLOBAL_BATCH,
    SEQ_LEN,
    PEAK_LR,
    MIN_LR,
    MICROBATCH,
    DATA_SEED,
)

STEPS = (0, 1, 5, 10, 25, 50, 100, 150, 200, 250, 300, 400, 500, 750, 1000, 1500, 2000)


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
    args = model_args_01b(opts.rope, dtype=torch.bfloat16, pad_lm_head=True)
    with torch.device(device):
        model = Transformer(args)
    sharded, optimizers = configure_optimizers(model, args.head_dim, device)
    if (opts.steps, world, opts.rope) != (3815, 4, "partial"):
        raise ValueError(
            "The archived schedule requires 3815 planned steps, four GPUs and partial RoPE."
        )
    if rank == 0:
        opts.output_dir.mkdir(parents=True, exist_ok=False)
    dist.barrier()
    # 即使短测也使用正式预算生成抽样顺序。改变 random.sample 的数量会改变抽样。
    train_iter = iter_train_microbatches(
        opts.data_root, SEQ_LEN, opts.steps * accumulation // 2, rank, world, seed=DATA_SEED
    )
    warmup = (opts.steps + 9) // 10
    run_steps = STEPS[-1]
    name = f"rope_0.1b_{opts.rope}_seed{opts.seed}_{opts.steps}steps"
    recipe = {
        "rope_mode": opts.rope,
        "rope_dim": args.rope_dim,
        "rope_theta": args.rope_theta,
        "seed": opts.seed,
        "data_seed": DATA_SEED,
        "seq_len": SEQ_LEN,
        "global_batch": GLOBAL_BATCH,
        "world_size": world,
        "microbatch": MICROBATCH,
        "grad_accum": accumulation,
        "steps": opts.steps,
        "warmup": warmup,
        "peak_lr": PEAK_LR,
        "min_lr": MIN_LR,
        "stop_step": run_steps,
        "ensemble": {"seed": opts.seed, "family": "global"},
    }
    if rank == 0:
        print(f"{name} | {recipe}", flush=True)

    checkpoint_steps = set(opts.checkpoint_steps)
    if checkpoint_steps:
        save_checkpoint(sharded, args, opts, recipe, name, 0)
    if opts.init_only:
        return
    total_seconds = 0.0
    for step in range(1, run_steps + 1):
        sharded.train()
        torch.cuda.synchronize(device)
        dist.barrier()
        start = time.perf_counter()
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
        sharded.copy_to_model()
        torch.cuda.synchronize(device)
        dist.barrier()
        end = time.perf_counter()
        step_seconds = end - start
        total_seconds += step_seconds

        metrics = {}
        if step % 200 == 0 or step == opts.steps:
            val_loss = validate(
                sharded, opts.data_root, SEQ_LEN, rank, world, device, loss_sum_fn=cross_entropy_sum
            )
            metrics["val/loss"] = val_loss.item()
        if rank == 0:
            metrics.update(
                {
                    "train/loss": (loss_sum / valid).item(),
                    "train/lr": lr,
                    "train/grad_norm_before_clip": norm.item(),
                    "train/total_input_tokens": step * GLOBAL_BATCH * SEQ_LEN,
                    "train/step_seconds": step_seconds,
                    "train/total_seconds": total_seconds,
                }
            )
            if not all(math.isfinite(x) for x in metrics.values()):
                raise FloatingPointError(metrics)
            with (opts.output_dir / "metrics.jsonl").open("a") as log:
                print(json.dumps(dict(step=step, **metrics), allow_nan=False), file=log)
            if step in STEPS or step % 200 == 0:
                print(step, metrics, flush=True)
        if step in checkpoint_steps and step < run_steps:
            save_checkpoint(sharded, args, opts, recipe, name, step)
    save_checkpoint(sharded, args, opts, recipe, name, run_steps)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--init-only",
        action="store_true",
        help="Only write the step-zero model for the optimizer sweep.",
    )
    opts = parser.parse_args()
    opts.rope = "partial"
    opts.steps = 3815
    opts.checkpoint_steps = STEPS
    opts.checkpoint_every = 0
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    try:
        train(opts, device)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
