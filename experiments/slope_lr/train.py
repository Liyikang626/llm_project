"""Paired schedule comparison with the original 0.1B Muon + AdamW recipe."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import torch
import torch.distributed as dist

from schedules import CONFIG, Schedule

BASE = Path(__file__).resolve().parents[1] / "training_01b"
sys.path.insert(0, str(BASE / "src"))
from train_01b_optimized import (
    DATA_SEED, GLOBAL_BATCH, MICROBATCH, MIN_LR, PEAK_LR, SEQ_LEN, USE_DEEP_GEMM,
    Transformer, configure_optimizers, cross_entropy_sum, iter_train_microbatches,
    model_args_01b, save_checkpoint, validate,
)

SEED, STEPS, WARMUP, PRE_COOL = 42, 3815, 382, 3433
EVAL = {0, WARMUP, PRE_COOL, STEPS, *range(200, STEPS, 200)}
FINGERPRINTS = json.loads((BASE / "fingerprints.json").read_text())
INIT_SHA = FINGERPRINTS["initial"][str(SEED)]


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def initialize(path, device, rank, world):
    torch.manual_seed(SEED)
    if USE_DEEP_GEMM and torch.cuda.get_device_capability(device) == (9, 0):
        import deep_gemm

        deep_gemm.use_deterministic_algorithms(True)
    ck = torch.load(path, mmap=True, weights_only=True, map_location="cpu")
    info = ck["training"]
    require(ck["step"] == 0 and info["seed"] == SEED and info["world_size"] == world
            and info["peak_lr"] == PEAK_LR and info["data_seed"] == DATA_SEED,
            "Unexpected initialization recipe")
    args = model_args_01b("partial", dtype=torch.bfloat16, pad_lm_head=True)
    with torch.device(device):
        model = Transformer(args)
    model.load_state_dict(ck["model"], strict=True)
    net, optimizers = configure_optimizers(model, args.head_dim, device)
    owned = [(k, net.main_weight(p)) for k, p in model.named_parameters()
             if net.owner_of(p) == rank]
    sizes = torch.tensor([len(owned), sum(ck["model"][k].numel() for k, _ in owned)],
                         device=device)
    dist.all_reduce(sizes)
    require(len(owned) == len(net.main_weights) and sizes.tolist() == [75, 104657664],
            "Parameter partition mismatch")
    # Load the FP32 masters explicitly to retain any low bits lost in BF16.
    with torch.no_grad():
        for k, p in owned:
            source = ck["model"][k]
            p[:source.shape[0]].copy_(source)
            if k == "lm_head.weight":
                p[args.vocab_size:].zero_()
        net.copy_to_model()
    state = net.model_state_dict()
    if rank == 0:
        state["lm_head.weight"] = state["lm_head.weight"][:args.vocab_size]
        sha = hashlib.sha256()
        for key in sorted(state):
            require(torch.equal(state[key], ck["model"][key]), f"Initialization mismatch {key}")
            sha.update(state[key].contiguous().view(torch.uint8).numpy().tobytes())
        require(sha.hexdigest() == INIT_SHA, "Unexpected initial parameter digest")
        print("INITIAL_CHECK_OK", INIT_SHA, flush=True)
    dist.barrier()
    return args, net, optimizers


def run(opts, device):
    rank, world = dist.get_rank(), dist.get_world_size()
    require((world, GLOBAL_BATCH, MICROBATCH, DATA_SEED, SEQ_LEN, PEAK_LR, MIN_LR)
            == (4, 32, 2, 42, 16384, 0.01, 3e-5), "Unexpected training recipe")
    schedule = Schedule(opts.arm, target=opts.target)
    out = opts.output_dir
    if rank == 0:
        out.mkdir(parents=True, exist_ok=False)
    dist.barrier()
    job = os.environ.get("SLURM_JOB_ID", "local")
    recipe = dict(
        arm=opts.arm, target=opts.target, schedule=CONFIG, job=job, seed=SEED,
        initial_sha256=INIT_SHA, data_seed=DATA_SEED, steps=STEPS, warmup=WARMUP,
        pre_cooldown_step=PRE_COOL, peak_lr=PEAK_LR, min_lr=MIN_LR, eval_steps=sorted(EVAL),
        rope_mode="partial", rope_dim=32, rope_theta=100000, world_size=world,
        seq_len=SEQ_LEN, global_batch=GLOBAL_BATCH, microbatch=MICROBATCH, grad_accum=4,
        optimizer="Muon moonlight-pe8 + AdamW", muon_momentum=0.95, betas=[0.9, 0.95],
        eps=1e-8, clip=1.0, weight_decay="0.1 internal matrices and lm_head, 0 otherwise",
        precision="BF16, FP32 master weights and optimizer states",
    )
    if rank == 0:
        (out / "recipe.json").write_text(json.dumps(recipe, indent=2, allow_nan=False))
    args, net, optimizers = initialize(opts.initial, device, rank, world)
    batches = iter_train_microbatches(opts.data_root, SEQ_LEN, STEPS * 2, rank, world,
                                      seed=DATA_SEED)
    stream = hashlib.sha256()
    valid_total = 0
    train_sec = 0.0
    best_val, best_step = math.inf, None
    started = time.perf_counter()
    for step in range(STEPS + 1):
        metrics = {"step": step}
        if step:
            net.train()
            torch.cuda.synchronize(device)
            dist.barrier()
            tic = time.perf_counter()
            net.clear_main_grads()
            count = torch.zeros((), dtype=torch.long, device=device)
            loss_sum = torch.zeros((), device=device)
            probe = hashlib.sha256() if step in (1, WARMUP + 1) else None
            for _ in range(4):
                x, y = next(batches)
                for tensor in (x["input_ids"], y):
                    raw = tensor.numpy().tobytes()
                    stream.update(raw)
                    if probe is not None:
                        probe.update(raw)
                x["input_ids"] = x["input_ids"].to(device)
                x["cu_seqlens"] = x["cu_seqlens"].to(device)
                y = y.to(device)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = net(**x)
                    loss = cross_entropy_sum(logits, y, fused=True)
                net.backward(loss)
                count += y.ne(-100).sum()
                loss_sum += loss.detach()
                del logits, loss
            if probe is not None:
                require(probe.hexdigest() == FINGERPRINTS["batches"][str(step)][rank],
                        f"Batch mismatch at step {step}, rank {rank}")
            dist.all_reduce(loss_sum)
            dist.all_reduce(count)
            norm = float(net.reduce_and_clip_grads(count, max_norm=1.0))
            loss_value = float(loss_sum / count)
            lr = schedule.lr
            require(all(map(math.isfinite, (loss_value, norm, lr))) and lr > 0,
                    f"Invalid training metrics at step {step}: {loss_value=} {norm=} {lr=}")
            for optimizer in optimizers:
                for group in optimizer.param_groups:
                    group["lr"] = lr
                optimizer.step()
            net.copy_to_model()
            # Only future updates see the current global, valid-token-averaged loss.
            metrics.update(schedule.observe(loss_value))
            if step == PRE_COOL:
                pre_cooldown_lr = lr
            torch.cuda.synchronize(device)
            dist.barrier()
            seconds = time.perf_counter() - tic
            train_sec += seconds
            valid_total += int(count)
            metrics.update({
                "train/lr": lr, "train/loss": loss_value, "train/grad_norm_before_clip": norm,
                "train/step_seconds": seconds, "train/total_seconds": train_sec,
                "train/tokens_per_second": GLOBAL_BATCH * SEQ_LEN / seconds,
                "train/total_input_tokens": step * GLOBAL_BATCH * SEQ_LEN,
                "train/total_valid_tokens": valid_total,
            })
        if step in EVAL:
            val = float(validate(net, opts.data_root, SEQ_LEN, rank, world, device,
                                 loss_sum_fn=cross_entropy_sum))
            require(math.isfinite(val), f"Nonfinite validation loss at step {step}")
            if val < best_val:
                best_val, best_step = val, step
            metrics["val/loss"] = val
        if rank == 0:
            line = json.dumps(metrics, allow_nan=False)
            with (out / "metrics.jsonl").open("a") as log:
                print(line, file=log)
            if step in EVAL or step % 100 == 0 or step == 1:
                print(line, flush=True)

    require(stream.hexdigest() == FINGERPRINTS["full"][rank], f"Data mismatch on rank {rank}")
    require(math.isclose(lr, MIN_LR), "Final learning rate mismatch")
    dist.barrier()
    save_checkpoint(net, args, opts, recipe, f"slope_{opts.arm}", STEPS)
    dist.barrier()
    if rank == 0:
        result = dict(
            arm=opts.arm, job=job, steps=STEPS, pre_cooldown_lr=pre_cooldown_lr, final_lr=lr,
            final_val_loss=val, best_val_loss=best_val, best_step=best_step,
            total_input_tokens=STEPS * GLOBAL_BATCH * SEQ_LEN, total_valid_tokens=valid_total,
            train_seconds=train_sec, elapsed_seconds=time.perf_counter() - started,
            initial_sha256=INIT_SHA, batch_checks_passed=True, full_data_verified=True,
        )
        tmp = out / "complete.tmp"
        tmp.write_text(json.dumps(result, indent=2, allow_nan=False))
        tmp.replace(out / "complete.json")
        print("DONE", result, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=list("ABCDE"), required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--initial", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--target", type=float)
    opts = parser.parse_args()
    if (opts.arm == "E") != (opts.target is not None):
        parser.error("--target is required for E and forbidden for A–D")
    opts.rope, opts.steps = "partial", STEPS
    opts.checkpoint_steps, opts.checkpoint_every = [STEPS], 0
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    try:
        run(opts, device)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
