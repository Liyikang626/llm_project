"""Assignment 3 B with MatrixMuonH + AdamW. Keeps the original B probes and checkpoint layout."""

import argparse
import json
import math
import os
import random
import time
import zlib
from pathlib import Path
import sys

import numpy as np
import torch
import torch.distributed as dist

# The original entry point and val_data use sibling imports.
if __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_01b_optimized import (
    SEQ_LEN,
    GLOBAL_BATCH,
    MICROBATCH,
    DATA_SEED,
    PEAK_LR,
    MIN_LR,
    USE_DEEP_GEMM,
    USE_FUSED_GATE_EPILOGUE,
    get_lr_linear_decay,
    cross_entropy_sum,
    iter_train_microbatches,
    validate,
    GroupedAdamW,
    ShardedMasterParams,
)
from val_data import iter_val_microbatches
from muonh_optim import build_muonh
from lsm_model import VARIANTS, PhaseModel, phase_args
from lsm_checkpoint import resume_checkpoint, save_checkpoint, collective_io
from lsm_probes import run_probes


def configure(model, h, device):
    assert model.variant == "B"
    heads, whole = [], []
    no_decay = [model.embed.weight, model.norm.weight]
    for block in model.layers:
        a, m = block.attn, block.mlp
        heads.extend((a.q_proj.weight, a.k_proj.weight, a.v_proj.weight))
        whole.extend(
            (a.o_proj.weight, a.g_proj.weight, m.gate_proj.weight, m.up_proj.weight, m.down_proj.weight)
        )
        no_decay.extend((a.q_norm.weight, a.k_norm.weight, block.attn_norm.weight, block.mlp_norm.weight))
    if len(heads) != 18 or len(whole) != 30:
        raise ValueError("Expected exactly 48 MuonH matrices")
    weights = heads + whole + no_decay + [model.lm_head.weight]
    if len(set(weights)) != len(weights) or set(weights) != set(model.parameters()):
        raise RuntimeError("Optimizer parameter groups are not an exact partition")
    dims = dict.fromkeys(heads, h)
    dims.update(dict.fromkeys(whole, None))
    sh = ShardedMasterParams(model, muon_head_dims=dims)
    if (
        USE_FUSED_GATE_EPILOGUE
        and device.type == "cuda"
        and torch.cuda.get_device_capability(device) == (9, 0)
    ):
        sh.enable_direct_wgrad(b.attn.o_proj for b in model.layers)
    mu = build_muonh(sh, heads, whole, h, PEAK_LR)
    adam = GroupedAdamW(
        [
            {"params": sh.local_main_weights(no_decay), "weight_decay": 0.0},
            {"params": sh.local_main_weights([model.lm_head.weight]), "weight_decay": 0.1},
        ],
        lr=PEAK_LR,
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=0.1,
    )
    return sh, (mu, adam)


def sync():
    if dist.is_initialized():
        dist.barrier()


def fixture(root, length, steps):
    """Deterministic, visibly synthetic uint16 fixture for the ORIGINAL data.py."""
    rng = np.random.default_rng(127)
    files = []
    for name, n in [("climbmix", 128), ("megamath-web-pro", 64), ("swallowcode-v2", 64)]:
        files.append((root / name / "train" / "part-00000.bin", 4 * steps * length + 1))
        files.append((root / "val" / f"{name}.bin", n * (length + 1)))
    for path, count in files:
        array = rng.integers(0, 136, count, dtype=np.uint16)
        array[length // 2 :: (length + 1) * 3] = 32770
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            if path.read_bytes() != array.astype("<u2").tobytes():
                raise ValueError(f"Unexpected fixture at {path}")
        else:
            tmp = path.with_name(f".{path.name}.{os.getpid()}")
            array.astype("<u2").tofile(tmp)
            os.replace(tmp, path)


def adapt(batch, tiny):
    inputs, labels = batch
    if tiny:
        # Preserve EOD boundaries and labels computed by Assignment 3.
        inputs["input_ids"] = inputs["input_ids"].masked_fill(inputs["input_ids"] == 32770, 136)
        labels = labels.masked_fill(labels == 32770, 136)
    return inputs, labels


def to_device(inputs, device):
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in inputs.items()}


def fixed_probes(root, length, pairs, rank, world, tiny):
    # iter_val_microbatches yields 64,32,32 pairs. The global row set is
    # invariant to world size, with within-source swaps between real rows.
    pick = []
    for i in range(pairs // 4):
        pick.extend((2 * i, 64 + i, 2 * i + 1, 96 + i))
    selected = set(pick[rank::world])
    return [
        adapt(batch, tiny)
        for i, batch in enumerate(iter_val_microbatches(root, length, 0, 1))
        if i in selected
    ]


@torch.no_grad()
def tiny_validation(net, batches, device):
    net.eval()
    accum = torch.zeros(2, device=device, dtype=torch.float64)
    for x, y in batches:
        logits = net(**to_device(x, device))
        accum[0] += cross_entropy_sum(logits.float(), y.to(device))
        accum[1] += (y != -100).sum()
    if dist.is_initialized():
        dist.all_reduce(accum)
    net.train()
    return float(accum[0] / accum[1])


def write_log(path, step, metrics, logger):
    with path.open("a", encoding="utf8") as file:
        file.write(json.dumps({"step": step, **metrics}, allow_nan=False) + "\n")
    if logger is not None:
        logger.log(metrics, step=step)
    if "probe/loss" in metrics or step % 10 == 0 or step == 1:
        summary = " ".join(
            f"{k}={v:.6g}"
            for k, v in metrics.items()
            if k
            in (
                "train/loss",
                "train/lr",
                "train/tokens_per_s",
                "val/loss",
                "probe/loss",
                "icl/L500-L50",
                "coupling/interaction",
                "event/mean",
            )
        )
        print(f"[{path.parent.name}] step={step} {summary}", flush=True)


def restore_log(path, step):
    rows = []
    for line in path.read_text().splitlines():
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            break
        if item["step"] > step:
            break
        rows.append(item)
    if [x["step"] for x in rows] != list(range(step + 1)):
        raise ValueError("Missing or out-of-order metrics before the committed checkpoint")
    tmp = path.with_suffix(".pending")
    tmp.write_text("".join(json.dumps(x, allow_nan=False) + "\n" for x in rows))
    tmp.replace(path)
    return rows[-1]["train/cumulative_valid"]


def train(opts, device):
    rank, world = (dist.get_rank(), dist.get_world_size()) if dist.is_initialized() else (0, 1)
    lead = rank == 0
    length, global_batch = (opts.tiny_length, 8) if opts.tiny else (SEQ_LEN, GLOBAL_BATCH)
    if global_batch % (2 * MICROBATCH * world):
        raise ValueError("Use 1/2/4/8 ranks for production or 1/2 ranks for --tiny")
    accum = global_batch // (MICROBATCH * world)
    warmup = (opts.steps + 9) // 10
    run = opts.output_dir.resolve() / opts.variant
    root = opts.data_root.expanduser().resolve()
    if opts.tiny:
        root = run.parent / f"_synthetic_{length}_{opts.steps}"
        with collective_io(device):
            if lead:
                fixture(root, length, opts.steps)
    if not (root / "val" / "climbmix.bin").exists():
        raise FileNotFoundError(f"Expected Assignment 3 validation files under {root}/val")
    torch.manual_seed(opts.seed)
    random.seed(opts.seed)
    if device.type == "cuda" and USE_DEEP_GEMM and torch.cuda.get_device_capability(device) == (9, 0):
        import deep_gemm

        deep_gemm.use_deterministic_algorithms(True)
    args = phase_args(tiny=opts.tiny, pad=True)
    with torch.device(device):
        model = PhaseModel(args, opts.variant)
    if not opts.tiny and model.logical_parameters != 104657664:
        raise ValueError("Unexpected parameter budget")
    recipe = dict(
        variant=opts.variant,
        name="spread-muonh",
        tiny=opts.tiny,
        vocab_size=args.vocab_size,
        logical_parameters=model.logical_parameters,
        physical_parameters=sum(p.numel() for p in model.parameters()),
        rope_theta=args.rope_theta,
        rope_dim=args.rope_dim,
        seq_len=length,
        global_batch=global_batch,
        micro_batch=MICROBATCH,
        grad_accum=accum,
        world_size=world,
        data_root=str(root),
        seed=opts.seed,
        data_seed=DATA_SEED,
        steps=opts.steps,
        warmup=warmup,
        peak_lr=PEAK_LR,
        min_lr=MIN_LR,
        grad_clip=1.0,
        optimizer="MatrixMuonH moonlight-pe8 + GroupedAdamW",
        muonh_weight_decay=0.0,
        muonh_radius="initial-full-fp32-matrix",
        muonh_momentum=0.95,
        muonh_matrices=48,
        weight_decay=0.1,
        precision="bf16-fp32master",
        probe_pairs=opts.probe_pairs,
        every=opts.every,
        device=device.type,
        version=1,
    )
    recipe_path = run / "recipe.json"
    log = run / "metrics.jsonl"
    with collective_io(device):
        if lead:
            if opts.resume:
                if json.loads(recipe_path.read_text()) != recipe:
                    raise ValueError("Resume must use the original recipe and world size")
            else:
                # Do not overwrite existing metrics or checkpoints.
                run.mkdir(parents=True, exist_ok=False)
                recipe_path.write_text(json.dumps(recipe, indent=2) + "\n")
            print(f"{run} | {recipe}", flush=True)
    net, optimizers = configure(model, args.head_dim, device)
    start_step, total_seconds, cumulative = 0, 0.0, 0
    if opts.resume:
        start_step, total_seconds = resume_checkpoint(run, net, optimizers, recipe)
        with collective_io(device):
            if lead:
                cumulative = restore_log(log, start_step)
    limit = opts.stop_after or opts.steps
    if limit < start_step:
        raise ValueError("Requested stopping point is behind the committed checkpoint")
    if limit == start_step:
        return
    # Preserve the sampling budget when stopping early or restarting.
    train_iter = iter_train_microbatches(
        root, length, opts.steps * accum // 2, rank, world, seed=DATA_SEED
    )
    for _ in range(start_step * accum):
        next(train_iter)
    probes = fixed_probes(root, length, opts.probe_pairs, rank, world, opts.tiny)

    def measure():
        # ICL covers every eligible validation row, even with a small
        # intervention subset. Tiny fixtures use just their fixed subset.
        icl = None if opts.tiny else iter_val_microbatches(root, length, rank, world)
        result = run_probes(net, opts.variant, probes, device, icl_batches=icl)
        if "probe/loss" not in result:
            raise FloatingPointError("Empty or nonfinite reference probe")
        return result

    logger = None
    if lead and opts.swanlab:
        import swanlab

        logger = swanlab
        logger.init(
            project="assignment-3",
            experiment_name=f"lsm_muonh_{opts.variant}_seed{opts.seed}_{opts.steps}",
            config=recipe,
        )
    if start_step == 0:
        metrics = measure()
        if lead:
            write_log(
                log, 0, {"train/total_input_tokens": 0, "train/cumulative_valid": 0, **metrics}, logger
            )
    for step in range(start_step + 1, limit + 1):
        net.train()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        sync()
        t0 = time.perf_counter()
        net.clear_main_grads()
        total_loss = torch.zeros((), device=device)
        valid = torch.zeros((), dtype=torch.long, device=device)
        signature = 0
        for _ in range(accum):
            x, y = adapt(next(train_iter), opts.tiny)
            signature = zlib.crc32(x["input_ids"].numpy().tobytes(), signature)
            labels = y.to(device)
            with torch.autocast(
                device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
            ):
                logits = net(**to_device(x, device))
                loss = cross_entropy_sum(logits if logits.is_cuda else logits.float(), labels, fused=True)
            net.backward(loss)
            total_loss += loss.detach()
            valid += (labels != -100).sum()
            del logits, loss
        fingerprint = torch.tensor(signature * (rank + 1), device=device, dtype=torch.long)
        if world > 1:
            for tensor in (total_loss, valid, fingerprint):
                dist.all_reduce(tensor)
        if not valid.item() or not torch.isfinite(total_loss).item():
            raise FloatingPointError(f"Invalid loss or zero valid targets at {step}")
        norm = net.reduce_and_clip_grads(valid, max_norm=1.0)
        if not torch.isfinite(norm).item():
            raise FloatingPointError(f"Nonfinite gradient norm at {step}")
        lr = get_lr_linear_decay(step, PEAK_LR, MIN_LR, warmup, opts.steps)
        for opt in optimizers:
            for group in opt.param_groups:
                group["lr"] = lr
            opt.step()
        net.copy_to_model()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        sync()
        seconds = time.perf_counter() - t0
        total_seconds += seconds
        cumulative += valid.item()
        metrics = {
            "train/loss": float(total_loss / valid),
            "train/lr": lr,
            "train/grad_norm_before_clip": norm.item(),
            "train/valid_tokens": valid.item(),
            "train/cumulative_valid": cumulative,
            "train/batch_crc": fingerprint.item(),
            "train/total_input_tokens": step * global_batch * length,
            "train/step_seconds": seconds,
            "train/total_seconds": total_seconds,
            "train/tokens_per_s": global_batch * length / seconds,
        }
        scheduled = step % opts.every == 0 or step == opts.steps
        if scheduled:
            # Measure radii on each owning FP32 master shard, then reduce the max and count.
            errors = [(p.detach().norm() / state["radius"] - 1).abs()
                      for p, state in optimizers[0].state.items()]
            maxerr = torch.stack(errors).max() if errors else torch.zeros((), device=device)
            count = torch.tensor(len(errors), dtype=torch.long, device=device)
            if world > 1:
                dist.all_reduce(maxerr, op=dist.ReduceOp.MAX)
                dist.all_reduce(count)
            if count.item() != 48 or not torch.isfinite(maxerr) or maxerr.item() > 1e-4:
                raise RuntimeError(f"Invalid MuonH projection count={count.item()}, drift={maxerr.item()}")
            metrics["muonh/max_radius_drift"] = maxerr.item()
            metrics["muonh/matrices"] = count.item()
            val = (
                tiny_validation(net, probes, device)
                if opts.tiny
                else validate(
                    net, root, length, rank, world, device, loss_sum_fn=cross_entropy_sum
                ).item()
            )
            if not math.isfinite(val):
                raise FloatingPointError("Nonfinite validation loss")
            metrics["val/loss"] = val
            metrics.update(measure())
        if lead:
            write_log(log, step, metrics, logger)
        if scheduled or step == limit:
            save_checkpoint(run, net, optimizers, recipe, step, total_seconds)
    if logger is not None:
        logger.finish()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variant", default="B", choices=("B",))
    p.add_argument("--steps", type=int, help="default 3815, 3 for --tiny")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--every", type=int, help="checkpoint, validation and probes, default 50")
    p.add_argument("--probe-pairs", type=int, help="global pairs, multiple of 4, default 8")
    p.add_argument("--data-root", type=Path, default=Path("/cfs/datasets/course-llm-pretrain"))
    p.add_argument("--output-dir", type=Path, default=Path("runs/b_muonh_3815"))
    p.add_argument("--tiny", action="store_true", help="CPU synthetic integration test, no external data")
    p.add_argument("--tiny-length", type=int, default=64)
    p.add_argument("--resume", action="store_true", help="continue from the last committed step")
    p.add_argument(
        "--stop-after", "--smoke-steps", type=int, help="absolute early stop, preserve full schedule"
    )
    p.add_argument("--swanlab", action="store_true", help="opt in to additional SwanLab logging")
    opts = p.parse_args()
    if opts.steps is None:
        opts.steps = 3 if opts.tiny else 3815
    if opts.every is None:
        opts.every = 1 if opts.tiny else 50
    if opts.probe_pairs is None:
        opts.probe_pairs = 4 if opts.tiny else 8
    if opts.steps < 2 or opts.every < 1 or opts.tiny_length < 2:
        p.error("steps and tiny-length >= 2, every >= 1")
    if opts.stop_after is not None and not 1 <= opts.stop_after <= opts.steps:
        p.error("--stop-after must fall in the requested training schedule")
    if not 4 <= opts.probe_pairs <= 128 or opts.probe_pairs % 4:
        p.error("--probe-pairs must be a multiple of 4 from 4 through 128")
    if opts.tiny:
        device = torch.device("cpu")
        torch.set_num_threads(1)
        if int(os.getenv("WORLD_SIZE", "1")) > 1:
            dist.init_process_group("gloo")
    else:
        if not torch.cuda.is_available():
            p.error("Use the Assignment 3 CUDA/FA3 environment with torchrun, or --tiny for a CPU check")
        device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        torch.cuda.set_device(device)
        dist.init_process_group("nccl", device_id=device)
    try:
        train(opts, device)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
