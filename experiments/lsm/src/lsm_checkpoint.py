"""Atomic, shared-filesystem checkpoints for Assignment 3's ShardedMasterParams.

All ranks call both functions after a completed update. The portable FP32
weight file for each saved step is also the source of truth for the masters.
Only the latest committed step needs the per-rank optimizer/RNG files.
"""

from contextlib import contextmanager
import json
import os
from pathlib import Path
import random
import warnings

import torch
import torch.distributed as dist


CHECKPOINT_FORMAT = "assignment3-lsm-v2-01b-v1"


def _atomic(path, payload):
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with tmp.open("wb") as stream:
            if path.suffix == ".json":
                stream.write((json.dumps(payload, sort_keys=True) + "\n").encode())
            else:
                torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


@contextmanager
def collective_io(device):
    """A local I/O failure must not let other ranks publish or continue."""
    error = None
    try:
        yield
    except Exception as exc:
        error = exc
    if dist.is_initialized() and dist.get_world_size() > 1:
        failed = torch.tensor(int(error is not None), device=device)
        dist.all_reduce(failed, op=dist.ReduceOp.MAX)
        if failed.item() and error is None:
            raise RuntimeError("Checkpoint operation failed on another rank")
    if error is not None:
        raise error


def _layout(sharded, optimizers):
    # Optimizer.load_state_dict associates its integer keys by position.
    # Detect a changed parameter order even when the shapes still match.
    names = {p: name for name, p in sharded.model.named_parameters()}
    names.update({master: names[p] for p, master in sharded._local_main.items()})
    return [
        (
            type(opt).__name__,
            getattr(opt, "bf16_pe8", None),
            getattr(opt, "group_parameters", None),
            [[names[p] for p in group["params"]] for group in opt.param_groups],
        )
        for opt in optimizers
    ]


def _shard_path(folder, step, rank):
    return folder / f"resume_step{step:06d}_rank{rank:04d}.pt"


def _latest(folder, sharded, recipe):
    manifest = json.loads((folder / "latest.json").read_text())
    if (
        manifest.get("format") != CHECKPOINT_FORMAT
        or manifest.get("variant") != recipe["variant"]
        or manifest.get("world_size") != sharded.world_size
    ):
        raise ValueError("Checkpoint format, experiment or world_size mismatch")
    return int(manifest["step"])


@torch.no_grad()
def save_checkpoint(run_dir, sharded, optimizers, recipe, step, total_seconds):
    folder = Path(run_dir) / "checkpoints"
    rank = sharded.rank
    device = sharded.working_weight_buffer.device
    previous = None
    with collective_io(device):
        folder.mkdir(parents=True, exist_ok=True)
        if (folder / "latest.json").exists():
            previous = _latest(folder, sharded, recipe)
            if step <= previous:
                raise ValueError(f"Refusing to overwrite committed checkpoint {previous}")

    # This call gathers named FP32 views and must run on every rank.
    weights = sharded.model_state_dict()
    stamp = dict(
        format=CHECKPOINT_FORMAT, variant=recipe["variant"], world_size=sharded.world_size, step=int(step)
    )
    with collective_io(device):
        # Physical LM padding normally stays zero. Preserve it in the owner's
        # shard as well, so an exact restart never relies on this invariant.
        head = sharded.model.lm_head.weight
        main = sharded._local_main.get(head)
        tail = None if main is None else main[recipe["vocab_size"] :].cpu().clone()
        _atomic(
            _shard_path(folder, step, rank),
            dict(
                **stamp,
                rank=rank,
                layout=_layout(sharded, optimizers),
                tail=tail,
                optimizers=[o.state_dict() for o in optimizers],
                rng_cpu=torch.get_rng_state(),
                rng_python=random.getstate(),
                rng_cuda=torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
            ),
        )
        if rank == 0:
            weights["lm_head.weight"] = weights["lm_head.weight"][: recipe["vocab_size"]]
            # Clone views to exclude unused parts of the backing aligned shards.
            compact = {key: value.clone() for key, value in weights.items()}
            _atomic(
                folder / f"step{step:06d}.pt",
                dict(**stamp, model=compact, training=recipe, total_seconds=float(total_seconds)),
            )

    # latest.json is the commit point. Interrupted writes cannot supersede the
    # previous restart, even when a subset of the new shards reached disk.
    with collective_io(device):
        if rank == 0:
            _atomic(folder / "latest.json", stamp)
    if previous is not None:
        try:
            _shard_path(folder, previous, rank).unlink(missing_ok=True)
        except OSError as exc:
            warnings.warn(f"Committed step {step}, could not retire old optimizer shard: {exc}")


@torch.no_grad()
def resume_checkpoint(run_dir, sharded, optimizers, recipe):
    """Restore the latest committed update. Caller advances the deterministic sampler."""
    folder = Path(run_dir) / "checkpoints"
    rank = sharded.rank
    device = sharded.working_weight_buffer.device
    with collective_io(device):
        step = _latest(folder, sharded, recipe)
        state = torch.load(
            folder / f"step{step:06d}.pt", map_location="cpu", weights_only=True, mmap=True
        )
        local = torch.load(_shard_path(folder, step, rank), map_location="cpu", weights_only=True)
        if (
            any(
                obj.get("format") != CHECKPOINT_FORMAT
                or obj.get("step") != step
                or obj.get("world_size") != sharded.world_size
                or obj.get("variant") != recipe["variant"]
                for obj in (state, local)
            )
            or local["rank"] != rank
        ):
            raise ValueError("Inconsistent checkpoint generation or rank")
        if state["training"] != recipe:
            old = state["training"]
            keys = [k for k in old.keys() | recipe.keys() if old.get(k) != recipe.get(k)]
            raise ValueError(f"Cannot resume with changed recipe: {sorted(keys)}")
        if local["layout"] != _layout(sharded, optimizers) or len(local["optimizers"]) != len(optimizers):
            raise ValueError("Changed optimizer type, sharding, or parameter order")
        if (local["rng_cuda"] is not None) != (device.type == "cuda"):
            raise ValueError("Exact resume requires the original device type")

        weights = state["model"]
        sharded.model.load_state_dict(weights, strict=True)
        # Loading the BF16 working copy cannot restore the FP32 low bits.
        # Copy directly from the gathered FP32 checkpoint into the owner views.
        for name, p in sharded.model.named_parameters():
            master = sharded._local_main.get(p)
            if master is None:
                continue
            saved = weights[name]
            if saved.dtype != torch.float32:
                raise ValueError(f"Expected FP32 master weight for {name}")
            if name == "lm_head.weight" and master.shape != saved.shape:
                master[: len(saved)].copy_(saved)
                master[len(saved) :].copy_(local["tail"])
            else:
                master.copy_(saved)
        for opt, saved in zip(optimizers, local["optimizers"]):
            opt.load_state_dict(saved)
        sharded.clear_main_grads()
        random.setstate(local["rng_python"])
        torch.set_rng_state(local["rng_cpu"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(local["rng_cuda"], device)
    sharded.copy_to_model()
    return step, float(state["total_seconds"])
