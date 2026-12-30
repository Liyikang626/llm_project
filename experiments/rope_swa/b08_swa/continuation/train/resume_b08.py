"""Restart B08 at a completed optimizer step, with the same recipe and rank layout.

All ranks call these functions together. The run owns one shared directory.
Only latest.json commits a generation. A failed write to the other slot leaves
the previous generation readable. The caller restores the data iterator.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import random
import warnings

import numpy as np
import torch
import torch.distributed as dist


_FORMAT = "b08-sharded-v1"


def _part(root, slot, rank):
    return root / f"b08-slot{slot}-rank{rank:02d}.pt"


def _sync_directory(root):
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _run(sharded, fn, *, leader=False):
    """Coordinate local I/O failures before any subsequent GPU collectives."""
    try:
        item = (None, fn() if not leader or sharded.rank == 0 else None)
    except Exception as exc:
        item = (f"rank {sharded.rank}: {type(exc).__name__}: {exc}", None)
    if sharded.world_size > 1:
        results = [None] * sharded.world_size
        dist.all_gather_object(results, item)
    else:
        results = [item]
    errors = [err for err, _ in results if err]
    if errors:
        raise RuntimeError("B08 resume: " + " | ".join(errors))
    return results[0][1] if leader else [value for _, value in results]


def _signature(recipe):
    encoded = json.dumps(recipe, sort_keys=True, allow_nan=False, default=str).encode()
    return hashlib.sha256(encoded).hexdigest()


def _current(root, sharded, signature):
    path = root / "latest.json"
    try:
        metadata = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    if (metadata["format"] != _FORMAT or metadata["world"] != sharded.world_size
            or metadata["recipe"] != signature or metadata["slot"] not in (0, 1)
            or len(metadata["parts"]) != sharded.world_size
            or metadata["step"] < 0 or not math.isfinite(metadata["seconds"])):
        raise ValueError("incompatible recipe, rank count or manifest")
    return metadata


def _layout(sharded, optimizers):
    # Optimizer.load_state_dict remaps by position, even for same-shaped weights.
    # Verify ownership, offsets, group order and non-state_dict Muon flags first.
    names = {p: n for n, p in sharded.model.named_parameters()}
    local = {main: names[p] for p, main in sharded._local_main.items()}
    local[sharded.model.bias_params] = "bias_params"
    weights = [(names[p], tuple(p.shape), sharded._offsets[p])
               for p in sharded._local_main]
    groups = [(type(opt).__name__, getattr(opt, "group_parameters", None),
               getattr(opt, "bf16_pe8", None),
               [[local[p] for p in g["params"]] for g in opt.param_groups])
              for opt in optimizers]
    return weights, groups


def _rng(device):
    # Convert NumPy's array to plain values to keep weights_only=True viable.
    kind, keys, idx, cached, value = np.random.get_state()
    return (random.getstate(), (kind, keys.tolist(), idx, cached, value),
            torch.get_rng_state(), torch.cuda.get_rng_state(device) if device.type == "cuda" else None)


def _restore_rng(state, device):
    py, (kind, keys, idx, cached, value), cpu, gpu = state
    random.setstate(py)
    np.random.set_state((kind, np.asarray(keys, dtype=np.uint32), idx, cached, value))
    torch.set_rng_state(cpu)
    if device.type == "cuda":
        torch.cuda.set_rng_state(gpu, device)


def _digest(stream):
    stream.seek(0)
    digest = hashlib.sha256()
    for buf in iter(lambda: stream.read(4 << 20), b""):
        digest.update(buf)
    return digest.hexdigest()


@torch.no_grad()
def save_state(root, step, seconds, sharded, optimizers, recipe):
    root = Path(root)
    signature = _signature(recipe)
    rank, world = sharded.rank, sharded.world_size

    def prepare():
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        prev = _current(root, sharded, signature)
        if step < 0 or (prev and step < prev["step"]) or not math.isfinite(seconds):
            raise ValueError("invalid or regressing training progress")
        return prev

    prev = _run(sharded, prepare, leader=True)
    slot = 1 - prev["slot"] if prev else 0

    def write_part():
        main, bias = sharded._main_buffer, sharded.model.bias_params
        if main.dtype != torch.float32 or bias.dtype != torch.float32:
            raise ValueError("expected FP32 master weights and FP32 slopes")
        state = dict(format=_FORMAT, step=int(step), rank=rank, world=world,
                     recipe=signature, layout=_layout(sharded, optimizers),
                     main=main.detach(), bias=bias.detach(), rng=_rng(main.device),
                     optimizers=[opt.state_dict() for opt in optimizers])
        # Only the INACTIVE slot can be overwritten, including after a failed save.
        path = _part(root, slot, rank)
        with path.open("w+b") as f:
            torch.save(state, f)
            f.flush()
            os.fsync(f.fileno())
            size = f.tell()
            checksum = _digest(f)
        return dict(size=size, sha256=checksum, step=int(step), recipe=signature)

    parts = _run(sharded, write_part)

    def commit():
        for r, item in enumerate(parts):
            if (item["step"] != step or item["recipe"] != signature
                    or _part(root, slot, r).stat().st_size != item["size"]):
                raise ValueError(f"inconsistent rank {r} shard")
        meta = dict(format=_FORMAT, world=world, recipe=signature, slot=slot,
                    step=int(step), seconds=float(seconds), parts=parts)
        tmp = root / ".b08-latest.tmp"
        with tmp.open("w", encoding="utf-8") as f:
            json.dump(meta, f, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        _sync_directory(root)
        tmp.replace(root / "latest.json")
        _sync_directory(root)
        if prev:
            for r in range(world):
                try:
                    _part(root, prev["slot"], r).unlink(missing_ok=True)
                except OSError as exc:
                    warnings.warn(f"saved B08 checkpoint, could not retire old rank {r}: {exc}")

    _run(sharded, commit, leader=True)


@torch.no_grad()
def load_state(root, sharded, optimizers, recipe):
    """Return (completed steps, rank-zero training seconds), or (0, 0) on a fresh run."""
    root = Path(root)
    signature = _signature(recipe)
    meta = _run(sharded, lambda: _current(root, sharded, signature), leader=True)
    if meta is None:
        return 0, 0.0

    def restore_part():
        rank = sharded.rank
        part = meta["parts"][rank]
        path = _part(root, meta["slot"], rank)
        with path.open("rb") as f:
            if os.fstat(f.fileno()).st_size != part["size"] or _digest(f) != part["sha256"]:
                raise ValueError(f"corrupt shard {path}")
            f.seek(0)
            state = torch.load(f, map_location="cpu", weights_only=True)
        if (state["format"] != _FORMAT or state["step"] != meta["step"]
                or state["rank"] != rank or state["world"] != sharded.world_size
                or state["recipe"] != signature or state["layout"] != _layout(sharded, optimizers)
                or len(state["optimizers"]) != len(optimizers)):
            raise ValueError("incompatible optimizer or rank layout")
        for key, target in (("main", sharded._main_buffer), ("bias", sharded.model.bias_params)):
            if state[key].shape != target.shape or state[key].dtype != target.dtype:
                raise ValueError(f"incompatible {key} shape or precision")
            target.copy_(state[key])
        for opt, saved in zip(optimizers, state["optimizers"]):
            opt.load_state_dict(saved)
        _restore_rng(state["rng"], sharded._main_buffer.device)

    _run(sharded, restore_part)
    sharded.clear_main_grads()
    sharded.copy_to_model()
    return meta["step"], meta["seconds"]
