"""Compute per-step seed Gram matrices from logical FP32 checkpoints.

Usage: python gram.py manifest.json result.npz [--steps 0 100 200]
The JSON maps label -> step string -> absolute .pt path.  Run one manifest
per ensemble.  Reusing the output path also reuses complete, matching steps.
"""

import argparse
import hashlib
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np


COUNTS = {
    "embedding": 25_191_168,
    "lm_head": 25_191_168,
    "attention": 25_952_256,
    "mlp": 28_311_552,
    "rmsnorm": 11_520,
}


def group_for(name, ndim):
    if ndim == 1 and "norm" in name:
        return "rmsnorm"
    if ndim == 2:
        if name == "embed.weight":
            return "embedding"
        if name == "lm_head.weight":
            return "lm_head"
        if ".attn." in name:
            return "attention"
        if ".mlp." in name:
            return "mlp"
    raise ValueError(f"Unknown parameter {name}, ndim={ndim}")


def load_model(path, label, step):
    import torch

    checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if checkpoint.get("step", step) != step:
        raise ValueError(f"{path}: expected step {step}, got {checkpoint['step']}")
    seed = checkpoint.get("training", {}).get("seed")
    if label.isdigit() and seed is not None and int(label) != int(seed):
        raise ValueError(f"{path}: label {label} does not match seed {seed}")
    model = checkpoint["model"]
    if len(model) != 75 or any(p.dtype != torch.float32 for p in model.values()):
        raise ValueError(f"{path}: expected 75 logical FP32 master weights")
    return {name: p.numpy() for name, p in model.items()}


def step_grams(models, block_size):
    """Accumulate the products in double, keeping only one double block."""
    first = models[0]
    shapes = {name: v.shape for name, v in first.items()}
    for model in models[1:]:
        if shapes != {name: v.shape for name, v in model.items()}:
            raise ValueError("Inconsistent parameter names or shapes")
    groups = {name: group_for(name, v.ndim) for name, v in first.items()}
    counts = dict.fromkeys(COUNTS, 0)
    for name, group in groups.items():
        counts[group] += first[name].size
    if counts != COUNTS:
        raise ValueError(f"Unexpected logical parameter counts {counts}")

    n = len(models)
    grams = {f"gram_{g}": np.zeros((n, n), dtype=np.float64) for g in COUNTS}
    buffer = np.empty((n, block_size), dtype=np.float64)
    for name, group in groups.items():
        weights = [model[name].reshape(-1) for model in models]
        for lo in range(0, weights[0].size, block_size):
            hi = min(lo + block_size, weights[0].size)
            block = buffer[:, : hi - lo]
            for row, param in zip(block, weights):
                row[:] = param[lo:hi]
            grams[f"gram_{group}"] += block @ block.T
    grams["gram"] = sum(grams.values())
    if not np.isfinite(grams["gram"]).all():
        raise ValueError("Nonfinite Gram matrix")
    return grams


def atomic_save(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        try:
            np.savez(tmp, **arrays)
            tmp.close()
            os.replace(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)


def fingerprint(labels, paths):
    records = []
    for label, path in zip(labels, paths):
        stats = path.stat()
        records.append((label, str(path), stats.st_size, stats.st_mtime_ns, stats.st_ino))
    return hashlib.sha256(json.dumps(records).encode()).hexdigest()


def compute_step(labels, paths, step, cache, block_size):
    stamp = fingerprint(labels, paths)
    if cache.exists():
        with np.load(cache, allow_pickle=False) as src:
            if src["stamp"].item() == stamp:
                print(f"step {step}: reused {cache.name}", flush=True)
                return {key: src[key] for key in src.files if key.startswith("gram")}
    started = time.monotonic()
    models = [load_model(p, label, step) for label, p in zip(labels, paths)]
    grams = step_grams(models, block_size)
    if fingerprint(labels, paths) != stamp:
        raise RuntimeError(f"Step {step}: input replaced while reading, run again")
    atomic_save(cache, stamp=stamp, step=step, labels=labels, **grams)
    print(f"step {step}: {len(labels)} models in {time.monotonic()-started:.1f}s", flush=True)
    return grams


def run(manifest, output, selected=None, block_size=262_144):
    data = json.loads(manifest.read_text())
    if len(data) < 2 or block_size <= 0:
        raise ValueError("Need at least two runs and a positive block size")
    labels = list(data)
    paths = [{int(s): Path(p) for s, p in data[k].items()} for k in labels]
    present = [{s for s, p in run.items() if p.is_file()} for run in paths]
    common = set.intersection(*present)
    steps = sorted(common if selected is None else set(selected))
    if not steps or not set(steps) <= common:
        raise ValueError(f"Missing requested common checkpoints. Available: {sorted(common)}")
    skipped = sorted(set().union(*paths) - common)
    print(f"labels={labels} steps={steps} unavailable={skipped}", flush=True)
    cache = output.with_suffix(".steps")
    results = []
    for step in steps:
        files = [p[step] for p in paths]
        if len(set(files)) != len(files):
            raise ValueError(f"Step {step}: duplicate file for multiple labels")
        results.append(compute_step(labels, files, step, cache / f"{step:06d}.npz", block_size))
    arrays = {key: np.stack([g[key] for g in results]) for key in results[0]}
    atomic_save(output, labels=labels, steps=steps, **arrays)
    print(f"Saved {output}, shape={arrays['gram'].shape}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", nargs="+", type=int)
    parser.add_argument("--block-size", type=int, default=262_144)
    args = parser.parse_args()
    run(args.manifest, args.output, args.steps, args.block_size)
