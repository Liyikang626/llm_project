"""Reload a single A–H checkpoint and evaluate all 256 validation rows.

torchrun --standalone --nproc-per-node=4 train/compare_val.py \
    --checkpoint runs/G/s42/1234/final.pt --out metrics/G/s42

The mode and seed are read from the checkpoint. An optional --rope verifies
the variant. Output is a row-wise CSV plus an aggregate JSON with file hashes.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np

SOURCES = (("climbmix", 128), ("megamath-web-pro", 64), ("swallowcode-v2", 64))
LENGTH = 16384
NROWS = sum(n for _, n in SOURCES)
MODES = tuple("ABCDEFGHI")
VERSION = "bias-swa-val-v1"
COLUMNS = ("model", "source", "row", "nll_sum", "valid_tokens", "val_loss")


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def validation_info(root):
    """Independently verify both the row counts and the target exclusion rule."""
    counts, hashes = [], {}
    for name, n in SOURCES:
        path = root / "val" / (name + ".bin")
        hashes[name] = sha(path)
        z = np.memmap(path, mode="r", dtype="<u2").reshape(n, LENGTH + 1)
        counts.extend((z[:, :-1] != 32770).sum(axis=1).tolist())
    return np.array(counts), hashes


def layout(rank, world):
    # iter_val_microbatches partitions each data source independently.
    offset = 0
    for _, n in SOURCES:
        yield from range(offset + rank, offset + n, world)
        offset += n


def summarize(name, table, counts):
    if (table.shape != (NROWS, 3) or not np.all(table[:, 2] == 1)
            or not np.array_equal(table[:, 1], counts)
            or not np.isfinite(table).all() or np.any(table[:, 0] < 0)
            or np.any(table[:, 1] < 1)):
        raise RuntimeError("Missing or duplicate row, invalid target count, or invalid NLL")

    def totals(x):
        nll, count = float(x[:, 0].sum()), int(x[:, 1].sum())
        return dict(rows=len(x), nll_sum=nll, valid_tokens=count, val_loss=nll / count)

    offset, by_source, records = 0, {}, []
    for source, n in SOURCES:
        block = table[offset:offset + n]
        by_source[source] = totals(block)
        for row, (nll, ntok, _) in enumerate(block):
            records.append((name, source, row, float(nll), int(ntok), float(nll / ntok)))
        offset += n
    return dict(by_source=by_source, **totals(table)), records


def save(out, name, summary, records):
    # Publish JSON last, so a partially written CSV never looks complete.
    out.mkdir(parents=True, exist_ok=True)
    dest = out / f"{name}.csv"
    tmp = out / f".{name}-{os.getpid()}.csv.tmp"
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(COLUMNS)
        writer.writerows(records)
    summary["rows_sha256"] = sha(tmp)
    tmp.replace(dest)
    tmp = out / f".{name}-{os.getpid()}.json.tmp"
    tmp.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    tmp.replace(out / f"{name}.json")


def complete(out, name, identity):
    try:
        prior = json.loads((out / f"{name}.json").read_text())
        return (all(prior.get(k) == v for k, v in identity.items())
                and prior.get("rows") == NROWS
                and prior["rows_sha256"] == sha(out / f"{name}.csv"))
    except (OSError, ValueError, KeyError):
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("metrics"))
    parser.add_argument("--data-root", type=Path, default=Path("/cfs/datasets/course-llm-pretrain"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--rope", choices=MODES)
    parser.add_argument("--force", action="store_true")
    opt = parser.parse_args()
    import torch
    import torch.distributed as dist
    from cross_entropy_optimized import cross_entropy_sum
    from model_01b_optimized import Transformer, model_args_01b
    from model_08b_optimized import USE_DEEP_GEMM
    from val_data import iter_val_microbatches

    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    rank, world = dist.get_rank(), dist.get_world_size()
    try:
        if not 1 <= world <= 8:
            raise ValueError("Expected 1 to 8 ranks")
        torch.manual_seed(42)
        if USE_DEEP_GEMM and torch.cuda.get_device_capability(device) == (9, 0):
            import deep_gemm
            deep_gemm.use_deterministic_algorithms(True)
        counts, hashes = validation_info(opt.data_root)
        path = opt.checkpoint.expanduser()
        ckpt = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
        label = mode = ckpt["rope_mode"]
        weights = ckpt["model"]
        recipe = ckpt["training"]
        if mode not in MODES or mode != recipe["rope_mode"] or (opt.rope and mode != opt.rope):
            raise ValueError(f"Unexpected checkpoint mode: {mode}")
        identity = dict(version=VERSION, model=label, rope_mode=mode,
                        validation_sha256=hashes, seq_len=LENGTH,
                        run_id=path.parent.name)
        skip = torch.zeros(1, dtype=torch.int32, device=device)
        if rank == 0:
            identity["checkpoint_sha256"] = sha(path)
            if not opt.force and complete(opt.out, label, identity):
                skip.fill_(1)
        dist.broadcast(skip, src=0)
        if skip.item():
            if rank == 0:
                print(f"[eval] {label} already verified", flush=True)
            del weights, ckpt
            return
        args = model_args_01b(mode, dtype=torch.bfloat16, pad_lm_head=True)
        if weights["lm_head.weight"].size(0) != args.vocab_size:
            raise ValueError(f"Checkpoint must contain {args.vocab_size} logical LM head rows")
        with torch.device(device):
            model = Transformer(args)
        model.load_state_dict(weights, strict=True)
        model.eval()
        del weights, ckpt
        if rank == 0:
            print(f"[eval] {label} {path.name} world_size={world}", flush=True)
        indices = list(layout(rank, world))
        table = torch.zeros((NROWS, 3), device=device, dtype=torch.float64)
        cursor = 0
        with torch.no_grad():
            for batch, targets in iter_val_microbatches(opt.data_root, LENGTH, rank, world):
                batch["input_ids"] = batch["input_ids"].to(device)
                batch["cu_seqlens"] = batch["cu_seqlens"].to(device)
                targets = targets.to(device)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(**batch)
                    if logits.shape != (*targets.shape, args.vocab_size):
                        raise RuntimeError(f"Unexpected logical logits shape {logits.shape}")
                    # Same fused CE as in training, but reduce each validation
                    # row separately before accumulating in double precision.
                    for z, y in zip(logits, targets):
                        idx = indices[cursor]
                        table[idx, 0] = cross_entropy_sum(z, y, fused=True)
                        table[idx, 1] = (y != -100).sum()
                        table[idx, 2] = 1
                        cursor += 1
                    del z, y, logits
                del batch, targets
        if cursor != len(indices):
            raise RuntimeError("Unexpected validation iterator length")
        dist.all_reduce(table, op=dist.ReduceOp.SUM)
        if rank == 0:
            stats, records = summarize(label, table.cpu().numpy(), counts)
            summary = dict(identity, **stats, checkpoint=path.name, world_size=world,
                           torch_version=str(torch.__version__), seed=recipe.get("seed"),
                           steps=recipe.get("steps"))
            save(opt.out, label, summary, records)
            print(f"[eval] {label} {json.dumps(stats)}", flush=True)
        del table, model
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
