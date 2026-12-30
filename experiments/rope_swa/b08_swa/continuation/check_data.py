"""Fingerprint the Assignment 3 0.8B reference data schedule. No torch, GPU or writes to data."""
import argparse
import array
from bisect import bisect_right
import hashlib
import json
from pathlib import Path
import random
import sys

N, W, L, EOD = 15260, 8, 16384, 32770
SOURCES = (("climbmix", 2, 128), ("megamath-web-pro", 1, 64), ("swallowcode-v2", 1, 64))
PROBE_STEPS = (1, N // 2, N)


def digest(buf):
    return hashlib.sha256(buf).hexdigest()


def fingerprint(root, seed):
    rng = random.Random(seed)
    result = dict(data_seed=seed, steps=N, seq_len=L, ranks=W, microbatch=2,
                  accum=4, eod=EOD, val_valid_targets=0, train_inputs=0, sources={})
    for name, per_rank, rows in SOURCES:
        raw = (root / "val" / (name + ".bin")).read_bytes()
        if len(raw) != rows * (L + 1) * 2:
            raise ValueError("Unexpected validation size for " + name)
        vals = array.array("H")
        vals.frombytes(raw)
        if sys.byteorder != "little":
            vals.byteswap()
        valid = rows * L - sum(vals[i:i + L].count(EOD) for i in range(0, len(vals), L + 1))
        result["val_valid_targets"] += valid
        paths = sorted((root / name / "train").glob("part-*.bin"))
        manifest, ends, total = [], [], 0
        for path in paths:
            size = path.stat().st_size
            if size % 2:
                raise ValueError("Unexpected shard size for " + str(path))
            total += max(0, (size // 2 - 1) // L)
            ends.append(total)
            manifest.append([path.name, size])
        per_step = W * 2 * per_rank
        ids = rng.sample(range(total), N * per_step)
        result["train_inputs"] += L * len(ids)
        encoded = array.array("Q", ids)
        if sys.byteorder != "little":
            encoded.byteswap()
        checks = {}
        for step in PROBE_STEPS:
            h = hashlib.sha256()
            for q in ids[(step - 1) * per_step:step * per_step]:
                i = bisect_right(ends, q)
                offset = q - (ends[i - 1] if i else 0)
                with paths[i].open("rb") as f:
                    f.seek(offset * L * 2)
                    chunk = f.read((L + 1) * 2)
                if len(chunk) != (L + 1) * 2:
                    raise ValueError("Incomplete slice in " + str(paths[i]))
                h.update(chunk)
            checks[str(step)] = h.hexdigest()
        result["sources"][name] = dict(
            val_sha256=digest(raw), val_valid_targets=valid, val_rows=rows,
            train_shards=len(paths), train_slices=total, selected=len(ids),
            names_sizes_sha256=digest(json.dumps(manifest, separators=(",", ":")).encode()),
            ordered_ids_sha256=digest(encoded.tobytes()), sampled_bytes_sha256=checks)
    return result


def differences(a, b, prefix=""):
    if isinstance(a, dict) and isinstance(b, dict):
        for key in sorted(set(a) | set(b)):
            yield from differences(a.get(key), b.get(key), prefix + "/" + key)
    elif a != b:
        yield prefix


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/cfs/datasets/course-llm-pretrain"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.reference and args.output and args.reference.resolve() == args.output.resolve():
        parser.error("Save your report separately from the reference.")
    actual = fingerprint(args.root, args.seed)
    report = json.dumps(actual, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(report, encoding="utf-8")
    if args.reference:
        ref = json.loads(args.reference.read_text(encoding="utf-8"))
        diffs = list(differences(ref, actual))
        if diffs:
            print("DIFFERENT", *diffs, sep="\n")
            return 1
        print("MATCH: validation files, train shard names/sizes, reference sample IDs and three training steps.")
        print("Full train shard content and the actual trainer's data loader are not checked.")
    elif not args.output:
        print(report, end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
