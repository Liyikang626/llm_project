"""Compare per-tensor power AdamW on paired one-step and full-training runs.

Standard library only. Run with Python 3.9+ from any directory.
"""

import csv
from itertools import product
from math import isfinite
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent
POWERS = (0.5, 0.75, 0.9, 1.0, 1.1, 1.25, 1.5, 1.75, 2.0)
MULTIPLIERS = (2, 3, 4, 5, 6, 8)
SEEDS = (42, 43, 44)
CHECKPOINTS = (0, 382, 3815, *range(200, 3801, 200))
PROBES = (10, 50, 100, 200, 382, 600, 1000, 1500, 2000, 2500, 3000, 3500, 3800, 3815)


def read(name, c_values, steps):
    losses, skips = {}, {}
    with (ROOT / name).open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            p, c = float(row["p"]), int(row["c"])
            seed, step = int(row["seed"]), int(row["step"])
            key = (p, c, seed, step)
            val = float(row["validation_nll"])
            if key in losses or not isfinite(val) or val < 0:
                raise ValueError(f"{name}: duplicate or invalid observation at {key}")
            losses[key] = val
            if "skip_adaptive_nll" in row:
                ref = float(row["skip_adaptive_nll"])
                if not isfinite(ref) or ref != skips.setdefault((seed, step), ref):
                    raise ValueError(f"{name}: inconsistent reference at {key}")
    if set(losses) != set(product(POWERS, c_values, SEEDS, steps)):
        raise ValueError(f"{name}: unexpected or missing combinations")
    return losses, skips


def main():
    train, _ = read("training.csv", MULTIPLIERS, CHECKPOINTS)
    probe, skip = read("one_step.csv", (5,), PROBES)
    for seed in SEEDS:
        init = [train[p, c, seed, 0] for p, c in product(POWERS, MULTIPLIERS)]
        if max(init) - min(init) > 1e-6:
            raise ValueError(f"Inconsistent initial losses for seed {seed}")
    print("Mean validation NLL at step 3815, nats/token (3 seeds)")
    print(f"{'p':>5}" + "".join(f"{'c=' + str(c):>11}" for c in MULTIPLIERS))
    cells = {}
    for p in POWERS:
        for c in MULTIPLIERS:
            cells[p, c] = [train[p, c, seed, 3815] for seed in SEEDS]
        print(f"{p:5g}" + "".join(f"{mean(cells[p,c]):11.6f}" for c in MULTIPLIERS))
    best = min(cells, key=lambda key: mean(cells[key]))
    print(
        f"Observed minimum (p, c)={best}: {mean(cells[best]):.6f}, "
        f"sample SD={stdev(cells[best]):.6f}"
    )
    print("\nc=5, paired deltas relative to p=1. Negative means lower NLL.")
    print(
        "  p    delta382    vs skip   wins/42   wins by >1e-5   delta3815    paired end deltas (42/43/44)"
    )
    for p in POWERS:
        step_delta = {
            (s, t): probe[p, 5, s, t] - probe[1, 5, s, t] for s, t in product(SEEDS, PROBES)
        }
        now = mean(step_delta[s, 382] for s in SEEDS)
        vs_skip = mean(probe[p, 5, s, 382] - skip[s, 382] for s in SEEDS)
        wins = sum(x < 0 for x in step_delta.values())
        robust = sum(x < -1e-5 for x in step_delta.values())
        final = [train[p, 5, s, 3815] - train[1, 5, s, 3815] for s in SEEDS]
        print(
            f"{p:5g}  {now:+10.6f} {vs_skip:+10.6f} {wins:6} {robust:13} "
            f"{mean(final):+15.6f}   " + " ".join(f"{d:+.6f}" for d in final)
        )


if __name__ == "__main__":
    main()
