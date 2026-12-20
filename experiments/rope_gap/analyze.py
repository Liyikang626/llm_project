"""Compute within-checkpoint contrasts, checking the complete paired design."""

import argparse
import csv
import math
from pathlib import Path
from statistics import mean

COLUMNS = [
    "seed",
    "pattern",
    "gap",
    "prefix_multiplicity",
    "affected_layers",
    "CE_last32",
    "CE_last16",
]
PATTERNS = ("RRRR", "RNNN", "RNRN")
SEEDS = (13, 37, 71)
ALL = (1, 2, 3, 4)
ARCHIVE = Path(__file__).with_name("runs.csv")


def conditions(pattern):
    yield from [(0, 1, ALL), (192, 1, ALL), (0, 7, ALL), (192, 7, ALL)]
    if pattern == "RRRR":
        for layer in ALL:
            yield 192, 1, (layer,)


def load(path):
    runs = {}
    expected = {
        (seed, pattern, *setting)
        for seed in SEEDS
        for pattern in PATTERNS
        for setting in conditions(pattern)
    }
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        if next(reader, None) != COLUMNS:
            raise ValueError(f"{path}: unexpected header")
        for seed, pattern, gap, copies, layers, ce32, ce16 in reader:
            key = (int(seed), pattern, int(gap), int(copies), tuple(map(int, layers.split("-"))))
            scores = (float(ce32), float(ce16))
            if (
                key in runs
                or key not in expected
                or not all(math.isfinite(v) and v >= 0 for v in scores)
            ):
                raise ValueError(f"{path}: duplicate or invalid result {key} {scores}")
            runs[key] = scores
    if set(runs) != expected:
        raise ValueError(f"{path}: incomplete design, missing {expected - set(runs)}")
    return runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, nargs="?", default=ARCHIVE)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Compare every CE with archived runs (absolute tolerance 1e-5)",
    )
    args = parser.parse_args()
    runs = load(args.csv)
    if args.check:
        reference = load(ARCHIVE)
        err = max(abs(x - y) for key, v in runs.items() for x, y in zip(v, reference[key]))
        print(f"Maximum absolute CE difference: {err:.6g}")
        if err > 1e-5:
            raise SystemExit("Reproduction exceeds tolerance")
    for idx, metric in enumerate(COLUMNS[-2:]):
        print(f"\n{metric}: mean over three seeds, nat/char")
        print("layout  baseline      gap   copies     both   interaction    per-seed interactions")
        for p in PATTERNS:
            rows = []
            for seed in SEEDS:
                base, gap, copies, joint = [
                    runs[seed, p, g, m, ALL][idx] for g, m in [(0, 1), (192, 1), (0, 7), (192, 7)]
                ]
                rows.append(
                    (base, gap - base, copies - base, joint - base, joint - gap - copies + base)
                )
            print(
                p,
                *(f"{mean(c):8.4f}" for c in zip(*rows)),
                "      ",
                *(f"{r[-1]:.4f}" for r in rows),
            )
        for layer in ALL:
            deltas = [
                runs[s, "RRRR", 192, 1, (layer,)][idx] - runs[s, "RRRR", 0, 1, ALL][idx]
                for s in SEEDS
            ]
            print(f"RRRR, gap in layer {layer}: {mean(deltas):.4f}")


if __name__ == "__main__":
    main()
