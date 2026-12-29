"""Offline per-head viewer for the SWA16 experiment.

python3 build_explorer.py
python3 build_explorer.py --models partial swa16_nope --output early.html
The only inputs are the published probe tables and their fixed-pair measurements.
"""
from __future__ import annotations

import argparse
import base64
import csv
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MODES = ("swa16_nope", "swa16_alibi", "partial", "baseline")
THETA = np.array([100000.0 ** (-j / 16) for j in range(16)])
RELEASED = np.r_[8:16, 24:32]
PAIR_COLUMNS = "pair_id source row category m n distance q_id k_id q_text k_text".split()
HEAD = "nope_sum alibi_qk_sum slope mean_bias bias_512 alibi_logit".split()
FIXED = "C a qk nope_sum alibi_qk_sum bias alibi_logit rope_dot logit".split()


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check(cond, message):
    if not cond:
        raise ValueError(message)


def optional_number(value):
    return np.nan if value.lower() in ("na", "", "nan") else float(value)


def encode(array):
    return base64.b64encode(np.ascontiguousarray(array, dtype="<f8")).decode("ascii")


def nearby(x, y):
    np.testing.assert_allclose(x, y, atol=2e-8, rtol=2e-10)


def validate_wave(C, a, active):
    check(np.array_equal(np.isfinite(C), np.broadcast_to(active, C.shape)), "RoPE mask mismatch")
    check(not np.any(C < 0), "Negative amplitude")
    check(np.array_equal(np.isfinite(a), C > 0), "Invalid phase mask")
    check(not np.any((a <= 0) | (a > 2 * np.pi / THETA * (1 + 1e-12))), "Peak outside period")


def load(folder, mode, pairs, counts, mean_d):
    nf = np.array([16 if mode in ("partial", "baseline") or l == 3 else 8 for l in range(6)])
    rotary = np.arange(16)[None, None, :] < nf[:, None, None]
    unrotated = np.ones((6, 1, 128), dtype=bool)
    unrotated[..., :32] = ~np.tile(rotary, 2)
    alibi = np.zeros_like(unrotated)
    if mode == "swa16_alibi":
        alibi[..., RELEASED] = unrotated[..., RELEASED]
    dims = {"C": 16, "a": 16, "rho": 16, "mean_C": 16, "qk": 128, "abs_qk": 128}
    summary = {k: np.full((6, 12, n), np.nan) for k, n in dims.items()}
    summary.update({k: np.full((6, 12), np.nan) for k in HEAD})
    for source in ("heads", "rope", "dims"):
        seen = set()
        for r in rows(folder / (source + ".csv")):
            l, h, n = int(r["layer"]) - 1, int(r["head"]), int(r["n_pairs"])
            check(r["model"] == mode and 0 <= l < 6 and 0 <= h < 12 and h // 3 == int(r["kv_head"]),
                  f"Invalid indexing in {mode}/{source}")
            check(n > 0 and counts[l] in (0, n), "Unequal pair counts")
            counts[l] = n
            idx = (l, h)
            if source == "heads":
                d = float(r["mean_distance"])
                check(0 <= d <= (16383 if l == 3 else 512) and (np.isnan(mean_d[l]) or d == mean_d[l]),
                      "Inconsistent mean distances")
                mean_d[l] = d
                for k in HEAD:
                    summary[k][idx] = float(r[k])
            elif source == "rope":
                i = int(r["i"])
                check(0 <= i < nf[l] and math.isclose(float(r["theta"]), THETA[i], rel_tol=1e-12),
                      "Incorrect frequency grid")
                idx += (i,)
                for k in ("C", "a", "rho", "mean_C"):
                    summary[k][idx] = optional_number(r[k])
            else:
                j = int(r["j"])
                check(0 <= j < 128 and unrotated[l, 0, j], "Invalid unrotated dimension")
                check(r["group"] == ("alibi" if alibi[l, 0, j] else "nope"), "Wrong dimension group")
                idx += (j,)
                summary["qk"][idx] = float(r["mean_qk"])
                summary["abs_qk"][idx] = float(r["mean_abs_qk"])
            check(idx not in seen, f"Duplicate {mode}/{source} {idx}")
            seen.add(idx)
    for k in HEAD:
        check(np.isfinite(summary[k]).all(), f"Missing {mode}/{k}")
    slope = summary["slope"]
    check(np.all(slope >= 0) and np.all(slope[~alibi.any(-1).ravel()] == 0), "Invalid ALiBi slopes")
    nearby(summary["mean_bias"], -slope * mean_d[:, None])
    nearby(summary["bias_512"], -slope * 512)
    validate_wave(summary["C"], summary["a"], rotary)
    for k, mask in (("qk", unrotated), ("abs_qk", unrotated), ("mean_C", rotary)):
        check(np.array_equal(np.isfinite(summary[k]), np.broadcast_to(mask, summary[k].shape)),
              f"Invalid {mode}/{k} coverage")
    check(not np.any(abs(summary["qk"]) > summary["abs_qk"] + 1e-8), "Mean absolute value too small")
    positive = summary["mean_C"] > 0
    nearby(summary["rho"][positive], summary["C"][positive] / summary["mean_C"][positive])

    def verify_dots(x, bias):
        nearby(x["nope_sum"], np.where(unrotated & ~alibi, x["qk"], 0).sum(-1))
        nearby(x["alibi_qk_sum"], np.where(alibi, x["qk"], 0).sum(-1))
        nearby(x["alibi_logit"], x["alibi_qk_sum"] / math.sqrt(128) + bias)

    verify_dots(summary, summary["mean_bias"])
    with np.load(folder / "fixed.npz", allow_pickle=False) as a:
        check(a["pair_id"].astype(str).tolist() == [p["pair_id"] for p in pairs], "Pair order mismatch")
        np.testing.assert_array_equal(a["nfreq"], nf)
        np.testing.assert_array_equal(a["distance"], [int(p["distance"]) for p in pairs])
        nearby(a["theta"], THETA)
        nearby(a["slope"], slope)
        fixed = {k: a[k] for k in FIXED}
        d = a["distance"][:, None, None]
    for k, arr in fixed.items():
        shape = (len(pairs), 6, 12) + ((dims[k],) if k in dims else ())
        check(arr.shape == shape, f"Expected {shape}, got {arr.shape} for {mode}/{k}")
        if k not in ("C", "a", "qk"):
            check(np.isfinite(arr).all(), f"Non-finite {mode}/{k}")
    validate_wave(fixed["C"], fixed["a"], rotary)
    check(np.array_equal(np.isfinite(fixed["qk"]), np.broadcast_to(unrotated, fixed["qk"].shape)),
          "Invalid fixed dimension mask")
    nearby(fixed["bias"], -slope * d)
    verify_dots(fixed, fixed["bias"])
    dot = np.nansum(fixed["C"] * np.cos(THETA * (d[..., None] - fixed["a"])), axis=-1)
    nearby(fixed["rope_dot"], dot)
    nearby(fixed["logit"], (dot + fixed["nope_sum"]) / math.sqrt(128) + fixed["alibi_logit"])
    return {"nf": nf.tolist(), "summary": {k: encode(v) for k, v in summary.items()},
            "fixed": {k: encode(v) for k, v in fixed.items()}}


def build(data, output, modes=MODES):
    check(len(set(modes)) == len(modes) > 0, "Expected a non-empty list of distinct models")
    counts, mean_d = np.zeros(6, dtype=np.int64), np.full(6, np.nan)
    models, pairs = {}, None
    for mode in modes:
        folder = data / mode
        catalog = [{k: r[k] for k in PAIR_COLUMNS} for r in rows(folder / "pairs.csv")]
        check(catalog and len({p["pair_id"] for p in catalog}) == len(catalog), "Invalid pair IDs")
        check(pairs is None or pairs == catalog, "Pair catalog differs between models")
        pairs = catalog
        check(all(0 <= int(p["distance"]) == int(p["m"]) - int(p["n"]) <= 512 for p in pairs),
              "Pairs must be causal and shared by all layers")
        models[mode] = load(folder, mode, pairs, counts, mean_d)
    payload = {"models": models, "pairs": pairs, "counts": counts.tolist(),
               "meanD": mean_d.tolist(), "theta": THETA.tolist()}
    content = json.dumps(payload, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    content = content.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    template = (HERE / "explorer_template.html").read_text(encoding="utf-8")
    check(template.count("__SWA16_PAYLOAD__") == 1, "Unexpected template")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(template.replace("__SWA16_PAYLOAD__", content), encoding="utf-8")
    print(f"{output} · {len(models)} models · {len(pairs)} pairs · {output.stat().st_size:,} bytes")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=HERE / "data")
    p.add_argument("--output", type=Path, default=HERE / "index.html")
    p.add_argument("--models", nargs="+", choices=MODES, default=MODES)
    args = p.parse_args()
    build(args.data, args.output, args.models)
