"""Build a standalone, lossless, offline browser for the 0.8B Partial RoPE results.

    python3 -B build_viewer.py
    python3 -B build_viewer.py --data DATA_DIRECTORY --output PATH.html

Only derived measurements and the single-token labels in pairs.csv are included.
Each sample is a separate binary block decoded only when selected.
"""
import argparse
import base64
import csv
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
LAYERS, HEADS, NF, ND = 20, 24, 16, 96
THETA = np.array([100000.0 ** (-i / NF) for i in range(NF)])
PAIR_FIELDS = "pair_id source row category m n distance q_id k_id q_text k_text".split()
SUMMARY = {"C": NF, "a": NF, "rho": NF, "mean_C": NF, "A": NF, "B": NF,
           "qk": ND, "abs_qk": ND, "nope_sum": 1}
FIXED = {"C": NF, "a": NF, "qk": ND, "nope_sum": 1, "rope_dot": 1, "logit": 1}


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def check(ok, message):
    if not ok:
        raise ValueError(message)


def number(text):
    return np.nan if text.lower() in ("", "na", "nan") else float(text)


def nearby(x, y):
    np.testing.assert_allclose(x, y, atol=2e-8, rtol=2e-10, equal_nan=True)


def validate_wave(c, a):
    check(np.isfinite(c).all() and (c >= 0).all(), "Invalid amplitude")
    check(np.array_equal(np.isnan(a), c == 0), "Invalid phase mask")
    check(not np.any((a <= 0) | (a > 2 * np.pi / THETA * (1 + 1e-12))), "Invalid peak position")


def load(data):
    manifest = list(rows(data / "validation_rows.csv"))
    check(len(manifest) == 32, "Expected 32 validation rows")
    global_n = sum(int(r["global_pairs"]) for r in manifest)
    local_n = sum(int(r["local_pairs"]) for r in manifest)
    counts = [local_n if l % 4 else global_n for l in range(1, LAYERS + 1)]
    pairs = [{k: r[k] for k in PAIR_FIELDS} for r in rows(data / "pairs.csv")]
    check(len(pairs) == len({p["pair_id"] for p in pairs}) == 108, "Check pair IDs")
    check(all(0 <= int(p["distance"]) == int(p["m"]) - int(p["n"]) <= 512 for p in pairs),
          "Pairs must be shared by all layers")
    meta = dict(counts=counts, pairs=pairs, theta=THETA.tolist(), summary=SUMMARY, fixed=FIXED)
    shape = (LAYERS, HEADS)
    summary = {k: np.full(shape + ((n,) if n > 1 else ()), np.nan) for k, n in SUMMARY.items()}
    for source, width in (("heads", 1), ("rope", NF), ("dims", ND)):
        seen = set()
        for r in rows(data / (source + ".csv")):
            l, h = int(r["layer"]) - 1, int(r["head"])
            check(r["model"] == "partial08" and 0 <= l < LAYERS and 0 <= h < HEADS
                  and int(r["kv_head"]) == h // 6 and int(r["n_pairs"]) == counts[l],
                  f"Invalid layer, head, or sample count in {source}")
            idx = l, h
            if source == "heads":
                summary["nope_sum"][idx] = float(r["nope_sum"])
            elif source == "rope":
                i = int(r["i"])
                check(0 <= i < NF and math.isclose(float(r["theta"]), THETA[i], rel_tol=1e-12),
                      "Wrong RoPE frequency")
                idx += (i,)
                for k in ("C", "a", "rho", "mean_C", "A", "B"):
                    summary[k][idx] = number(r[k])
            else:
                j = int(r["j"])
                check(32 <= j < 128, "Invalid unrotated coordinate")
                idx += (j - 32,)
                summary["qk"][idx] = float(r["mean_qk"])
                summary["abs_qk"][idx] = float(r["mean_abs_qk"])
            check(idx not in seen, f"Repeated record {source} {idx}")
            seen.add(idx)
        check(len(seen) == LAYERS * HEADS * width, f"Incomplete {source} table")
    validate_wave(summary["C"], summary["a"])
    for k in ("mean_C", "A", "B", "abs_qk", "qk", "nope_sum"):
        check(np.isfinite(summary[k]).all(), "Invalid summary " + k)
    nearby(summary["C"], np.hypot(summary["A"], summary["B"]))
    check((np.abs(summary["qk"]) <= summary["abs_qk"] + 1e-9).all(), "Inconsistent |qk| means")
    nearby(summary["nope_sum"], summary["qk"].sum(-1))
    positive = summary["mean_C"] > 0
    nearby(summary["rho"][positive], summary["C"][positive] / summary["mean_C"][positive])

    with np.load(data / "fixed.npz", allow_pickle=False) as f:
        check(f["pair_id"].astype(str).tolist() == [p["pair_id"] for p in pairs], "Wrong pair order")
        nearby(f["theta"], THETA)
        d = f["distance"]
        np.testing.assert_array_equal(d, [int(p["distance"]) for p in pairs])
        fixed = {k: f[k] for k in FIXED}
    check(np.isnan(fixed["qk"][..., :32]).all(), "Unexpected qk on rotated dimensions")
    fixed["qk"] = fixed["qk"][..., 32:]
    for k, width in FIXED.items():
        target = (len(pairs), *shape) + ((width,) if width > 1 else ())
        check(fixed[k].shape == target, f"Expected {k} with shape {target}")
        if k != "a":
            check(np.isfinite(fixed[k]).all(), "Invalid fixed sample " + k)
    validate_wave(fixed["C"], fixed["a"])
    nearby(fixed["nope_sum"], fixed["qk"].sum(-1))
    dot = np.nansum(fixed["C"] * np.cos(THETA * (d[:, None, None, None] - fixed["a"])), axis=-1)
    nearby(fixed["rope_dot"], dot)
    nearby(fixed["logit"], (fixed["nope_sum"] + dot) / math.sqrt(128))
    return meta, summary, fixed


def build(data, output):
    meta, summary, fixed = load(data)
    content = json.dumps(meta, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    content = content.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    template = (HERE / "viewer_template.html").read_text(encoding="utf-8")
    prefix, suffix = template.split("__ROPE08_DATA__")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as f:
        f.write(prefix)
        f.write('<script type="application/json" id="catalog">' + content + '</script>\n')
        for index in range(-1, len(meta["pairs"])):
            f.write(f'<script type="application/octet-stream" id="block{index}">')
            block = bytearray()
            for key in (SUMMARY if index < 0 else FIXED):
                array = summary[key] if index < 0 else fixed[key][index]
                block.extend(np.ascontiguousarray(array, dtype="<f8").tobytes())
            f.write(base64.b64encode(block).decode("ascii"))
            f.write('</script>\n')
        f.write(suffix)
    print(f"{output} · {LAYERS} layers · {HEADS} heads · {len(meta['pairs'])} pairs · {output.stat().st_size:,} bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE / "data")
    parser.add_argument("--output", type=Path, default=HERE / "index.html")
    args = parser.parse_args()
    build(args.data, args.output)
