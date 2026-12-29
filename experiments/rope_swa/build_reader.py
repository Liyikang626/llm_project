"""Build one self-contained, network-free RoPE table viewer from the measurements."""
from __future__ import annotations

import argparse
import base64
import csv
import json
from pathlib import Path

import numpy as np

FREQ_COUNTS = {"baseline": 16, "partial": 16, "full": 64}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def pack(array: np.ndarray) -> str:
    """Retain float64 precision, including NaN for an undefined phase."""
    return base64.b64encode(np.ascontiguousarray(array, dtype="<f8")).decode("ascii")


def number(value: str) -> float:
    return np.nan if value in {"NA", ""} else float(value)


def build(data_dir: Path, output: Path) -> None:
    pairs = read_csv(data_dir / "pairs.csv")
    rows = read_csv(data_dir / "summary.csv")
    if not pairs or len({r["pair_id"] for r in pairs}) != len(pairs):
        raise ValueError("Missing or duplicate pair IDs")
    fields = ("C", "a", "rho")
    values = {}
    counts = np.zeros(6, dtype=np.int64)
    theta = np.full(64, np.nan)
    for model, nf in FREQ_COUNTS.items():
        for key in fields:
            values[f"{model}_{key}"] = np.full((6, 12, nf), np.nan)
        if nf == 16:
            values[f"{model}_rest"] = np.full((6, 12), np.nan)
    for r in rows:
        model = r["model"]
        l, h, i = int(r["layer"]) - 1, int(r["head"]), int(r["i"])
        nf = FREQ_COUNTS[model]
        if not (0 <= l < 6 and 0 <= h < 12 and 0 <= i < nf and int(r["kv_head"]) == h // 3):
            raise ValueError(f"Unexpected indices: {model}, {l + 1}, {h}, {i}")
        ix = (l, h, i)
        if np.isfinite(values[model + "_C"][ix]):
            raise ValueError(f"Duplicate summary: {model}, {ix}")
        j = i * (64 // nf)
        t = float(r["theta"])
        if np.isfinite(theta[j]) and not np.isclose(t, theta[j], rtol=1e-10, atol=0):
            raise ValueError(f"Shared frequencies differ at {j}")
        if not np.isfinite(theta[j]) or model == "full":
            theta[j] = t
        n = int(r["n_pairs"])
        if n <= 0 or counts[l] not in (0, n):
            raise ValueError(f"Inconsistent visible pair count at layer {l + 1}")
        counts[l] = n
        for key in fields:
            values[model + "_" + key][ix] = number(r[key])
        if nf == 16:
            v = float(r["rest"])
            rest = values[model + "_rest"]
            if np.isfinite(rest[l, h]) and not np.isclose(v, rest[l, h], rtol=1e-10, atol=1e-12):
                raise ValueError(f"Inconsistent partial remainder at {model}, {ix}")
            rest[l, h] = v
    if not np.isfinite(theta).all() or (theta <= 0).any():
        raise ValueError("Missing or invalid frequencies")
    fixed = {}
    with np.load(data_dir / "fixed.npz", allow_pickle=False) as f:
        if "pair_id" in f and f["pair_id"].tolist() != [row["pair_id"] for row in pairs]:
            raise ValueError("Fixed data and token descriptions are in a different order")
        for key, arr in values.items():
            if key.endswith("_rho"):
                continue
            x = f[key]
            expected = (len(pairs), *arr.shape)
            if x.shape != expected:
                raise ValueError(f"{key} shape {x.shape}, expected {expected}")
            if not key.endswith("_a") and not (np.isfinite(arr).all() and np.isfinite(x).all()):
                raise ValueError(f"Missing measurements for {key}")
            fixed[key] = pack(x)
    payload = {
        "pairs": pairs, "counts": counts.tolist(), "theta": theta.tolist(),
        "summary": {k: pack(v) for k, v in values.items()}, "fixed": fixed,
    }
    if (data_dir / "validation_rows.csv").exists():
        seen = read_csv(data_dir / "validation_rows.csv")
        payload["rowCount"] = len(seen)
        payload["tokenCount"] = sum(int(r["input_tokens"]) for r in seen)
        if sum(int(r["local_pairs"]) for r in seen) != counts[0] or sum(
            int(r["global_pairs"]) for r in seen
        ) != counts[3]:
            raise ValueError("Validation rows and summary use different samples")
    # Token snippets are untrusted text. Never allow the tokenizer to close a script tag.
    content = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    content = content.replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")
    template = Path(__file__).with_name("reader_template.html").read_text(encoding="utf-8")
    marker = "__ROPE_DATA__"
    if template.count(marker) != 1:
        raise ValueError("Malformed reader template")
    output.write_text(template.replace(marker, content), encoding="utf-8")
    print(f"{output}: {len(rows)} summary rows, {len(pairs)} fixed pairs, {output.stat().st_size:,} bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("index.html"))
    args = parser.parse_args()
    build(args.data, args.output)
