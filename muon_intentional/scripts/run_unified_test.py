#!/usr/bin/env python
"""Focused A/B test: KL budget over Muon only vs over the whole model.

Phase 1 (B1 config, 15M tokens): sweep eps for both KL arms, one seed, then
confirm the best eps with a second seed.  Pass criterion for the unified arm is
that `kl_ratio` stays near 1 for the whole run, including the tail where the
Muon-only arm loses control of the budget.

Phase 2 (B2 config, 100M tokens): the surviving comparison at the real budget.

Usage: python -I scripts/run_unified_test.py --stage p1|p2
"""
from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, "/home/15Cu2Plus/muon_intentional/src")

import numpy as np  # noqa: E402

from muonint import expconfig as X  # noqa: E402
from muonint.common import save_json, load_json  # noqa: E402
from muonint.data import build_token_cache  # noqa: E402
from muonint.pretrain import RunConfig, run as run_pretrain  # noqa: E402

ARMS = ["intent_kl_global", "intent_kl_global_all"]
EPS_GRID = [5e-4, 2e-3, 8e-3]
OUT = os.path.join(X.paths("full")["PRE"])


def _cfg(arm, eps, d, L, tokens, batch, seq, seed, tag):
    return RunConfig(name=f"{tag}_{arm}", opt_mode=arm, lr=0.02, kl_eps=eps,
                     adam_lr=3e-4, n_layer=L, n_head=max(2, L), d_model=d,
                     seq_len=seq, batch_size=batch, tokens=tokens, seed=seed,
                     log_every=50, eval_every=max(50, tokens // (batch * seq) // 6),
                     kl_every=20, monitor_every=20, data_path=X.DATA, out_dir=OUT)


def summarize(r):
    """Headline numbers, including the tail behaviour of kl_ratio."""
    mon = [e for e in r.get("monitor", []) if "kl_ratio" in e]
    if not mon:
        return dict(status=r.get("status"), val=r.get("final_val_loss"))
    ratios = np.array([e["kl_ratio"] for e in mon[1:]])       # skip step 0
    n = max(1, len(mon) // 4)
    tail = np.array([e["kl_ratio"] for e in mon[-n:]])
    scales = [e.get("alpha_med") for e in mon if e.get("alpha_med")]
    return dict(status=r.get("status"), val=r.get("final_val_loss"),
                ratio_med=float(np.median(ratios)), ratio_max=float(ratios.max()),
                ratio_tail=float(np.median(tail)),
                alpha_end=float(scales[-1]) if scales else float("nan"),
                n_probe=len(mon))


def stage_p1(device):
    P = X.params("full")
    rows = {}
    t0 = time.time()
    for arm in ARMS:
        for eps in EPS_GRID:
            c = _cfg(arm, eps, P["b1_d"], P["b1_L"], P["b1_tokens"],
                     P["b1_batch"], P["b1_seq"], 0, "uni")
            r = run_pretrain(c, device=device, verbose=False)
            s = summarize(r)
            rows[f"{arm}@{eps:g}"] = s
            print(f"  {arm:22s} eps={eps:<8g} val={s.get('val')} "
                  f"ratio_med={s.get('ratio_med')} tail={s.get('ratio_tail')}", flush=True)
    save_json(os.path.join(OUT, "unified_p1.json"), rows)
    print(f"P1 {(time.time()-t0)/60:.1f} min", flush=True)


def stage_p2(device):
    P = X.params("full")
    best = load_json(os.path.join(OUT, "unified_p1.json")) or {}
    # pick the best finite eps per arm
    chosen = {}
    for arm in ARMS:
        cand = [(float(k.split("@")[1]), v["val"]) for k, v in best.items()
                if k.startswith(arm + "@") and v.get("val") is not None]
        chosen[arm] = min(cand, key=lambda t: t[1])[0] if cand else 2e-3
    print("chosen eps:", chosen, flush=True)
    t0 = time.time()
    out = {}
    for arm in ARMS:
        vals = []
        for seed in P["b2_seeds"]:
            c = _cfg(arm, chosen[arm], P["b2_d"], P["b2_L"], P["b2_tokens"],
                     P["b2_batch"], P["b2_seq"], seed, "uni2")
            r = run_pretrain(c, device=device, verbose=False)
            s = summarize(r)
            vals.append(s)
            print(f"  {arm:22s} seed={seed} val={s.get('val')} "
                  f"tail_ratio={s.get('ratio_tail')}", flush=True)
        out[arm] = vals
    save_json(os.path.join(OUT, "unified_p2.json"), out)
    print(f"P2 {(time.time()-t0)/60:.1f} min", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="p1", choices=["p1", "p2"])
    args = ap.parse_args()
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(OUT, exist_ok=True)
    build_token_cache(X.DATA, 400_000_000)
    print(f"stage={args.stage} device={device}", flush=True)
    (stage_p1 if args.stage == "p1" else stage_p2)(device)


if __name__ == "__main__":
    main()
