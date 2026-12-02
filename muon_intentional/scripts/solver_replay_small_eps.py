"""How small can the target KL get before the solver stops being trustworthy?

Trains a small model to a non-trivial state, freezes it, then walks the target
eps down over several decades without training further.  For each eps it asks
the calibrator to solve for a step scale s, and independently measures the KL
that scale really produces in float64.  The two diverge once eps drops below
the resolution of the fp32 forward pass used inside the calibrator -- that
crossover is the instability threshold, and the runaway `s` seen at the end of
a real run should sit just past it.

Run on CPU: the effect is about float precision, not model size.
"""
from __future__ import annotations

import copy
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/15Cu2Plus/muon_intentional/src")
from muonint.data import TokenBatcher
from muonint.kl_tuner import measure_step_sizes
from muonint.optim import build_optimizer
from muonint.pretrain import RunConfig, build_model

ROOT = "/home/15Cu2Plus/muon_intentional"
DATA = os.path.join(ROOT, "data", "climbmix_400m.u16")
OUT = os.path.join(ROOT, "results", "diag", "full")
EPS_GRID = [1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10, 1e-11, 1e-12]


def kl_between(la, lb):
    return float((la.exp() * (la - lb)).sum(-1).mean())


@torch.no_grad()
def true_kl(model, opt, probe, alphas, scale):
    """Apply the step for real and measure the KL in float64, then restore."""
    mstate = copy.deepcopy(model.state_dict())
    ostate = copy.deepcopy(opt.state_dict())
    try:
        # Both sides must be measured in float64: if "before" is taken in fp32,
        # its rounding alone puts a ~2e-7 floor on the difference and the
        # verification cannot see any KL below that.
        model.to(torch.float64)
        with torch.no_grad():
            before = F.log_softmax(model(probe, targets=None, capture=False)[0], -1)
        opt.set_external_alphas(alphas, adam_scale=scale)
        opt.step()
        with torch.no_grad():
            after = F.log_softmax(model(probe, targets=None, capture=False)[0], -1)
        model.to(torch.float32)
        return kl_between(before, after)
    finally:
        model.load_state_dict(mstate)
        opt.load_state_dict(ostate)


def main():
    torch.manual_seed(0)
    os.makedirs(OUT, exist_ok=True)
    dev = "cpu"
    cfg = RunConfig(name="replay", opt_mode="intent_kl_global_all", lr=0.02,
                    kl_eps=1e-3, adam_lr=3e-4, n_layer=2, n_head=2, d_model=128,
                    seq_len=64, batch_size=4, tokens=4 * 64 * 800,
                    log_every=10 ** 9, eval_every=10 ** 9, kl_every=20,
                    monitor_every=20, kl_probe_seqs=2, data_path=DATA,
                    out_dir=os.path.join(ROOT, "results", "diag", "replay"))
    model = build_model(cfg, dev)
    opt = build_optimizer(model, cfg, force_mode="ext")
    bat = TokenBatcher(DATA, cfg.batch_size, cfg.seq_len, seed=0)
    probe = bat.val_batches(1, batch_size=cfg.kl_probe_seqs, seq_len=cfg.seq_len)[0][0]

    print(f"warm-up: {cfg.steps} steps at lr={cfg.lr}", flush=True)
    for step in range(cfg.steps):
        opt.param_groups[0]["lr"] = cfg.lr
        x, y = bat.train_batch(dev)
        opt.zero_grad(set_to_none=True)
        _, loss = model(x, y)
        loss.backward()
        # warm-up uses a plain fixed Muon step: we want a settled state, not to
        # exercise the calibrator yet
        opt.set_external_alphas({id(p): 0.01 for p in opt.param_groups[0]["params"]},
                                adam_scale=1.0)
        opt.step()
    print(f"warm-up done, train loss {loss.item():.4f}", flush=True)

    # one more backward so a gradient exists at the frozen state
    x, y = bat.train_batch(dev)
    opt.zero_grad(set_to_none=True)
    _, loss = model(x, y)
    loss.backward()

    rows = []
    print(f"\n{'eps':>10} {'solved s':>14} {'calib KL':>11} {'true KL(f64)':>13} "
          f"{'achieved':>9} {'true/eps':>10}", flush=True)
    for eps in EPS_GRID:
        alphas, diag = measure_step_sizes(model, opt, probe, eps=eps,
                                          layerwise=False, include_adam=True)
        s = diag.get("calib_scale", float("nan"))
        claimed = diag.get("kl_after_calib", float("nan"))
        ach = diag.get("kl_achieved_ratio", float("nan"))
        try:
            truth = true_kl(model, opt, probe, alphas, s)
        except Exception as e:                    # explosion -> nothing to measure
            truth = float("nan")
        r = dict(eps=eps, s=s, calib_kl=claimed, true_kl=truth, achieved=ach,
                 true_over_eps=truth / eps if eps else float("nan"))
        rows.append(r)
        print(f"{eps:>10.0e} {s:>14.4e} {claimed:>11.3e} {truth:>13.3e} "
              f"{ach:>9.4f} {r['true_over_eps']:>10.3f}", flush=True)

    with open(os.path.join(OUT, "solver_replay_small_eps.json"), "w") as f:
        json.dump(rows, f, indent=1)
    print("\nsaved results/diag/full/solver_replay_small_eps.json")


if __name__ == "__main__":
    main()
