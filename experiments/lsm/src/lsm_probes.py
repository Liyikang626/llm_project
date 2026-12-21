"""Fixed-validation interventions and dynamical measurements for Assignment 3."""

import math
import zlib

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

if __package__:
    from .cross_entropy_optimized import cross_entropy_sum
else:
    from cross_entropy_optimized import cross_entropy_sum


_EOD, _WINDOW = 32770, 512
_SCALES = (32, 256, 2048)
_BINS = 4096  # log2(event) in [-32, 0], with zero handled separately


def _interventions(variant):
    branches = "LM" if variant in ("A", "B") else "LSM"
    runs = {f"drop_{x}": f"chi/{x}" for x in branches}
    runs.update({f"swap_{x}": f"swap/{x}" for x in branches})
    if variant == "D":
        for name in ("cut_sm", "cut_ms", "cut_both", "swap_sm", "swap_ms"):
            runs[name] = f"coupling/{name}"
    return runs


def _loss_sum(logits, targets):
    # Bound the temporary log-softmax size even on the unfused fallback.
    value = logits.new_zeros((), dtype=torch.float64)
    for row, labels in zip(logits, targets):
        for x, y in zip(row.split(2048), labels.split(2048)):
            value += cross_entropy_sum(x if x.is_cuda else x.float(), y)
    return value


def _windows(ids, targets, eod=_EOD):
    """One fixed, uniformly sampled EOD-free window per eligible CPU row."""
    if ids.size(1) + 1 < _WINDOW:
        return []
    # data.py supplies T inputs from a T+1 row. Recover its final token.
    # The last label can be masked, in which case no window ending there is valid.
    ids = ids.masked_fill(targets == -100, eod)
    rows = torch.cat((ids, targets[:, -1:]), dim=1).numpy()
    result = []
    for row in rows:
        bad = (row == eod) | (row < 0)
        prefix = np.empty(row.size + 1, dtype=np.int32)
        prefix[0] = 0
        np.cumsum(bad, out=prefix[1:])
        starts = np.flatnonzero(prefix[_WINDOW:] == prefix[:-_WINDOW])
        if starts.size:
            # Row-specific seed so reordering or repartitioning ranks is harmless.
            rng = np.random.default_rng(zlib.crc32(row.tobytes(), 42))
            i = int(rng.choice(starts))
            result.append(torch.from_numpy(row[i : i + _WINDOW]))
    return result


def _measure_icl(model, ids, targets, totals):
    # Check the *last* target too, which can itself be EOD without being masked.
    table = getattr(getattr(getattr(model, "model", model), "embed", None), "weight", None)
    eod = 136 if table is not None and table.size(0) == 137 else _EOD
    windows = _windows(ids, targets, eod)
    totals[0] += len(ids)
    if not windows:
        return
    x = torch.stack(windows).to(totals.device)
    cu = torch.arange(len(x) + 1, dtype=torch.int32, device=x.device) * _WINDOW
    # Start every window at position zero. Logits taken from the full validation
    # forward would carry earlier context and define a different measurement.
    logits = model(input_ids=x, cu_seqlens=cu, max_seqlen=_WINDOW)
    selected = logits[:, [48, 498]].float()
    del logits
    ce = (
        F.cross_entropy(selected.flatten(0, 1), x[:, [49, 499]].flatten(), reduction="none")
        .view(-1, 2)
        .double()
    )
    totals[1] += len(x)
    totals[2:4] += ce.sum(0)
    totals[4] += (ce[:, 1] - ce[:, 0]).square().sum()


class _Dynamics:
    """Accumulate moments on the unmodified forward only, excluding ignored labels."""

    def __init__(self, device):
        self.heads = torch.zeros(5, 3, 7, device=device, dtype=torch.float64)
        self.events = torch.zeros(5, 6, device=device, dtype=torch.float64)
        self.hist = torch.zeros(5, _BINS, device=device, dtype=torch.float64)

    def observe(self, layer, log_a, event, delta_t, state, cue):
        i = layer - 2
        mask = self.valid.unsqueeze(-1)
        dt = delta_t.float()
        n = self.valid.sum()
        heads = self.heads[i]
        heads[:, 0] += n
        for col, vals in enumerate((log_a, dt, dt.square(), state.float().square().mean(-1)), 1):
            heads[:, col] += vals.masked_fill(~mask, 0).sum((0, 1), dtype=torch.float64)
        if cue is not None:
            heads[:, 5] += n
            amp = cue.float().square().mean(-1)
            heads[:, 6] += amp.masked_fill(~mask, 0).sum((0, 1), dtype=torch.float64)

        e = event.float().masked_fill(~self.valid, 0)
        self.events[i] += torch.stack(
            (
                n,
                e.sum(dtype=torch.float64),
                e.square().sum(dtype=torch.float64),
                (e > 0.1).sum(),
                (e > 0.5).sum(),
                (e > 0).sum(),
            )
        )
        # Log bins preserve resolution near a nearly closed gate. Empty ranks
        # contribute only zeros. Never average independently computed quantiles.
        log_e = e.clamp_min(2.0**-32).log2().masked_fill(e <= 0, -33)
        self.hist[i] += torch.histc(log_e, bins=_BINS, min=-32, max=0)

    def report(self, metrics):
        heads, events, hist = self.heads.cpu(), self.events.cpu(), self.hist.cpu()
        for i in range(6):
            suffix = f"layer{i + 2}/" if i < 5 else ""
            rows = heads[i] if i < 5 else heads.sum(0)
            for h, row in zip(_SCALES, rows.tolist()):
                n, log_sum, dt, dt2, s2, cue_n, cue2 = row
                if not n:
                    continue
                tag = f"{suffix}{h}"
                if log_sum < 0:
                    metrics[f"half_life/{tag}"] = -math.log(2) * n / log_sum
                metrics[f"delta_t/{tag}"] = dt / n
                metrics[f"delta_t_std/{tag}"] = math.sqrt(max(0.0, dt2 / n - (dt / n) ** 2))
                metrics[f"state_rms/{tag}"] = math.sqrt(s2 / n)
                if cue_n:
                    metrics[f"cue_rms/{tag}"] = math.sqrt(cue2 / cue_n)
            n, total, sq, gt1, gt5, pos = (events[i] if i < 5 else events.sum(0)).tolist()
            if not n:
                continue
            tag = f"event/{suffix}"
            metrics[tag + "mean"] = total / n
            metrics[tag + "std"] = math.sqrt(max(0.0, sq / n - (total / n) ** 2))
            metrics[tag + "gt_0.1"] = gt1 / n
            metrics[tag + "gt_0.5"] = gt5 / n
            cdf = (hist[i] if i < 5 else hist.sum(0)).cumsum(0)
            for pct in (50, 90, 99):
                rank = math.ceil(n * pct / 100) - (n - pos)
                j = int(torch.searchsorted(cdf, rank))
                metrics[f"{tag}p{pct}"] = 0.0 if rank <= 0 else 2 ** (-32 + (j + 0.5) * 32 / _BINS)


@torch.no_grad()
def run_probes(model, variant, batches, device, icl_batches=None) -> dict[str, float]:
    """All ranks call once, including ranks with no batches. Loss units are nats.

    If given, icl_batches supplies the only rows used to sample ICL windows.
    It can be an iterator over all validation batches local to this rank.
    """
    variant = variant.upper()
    if variant not in ("A", "B", "C", "D"):
        raise ValueError(f"Unknown variant {variant!r}")
    device = torch.device(device)
    runs = _interventions(variant)
    # One independent sum/count per intervention. Omit swaps for unpaired rows.
    losses = torch.zeros(1 + len(runs), 2, dtype=torch.float64, device=device)
    icl = torch.zeros(5, dtype=torch.float64, device=device)
    dynamics = _Dynamics(device) if variant in ("C", "D") else None
    cuda = device.type == "cuda"
    rng_devices = (
        [device.index if device.index is not None else torch.cuda.current_device()] if cuda else []
    )
    # DDP forward may synchronize buffers, which would hang with unequal work.
    net = model.module if isinstance(model, torch.nn.parallel.DistributedDataParallel) else model
    training = model.training
    try:
        model.eval()
        with torch.random.fork_rng(devices=rng_devices), torch.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=cuda
        ):
            for cpu_inputs, cpu_targets in batches:
                inputs = {k: x.to(device) if torch.is_tensor(x) else x for k, x in cpu_inputs.items()}
                targets = cpu_targets.to(device)
                valid = targets != -100
                n = valid.sum()
                if dynamics is not None:
                    dynamics.valid = valid
                donor_args = {"donors": {}} if hasattr(getattr(net, "model", net), "variant") else {}
                logits = net(
                    **inputs, **donor_args, observe=dynamics.observe if dynamics is not None else None
                )
                base = _loss_sum(logits, targets)
                del logits
                losses[0, 0] += base
                losses[0, 1] += n
                for j, action in enumerate(runs, 1):
                    if action.startswith("swap_") and len(targets) != 2:
                        continue
                    logits = net(**inputs, intervention=action, **donor_args)
                    losses[j, 0] += _loss_sum(logits, targets) - base
                    losses[j, 1] += n
                    del logits
                del donor_args
                if icl_batches is None:
                    _measure_icl(net, cpu_inputs["input_ids"], cpu_targets, icl)
            if icl_batches is not None:
                for cpu_inputs, cpu_targets in icl_batches:
                    _measure_icl(net, cpu_inputs["input_ids"], cpu_targets, icl)
    finally:
        model.train(training)

    if dist.is_initialized():
        dist.all_reduce(losses)
        dist.all_reduce(icl)
        if dynamics is not None:
            for tensor in (dynamics.heads, dynamics.events, dynamics.hist):
                dist.all_reduce(tensor)
    rows, n, l50, l500, sq = icl.tolist()
    sums = losses.tolist()
    metrics = {"probe/tokens": sums[0][1], "icl/rows": rows, "icl/n": n}
    for key, (value, count) in zip(("probe/loss", *runs.values()), sums):
        if count:
            metrics[key] = value / count
    if "coupling/cut_both" in metrics:
        metrics["coupling/interaction"] = (
            metrics["coupling/cut_sm"] + metrics["coupling/cut_ms"] - metrics["coupling/cut_both"]
        )
    if n:
        metrics["icl/L50"] = l50 / n
        metrics["icl/L500"] = l500 / n
        metrics["icl/L500-L50"] = (l500 - l50) / n
        if n > 1:
            residual = max(0.0, sq - (l500 - l50) ** 2 / n)
            metrics["icl/paired_se"] = math.sqrt(residual / (n * (n - 1)))
    if dynamics is not None:
        dynamics.report(metrics)
    if any(not math.isfinite(v) for v in metrics.values()):
        raise FloatingPointError("Nonfinite probe measurement")
    return {k: float(v) for k, v in metrics.items()}
