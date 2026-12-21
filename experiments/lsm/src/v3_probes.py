"""Assignment 3 E–H diagnostics. All reductions pool sufficient statistics first."""

import math

import torch
import torch.distributed as dist
import torch.nn.functional as F

if __package__:
    from .lsm_probes import _BINS, _loss_sum, _measure_icl
else:
    from lsm_probes import _BINS, _loss_sum, _measure_icl


_LAYERS = (2, 3, 5, 6)
_BANDS = ("fast", "medium", "slow")
_RANGES = ("1-32", "33-128", "129-512", "513-2048", "2049-8192", "8193+")


def _actions(variant):
    runs = {"drop_L": "chi/L", "drop_M": "chi/M", "swap_L": "swap/L", "swap_M": "swap/M"}
    if variant != "E":
        runs.update(off="chi/S", swap_S="swap/S")
        for name in ("no_q", "no_k", "no_v", "no_kv", "no_ffn", "no_injection", "no_event"):
            runs[name] = f"ablate/{name}"
        if variant in ("F", "H"):
            runs["cut_read"] = "ablate/cut_read"
    return runs


def _position_ce(logits, targets, cu, totals):
    """Bin by available context including the current input, resetting at each document."""
    idx = torch.arange(targets.numel(), device=targets.device)
    starts = torch.zeros_like(idx)
    offsets = cu[:-1].long()
    starts[offsets] = offsets
    pos = idx - starts.cummax(0).values + 1
    bins = torch.bucketize(pos, idx.new_tensor([32, 128, 512, 2048, 8192]))
    select = bins[:, None] == torch.arange(len(_RANGES), device=targets.device)
    select &= targets.reshape(-1, 1) != -100
    # Only materialize a bounded slice of the vocabulary-sized FP32 logits.
    loss = torch.cat(
        [
            F.cross_entropy(x.float(), y, ignore_index=-100, reduction="none")
            for row, labels in zip(logits, targets)
            for x, y in zip(row.split(1024), labels.split(1024))
        ]
    )
    totals[:, 0] += (loss[:, None] * select).sum(0, dtype=torch.float64)
    totals[:, 1] += select.sum(0)


class _Observer:
    def __init__(self, device):
        # First six: event count, sum, square, >.1, >.5, >0.
        # Then QKV squared changes/baselines, FFN and difference powers, token count.
        self.sums = torch.zeros(len(_LAYERS), 17, device=device, dtype=torch.float64)
        self.hist = torch.zeros(len(_LAYERS), _BINS, device=device, dtype=torch.float64)
        self.scales = torch.zeros(len(_LAYERS), 3, 8, 5, device=device, dtype=torch.float64)

    def observe(
        self, layer, *, log_a, delta_t, state, diff, event, qkv_before, qkv_after, ffn_shift
    ):
        i = _LAYERS.index(layer)
        n = self.valid.sum()
        invalid = ~self.valid

        def pool(x):
            mask = invalid.reshape(*invalid.shape, *([1] * (x.ndim - 2)))
            return x.masked_fill(mask, 0).sum((0, 1), dtype=torch.float64)

        e = event.float().masked_fill(invalid.unsqueeze(-1), 0)
        row = self.sums[i]
        row[:6] += torch.stack(
            (
                n * e.size(-1),
                e.sum(dtype=torch.float64),
                e.square().sum(dtype=torch.float64),
                (e > 0.1).sum(),
                (e > 0.5).sum(),
                (e > 0).sum(),
            )
        )
        log_e = e.clamp_min(2.0**-32).log2().masked_fill(e <= 0, -33)
        self.hist[i] += torch.histc(log_e, bins=_BINS, min=-32, max=0)
        width = qkv_before.size(-1) // 5
        sizes = (3 * width, width, width)
        for j, (x, y) in enumerate(zip(qkv_before.split(sizes, -1), qkv_after.split(sizes, -1))):
            row[6 + 2 * j] += pool((y.float() - x.float()).square().mean(-1))
            row[7 + 2 * j] += pool(x.float().square().mean(-1))
        row[12:14] += pool(ffn_shift.float().unflatten(-1, (2, -1)).square().mean(-1))
        row[16] += n
        if log_a is not None:
            # Per band, the eight consecutive channel groups have distinct decay rates.
            row[14:16] += pool(diff.float().square().mean(-1))
            track = self.scales[i]
            track[..., 0] += n
            track[..., 1] += pool(log_a.float())
            track[..., 2] += pool(delta_t.float())
            track[..., 3] += pool(delta_t.float().square())
            track[..., 4] += pool(state.float().unflatten(-1, (8, -1)).square().mean(-1))

    def report(self, result):
        sums, hist, scales = self.sums.cpu(), self.hist.cpu(), self.scales.cpu()
        for i, layer in enumerate((*_LAYERS, None)):
            prefix = "" if layer is None else f"layer{layer}/"
            row, bins, tracks = (a.sum(0) if layer is None else a[i] for a in (sums, hist, scales))
            count, total, sq, gt1, gt5, positive, *other = row.tolist()
            if not count:
                continue
            n = other[-1]
            tag = f"event/{prefix}"
            result[tag + "mean"] = total / count
            result[tag + "std"] = math.sqrt(max(0.0, sq / count - (total / count) ** 2))
            result[tag + "gt_0.1"] = gt1 / count
            result[tag + "gt_0.5"] = gt5 / count
            cdf = bins.cumsum(0)
            for pct in (50, 90, 99):
                rank = math.ceil(count * pct / 100) - (count - positive)
                j = int(torch.searchsorted(cdf, rank))
                result[f"{tag}p{pct}"] = 0.0 if rank <= 0 else 2 ** (-32 + (j + 0.5) * 32 / _BINS)

            for j, name in enumerate("qkv"):
                diff2, base2 = other[2 * j : 2 * j + 2]
                if base2 > 0:
                    result[f"relative_change/{prefix}{name}"] = math.sqrt(diff2 / base2)
            gate, up = other[6:8]
            for name, power in (("gate", gate), ("up", up), ("all", (gate + up) / 2)):
                result[f"ffn_shift_rms/{prefix}{name}"] = math.sqrt(power / n)
            if not tracks[0, 0, 0]:
                continue  # F has instantaneous gates but no persistent state.
            for name, power in zip(("fast_medium", "medium_slow"), other[8:10]):
                result[f"diff_rms/{prefix}{name}"] = math.sqrt(power / n)
            for band, track in zip(_BANDS, tracks):
                for j, group in enumerate([track.sum(0), *track]):
                    suffix = f"{prefix}{band}" + (f"/g{j}" if j else "")
                    obs, logs, dt, dt2, power = group.tolist()
                    if logs < 0:
                        result[f"half_life/{suffix}"] = -math.log(2.0) * obs / logs
                    result[f"delta_t/{suffix}"] = dt / obs
                    result[f"delta_t_std/{suffix}"] = math.sqrt(
                        max(0.0, dt2 / obs - (dt / obs) ** 2)
                    )
                    result[f"state_rms/{suffix}"] = math.sqrt(power / obs)


@torch.no_grad()
def run_probes(model, variant, batches, device, icl_batches=None) -> dict[str, float]:
    """Run on every rank, including empty ranks. Interventions report CE minus baseline."""
    device = torch.device(device)
    variant = variant.upper()
    if variant not in ("E", "F", "G", "H"):
        raise ValueError(f"Unexpected variant {variant!r}")
    actions = _actions(variant)
    totals = torch.zeros(1 + len(actions), 2, dtype=torch.float64, device=device)
    positions = totals.new_zeros((len(_RANGES), 2))
    icl = totals.new_zeros(5)
    observer = _Observer(device)
    cuda = device.type == "cuda"
    devices = (
        [device.index if device.index is not None else torch.cuda.current_device()] if cuda else []
    )
    net = model.module if isinstance(model, torch.nn.parallel.DistributedDataParallel) else model
    training = model.training
    try:
        model.eval()
        with torch.random.fork_rng(devices=devices), torch.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=cuda
        ):
            for cpu_inputs, cpu_targets in batches:
                inputs = {
                    k: x.to(device) if torch.is_tensor(x) else x for k, x in cpu_inputs.items()
                }
                targets = cpu_targets.to(device)
                observer.valid = targets != -100
                n = observer.valid.sum()
                donors = {}
                logits = net(**inputs, observe=observer.observe, donors=donors)
                base = _loss_sum(logits, targets)
                _position_ce(logits, targets, inputs["cu_seqlens"], positions)
                del logits
                totals[0, 0] += base
                totals[0, 1] += n
                for j, action in enumerate(actions, 1):
                    if action.startswith("swap_") and len(targets) != 2:
                        continue
                    logits = net(**inputs, intervention=action, donors=donors)
                    totals[j, 0] += _loss_sum(logits, targets) - base
                    totals[j, 1] += n
                    del logits
                del donors
                if icl_batches is None:
                    _measure_icl(net, cpu_inputs["input_ids"], cpu_targets, icl)
            if icl_batches is not None:
                for cpu_inputs, cpu_targets in icl_batches:
                    _measure_icl(net, cpu_inputs["input_ids"], cpu_targets, icl)
    finally:
        model.train(training)
    if dist.is_initialized():
        for tensor in (totals, positions, icl, observer.sums, observer.hist, observer.scales):
            dist.all_reduce(tensor)
    sums = totals.tolist()
    rows, n, l50, l500, sq = icl.tolist()
    result = {"probe/tokens": sums[0][1], "icl/rows": rows, "icl/n": n}
    for key, (loss, count) in zip(("probe/loss", *actions.values()), sums):
        if count:
            result[key] = loss / count
    for key, (loss, count) in zip(_RANGES, positions.tolist()):
        result[f"position_n/{key}"] = count
        if count:
            result[f"position/{key}"] = loss / count
    if n:
        result["icl/L50"] = l50 / n
        result["icl/L500"] = l500 / n
        result["icl/L500-L50"] = (l500 - l50) / n
        if n > 1:
            result["icl/paired_se"] = math.sqrt(
                max(0.0, sq - (l500 - l50) ** 2 / n) / (n * (n - 1))
            )
    observer.report(result)
    if any(not math.isfinite(v) for v in result.values()):
        raise FloatingPointError("Nonfinite probe measurement")
    return {k: float(v) for k, v in result.items()}
