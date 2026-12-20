"""Keep all of Muon intact. Match each signed power to the same tensor of ordinary Adam before multiplying by c."""

import json, math
import torch
import torch.distributed as dist

N = 104657664
B1, B2, EPS = 0.9, 0.95, 1e-8


def normalized(m, v, t):
    return (m / (1.0 - B1**t)) / ((v / (1.0 - B2**t)).sqrt_().add_(EPS))


def unpad(x, key):
    return x[:32801] if key == "lm_head.weight" else x


def power(u, p):
    # In particular, zero maps exactly to zero even for p < 1.
    return u if p == 1 else u.sign() * u.abs().pow(p)


class Hybrid:
    def __init__(self, entries, opts, p, c, rank, folder):
        self.muo, self.ada = opts
        self.p, self.c = p, c
        self.time = 0
        self.rank = rank
        self.folder = folder
        self.names = {id(w): k for k, w in entries}
        self.mu = {id(w): w for g in self.muo.param_groups for w in g["params"]}
        self.ad = {
            id(w): (w, g["weight_decay"]) for g in self.ada.param_groups for w in g["params"]
        }
        assert (
            self.mu.keys().isdisjoint(self.ad.keys())
            and self.mu.keys() | self.ad.keys() == self.names.keys()
        )
        assert all(
            k in ("embed.weight", "lm_head.weight") or "norm" in k
            for i, k in self.names.items()
            if i in self.ad
        )
        assert all(
            (self.names[i] == "lm_head.weight") == (wd == 0.1) for i, (_, wd) in self.ad.items()
        )
        assert all(g["betas"] == (B1, B2) and g["eps"] == EPS for g in self.ada.param_groups)
        assert all(
            g["momentum"] == 0.95 and g["weight_decay"] == 0.1 for g in self.muo.param_groups
        )
        self.device = entries[0][1].device
        assert p > 0 and c > 0 and math.isfinite(p) and math.isfinite(c)

    @torch.no_grad()
    def step(self, lr, collect):
        self.time += 1
        t = self.time
        for opt in (self.muo, self.ada):
            for group in opt.param_groups:
                group["lr"] = lr
        self.muo.step()
        # Use the original fused AdamW kernel to advance the moments. For a custom
        # direction reapply the update from the original weight, with exactly one decay.
        base = self.p == 1 and self.c == 1
        prev = {} if base and not collect else {i: w.clone() for i, (w, wd) in self.ad.items()}
        self.ada.step()
        partial = []
        loc = {}
        saved_ad = []
        for i, (w, wd) in self.ad.items():
            st = self.ada.state[w]
            u = normalized(st["exp_avg"], st["exp_avg_sq"], t)
            k = self.names[i]
            # Each rank owns complete tensors. Only real vocab rows enter any norm.
            a = unpad(u, k)
            norm_u = a.square().sum(dtype=torch.float64)
            if self.p == 1:
                v = u
                h = a
                norm_h = norm_u
            else:
                v = power(u, self.p)
                h = unpad(v, k)
                raw_sq = h.square().sum(dtype=torch.float64)
                # A zero vector gets a zero step. A spurious zero will fail the check below.
                factor = (norm_u / raw_sq.clamp_min(1e-300)).sqrt()
                v.mul_(factor.to(u.dtype))
                norm_h = h.square().sum(dtype=torch.float64)
            if k == "lm_head.weight":
                v[32801:].zero_()
            rel = (norm_h.sqrt() - norm_u.sqrt()) / norm_u.sqrt().clamp_min(1e-150)
            partial.append(torch.stack((norm_u, norm_h, rel.square())))
            if collect:
                saved_ad.append(
                    (k, a.numel(), torch.stack((norm_u, norm_h, (a * h).sum(dtype=torch.float64))))
                )
            if not base:
                loc[i] = v
        totals = (
            torch.stack(partial).sum(0)
            if partial
            else torch.zeros(3, device=self.device, dtype=torch.float64)
        )
        dist.all_reduce(totals)
        ratio = (totals[1] / totals[0].clamp_min(1e-30)).sqrt()
        fac = torch.full_like(ratio, self.c)
        if not base:
            for i, (w, wd) in self.ad.items():
                w.copy_(prev[i]).mul_(1.0 - lr * wd).add_(loc[i], alpha=-lr * self.c)
        if collect:
            # Check the actual step against the recorded formula. Fused and unfused rounding may differ.
            errs = [torch.zeros((), device=self.device)]
            for i, (w, wd) in self.ad.items():
                st = self.ada.state[w]
                u = normalized(st["exp_avg"], st["exp_avg_sq"], t)
                k = self.names[i]
                target = u.sign() * u.abs().pow(self.p)
                mag = lambda x: torch.linalg.vector_norm(unpad(x, k), dtype=torch.float64)
                target.mul_((mag(u) / mag(target).clamp_min(1e-300)).float()).mul_(self.c)
                if k == "lm_head.weight":
                    target[32801:].zero_()
                expected = prev[i].mul(1 - lr * wd).add_(target, alpha=-lr)
                errs.append((w - expected).abs().max())
            err = float(torch.stack(errs).max())
            assert err < 5e-6, (t, err)

            def dump(a):
                return [[k, n, x.tolist()] for k, n, x in a]

            rec = dict(step=t, ad=dump(saved_ad), maxerr=err)
            with (self.folder / f"branch_{self.rank}.jsonl").open("a") as f:
                print(json.dumps(rec, allow_nan=False), file=f)
        return torch.stack((totals[0], totals[1], ratio, fac.double(), totals[2].sqrt())).tolist()
