"""Recreate the position-gap and prefix-multiplicity experiment (CPU)."""

import argparse
import csv
import hashlib
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from analyze import COLUMNS, PATTERNS, SEEDS, conditions

SHA256 = "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"
T, B, D, H, STEPS = 64, 16, 64, 4, 1500
BOUNDARY = T // 2
FREQ = 10000.0 ** (-torch.arange(0, D // H, 2) / (D // H))
POSITIONS = torch.arange(T)
ANGLE = POSITIONS[:, None] * FREQ


def data(path):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("Input checksum mismatch. Use the unmodified Tiny Shakespeare input.txt.")
    mapping = {c: i for i, c in enumerate(sorted(set(raw)))}
    encoded = torch.tensor([mapping[c] for c in raw])
    split = int(len(encoded) * 0.9)
    train, valid = encoded[:split], encoded[split:]
    starts = torch.randint(len(train) - T, (STEPS, B), generator=torch.Generator().manual_seed(109))
    batches = train[starts[:, :, None] + torch.arange(T + 1)]
    windows = valid[: 384 * 257].reshape(384, 257)
    return batches, windows[:, -65:-1], windows[:, -64:]


def rotate(x, angle):
    cos, sin = angle.cos(), angle.sin()
    a, b = x[..., ::2], x[..., 1::2]
    return torch.stack((cos * a - sin * b, sin * a + cos * b), dim=-1).flatten(-2)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.a, self.b = nn.LayerNorm(D), nn.LayerNorm(D)
        self.qkv = nn.Linear(D, 3 * D, bias=False)
        self.out = nn.Linear(D, D, bias=False)
        self.ff = nn.Sequential(
            nn.Linear(D, 4 * D, bias=False), nn.GELU(), nn.Linear(4 * D, D, bias=False)
        )

    def forward(self, x, rope, angle, mask, extra=0):
        batch, n, _ = x.shape
        q, k, v = self.qkv(self.a(x)).view(batch, n, 3, H, D // H).permute(2, 0, 3, 1, 4).unbind(0)
        if rope:
            q, k = rotate(q, angle), rotate(k, angle)
        if extra:
            # Explicitly repeat the prefix for a numerical check of log(m) weighting.
            indices = torch.arange(BOUNDARY).repeat(extra)
            k = torch.cat((k, k.index_select(2, indices)), 2)
            v = torch.cat((v, v.index_select(2, indices)), 2)
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=mask is None)
        x = x + self.out(attn.transpose(1, 2).reshape(batch, n, D))
        return x + self.ff(self.b(x))


class LM(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(65, D)
        self.layers = nn.ModuleList(Block() for _ in range(4))
        self.proj = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, 65, bias=False))
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)

    def forward(self, x, pattern, *, layers=(), gap=0, copies=1, expand=False):
        changed_angle = ANGLE
        plain = weighted = None
        if layers:
            changed_angle = (POSITIONS + gap * (POSITIONS >= BOUNDARY))[:, None] * FREQ
            plain = torch.full((T, T), -torch.inf).triu(1)
            if expand:
                pad = torch.full((T, BOUNDARY * (copies - 1)), -torch.inf)
                pad[BOUNDARY:] = 0
                weighted = torch.cat((plain, pad), 1)
            else:
                weighted = plain.clone()
                weighted[BOUNDARY:, :BOUNDARY] += math.log(copies)
        x = self.emb(x)
        for idx, (layer, flag) in enumerate(zip(self.layers, pattern, strict=True), 1):
            changed = idx in layers
            x = layer(
                x,
                flag == "R",
                changed_angle if changed else ANGLE,
                weighted if changed else plain,
                copies - 1 if changed and expand else 0,
            )
        return self.proj(x)


def train(seed, pattern, batches):
    torch.manual_seed(seed)
    model = LM()
    opt = torch.optim.AdamW(
        model.parameters(), lr=0.003, betas=(0.9, 0.95), weight_decay=0.1, foreach=True
    )
    for step, batch in enumerate(batches, 1):
        schedule = 0.55 + 0.45 * math.cos(math.pi * max(0, step - 75) / (STEPS - 75))
        opt.param_groups[0]["lr"] = 0.003 * min(step / 75, 1) * schedule
        opt.zero_grad(set_to_none=True)
        logits = model(batch[:, :-1], pattern)
        loss = F.cross_entropy(logits.reshape(-1, 65), batch[:, 1:].reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, foreach=True)
        opt.step()
    return model


@torch.no_grad()
def evaluate(model, x, y, pattern):
    model.eval()
    probe = x[:2]
    ref = model(probe, pattern)
    all_layers = (1, 2, 3, 4)
    tol = dict(atol=5e-5, rtol=1e-5)
    torch.testing.assert_close(model(probe, pattern, layers=all_layers), ref, **tol)
    change = dict(layers=all_layers, gap=192, copies=7)
    joint = model(probe, pattern, **change)
    torch.testing.assert_close(joint, model(probe, pattern, expand=True, **change), **tol)
    torch.testing.assert_close(joint[:, :BOUNDARY], ref[:, :BOUNDARY], **tol)
    rows = []
    for gap, copies, layers in conditions(pattern):
        logits = torch.cat(
            [model(batch, pattern, layers=layers, gap=gap, copies=copies) for batch in x.split(32)]
        )
        loss = F.cross_entropy(logits.flatten(0, 1), y.flatten(0, 1), reduction="none").view_as(y)
        scores = [loss[:, -length:].double().mean().item() for length in (32, 16)]
        rows.append((gap, copies, "-".join(map(str, layers)), *scores))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Tiny Shakespeare input.txt")
    parser.add_argument("output", type=Path, help="New per-run CSV file")
    parser.add_argument(
        "--weights", type=Path, help="Reuse existing <seed>-<pattern>.pt state dicts"
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    batches, x, y = data(args.input)
    with args.output.open("x", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(COLUMNS)
        for pattern in PATTERNS:
            for seed in SEEDS:
                print(f"{pattern} seed={seed}", flush=True)
                if args.weights:
                    model = LM()
                    path = args.weights / f"{seed}-{pattern}.pt"
                    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
                else:
                    model = train(seed, pattern, batches)
                for row in evaluate(model, x, y, pattern):
                    writer.writerow((seed, pattern, *row))
                f.flush()


if __name__ == "__main__":
    main()
