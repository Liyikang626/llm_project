"""Reuse the team's exact visible-pair reducer, with checkpoint-aware FP32 forwards."""
import argparse
from contextlib import nullcontext
import csv
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend

ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


team = module("team_rope08_collect", PARENT / "rope08/collect.py")
yarn = module("audited_yarn", PARENT / "rope08_extrapolation/yarn.py")
team.ROOT = ROOT  # collect.rolling() loads this job's compiled reduce.so.


def slopes(heads=24, device="cpu"):
    n = 2 ** int(math.floor(math.log2(heads)))
    exponents = [-8 * i / n for i in range(1, n + 1)]
    exponents += [-4 * (2*i + 1) / n for i in range(heads - n)]
    return torch.tensor([2.**x for x in exponents], device=device, dtype=torch.float32)


def attention(q, k, v, edges, wide, bias_slopes=None, chunk=256):
    """Bounded-memory FP32 math SDPA, respecting every document and d<=512."""
    q = q.transpose(0, 1).unsqueeze(0)
    k = k.transpose(0, 1).repeat_interleave(q.size(1)//k.size(1), dim=0).unsqueeze(0)
    v = v.transpose(0, 1).repeat_interleave(q.size(1)//v.size(1), dim=0).unsqueeze(0)
    out = torch.empty_like(q)
    with (sdpa_kernel(SDPBackend.MATH) if q.is_cuda else nullcontext()):
        for begin, end in zip(edges[:-1], edges[1:]):
            begin, end = int(begin), int(end)
            for start in range(begin, end, chunk):
                stop = min(start + chunk, end)
                left = begin if wide else max(begin, start - 512)
                distance = (torch.arange(start, stop, device=q.device)[:, None]
                            - torch.arange(left, stop, device=q.device)[None, :])
                allowed = (distance >= 0)
                if not wide:
                    allowed = allowed & (distance <= 512)
                if bias_slopes is None:
                    mask = allowed
                else:
                    mask = (-bias_slopes[:, None, None]*distance.float()).masked_fill(~allowed, -float("inf"))
                out[:, :, start:stop] = F.scaled_dot_product_attention(
                    q[:, :, start:stop], k[:, :, left:stop], v[:, :, left:stop], attn_mask=mask)
    return out[0].transpose(0, 1).flatten(1)


def check_attention(device):
    torch.manual_seed(2701)
    n, h, kv, d = 553, 6, 2, 8
    q = torch.randn(n, h, d, device=device)
    k = torch.randn(n, kv, d, device=device)
    v = torch.randn_like(k)
    edges = np.array([0, 17, n])
    ids = torch.repeat_interleave(torch.arange(2, device=device), torch.tensor(np.diff(edges), device=device))
    distance = torch.arange(n, device=device)[:, None] - torch.arange(n, device=device)[None, :]
    errors = {}
    for wide in (False, True):
        for enabled in (False, True):
            s = slopes(h, device) if enabled else None
            allowed = (ids[:, None] == ids[None, :]) & (distance >= 0)
            if not wide:
                allowed &= distance <= 512
            mask = allowed if s is None else (-s[:, None, None]*distance.float()).masked_fill(~allowed, -float("inf"))
            with sdpa_kernel(SDPBackend.MATH):
                expected = F.scaled_dot_product_attention(q.transpose(0, 1)[None],
                    k.repeat_interleave(h//kv, 1).transpose(0, 1)[None],
                    v.repeat_interleave(h//kv, 1).transpose(0, 1)[None], attn_mask=mask)
            expected = expected[0].transpose(0, 1).flatten(1)
            got = attention(q, k, v, edges, wide, s, chunk=64)
            torch.testing.assert_close(got, expected, atol=2e-6, rtol=2e-5)
            errors[f"wide{wide}_alibi{enabled}"] = (got-expected).abs().max().item()
    return errors


def load(kind, checkpoint, device):
    from torch.torch_version import TorchVersion
    with torch.serialization.safe_globals([TorchVersion]):
        state = torch.load(checkpoint, weights_only=True, mmap=True, map_location="cpu")
    if kind == "fixed_alibi":
        assert str(state["training"]["job_id"]) == "193908"
    else:
        assert str(state["training_config"]["runtime"]["slurm_job_id"]) == "36618"
    weights = {k.replace(".attn.gate.", ".attn.g_proj."): v for k, v in state["model"].items()}
    assert len(weights) == 243 and sum(w.numel() for w in weights.values()) == 792892928
    assert all(w.dtype in (torch.float32, torch.bfloat16, torch.float16) for w in weights.values())
    with torch.device("meta"):
        net = team.ref.Transformer(team.ARGS)
    net.load_state_dict(weights, strict=True, assign=True)
    net.rotary_emb = team.ref.RotaryEmbedding(32, 100000)
    if kind == "yarn4":
        net.rotary_emb = yarn.YaRN(net.rotary_emb, factor=4.)
    net._checkpoint_dtype_counts = {str(dtype): sum(w.dtype == dtype for w in weights.values())
                                    for dtype in set(w.dtype for w in weights.values())}
    return net.to(device=device, dtype=torch.float32).eval()


@torch.inference_mode()
def forward(net, x, chosen, kind):
    device = next(net.parameters()).device
    edges = team.segments(x)
    t = np.arange(len(x), dtype=np.int64)
    start = np.repeat(edges[:-1], np.diff(edges))
    local = np.maximum(start, t-512)
    c, s = net.rotary_emb(torch.as_tensor((t-start)[:, None], device=device))
    h = net.embed(torch.as_tensor(x.astype(np.int64), device=device))
    qm = torch.tensor([p["m"] for p in chosen], device=device, dtype=torch.long)
    kn = torch.tensor([p["n"] for p in chosen], device=device, dtype=torch.long)
    count = team.counts(edges)
    Q, K, sums = [], [], []
    alibi = slopes(24, device) if kind == "fixed_alibi" else None
    for layer, block in enumerate(net.layers):
        z = block.attn_norm(h)
        att = block.attn
        q = att.q_norm(att.q_proj(z).reshape(-1, 24, 128)).contiguous()
        k = att.k_norm(att.k_proj(z).reshape(-1, 4, 128)).contiguous()
        wide = (layer+1) % 4 == 0
        low = start if wide else local
        assert (t-low+1).sum() == count[layer, 0]
        sums.append(team.rolling(q.cpu().numpy(), k.cpu().numpy(), low, 16))
        Q.append(q[qm].cpu().numpy())
        K.append(k[kn].cpu().numpy())
        if layer == 19:
            break
        out = attention(team.rotate(q, c, s), team.rotate(k, c, s),
                        att.v_proj(z).reshape(-1, 4, 128), edges, wide,
                        alibi if not wide else None)
        h = h + att.o_proj(out*torch.sigmoid(att.g_proj(z)))
        h = h + block.mlp(block.mlp_norm(h))
    assert np.isfinite(sums).all()
    return dict(q=np.stack(Q, 1), k=np.stack(K, 1), sums=np.stack(sums), count=count, edges=edges)


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(fields.split())
        w.writerows(rows)


def export(output, kind, theta, mscale, info):
    total = np.zeros((20, 24, 304), dtype=np.float64)
    counts = np.zeros((20, 2), dtype=np.int64)
    corpus = {}
    corpus_counts = {}
    for j, (source, row) in enumerate(team.schedule()[:32]):
        with np.load(output/f"row_{j:03d}.npz", allow_pickle=False) as data:
            assert str(data["source"]) == source and int(data["row"]) == row
            total += data["sums"]
            counts += data["count"]
            corpus.setdefault(source, np.zeros_like(total))[:] += data["sums"]
            corpus_counts.setdefault(source, np.zeros_like(counts))[:] += data["count"]
    assert counts[:, 0].tolist() == [658159463 if (l+1)%4 == 0 else 195817384 for l in range(20)]
    fields = "model layer head kv_head i theta A B mean_C C a rho n_pairs C_effective C_logit"

    def records(sums, count):
        values = sums/count[:, None, 0, None]
        A, B, mean_C = values[..., :16], values[..., 16:32], values[..., 32:48]
        C = np.hypot(A, B)
        phi = np.arctan2(B, A)
        a = np.where(C == 0, np.nan, np.where(phi > 0, phi, phi+2*np.pi)/theta)
        rho = np.divide(C, mean_C, out=np.full_like(C, np.nan), where=mean_C != 0)
        assert np.nanmax(rho) <= 1+1e-10
        for l, h, i in np.ndindex(20, 24, 16):
            z = l, h, i
            clean = lambda x: float(x) if math.isfinite(x) else "NA"
            yield [kind, l+1, h, h//6, i, theta[i], A[z], B[z], mean_C[z], C[z],
                   clean(a[z]), clean(rho[z]), int(count[l, 0]), mscale**2*C[z], mscale**2*C[z]/math.sqrt(128)]

    all_rows = list(records(total, counts))
    write_csv(output/"rope.csv", fields, all_rows)
    by_source = [[source, *r] for source in corpus for r in records(corpus[source], corpus_counts[source])]
    write_csv(output/"by_source.csv", "source "+fields, by_source)
    info.update(rows=32, input_tokens=32*16384, coefficients=7680,
                visible_pairs_per_head=counts[:, 0].tolist(), status="completed")
    (output/"metadata.json").write_text(json.dumps(info, indent=2)+"\n")
    return all_rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan", type=Path, default=ROOT/"plan.json")
    p.add_argument("--output", type=Path, required=True)
    opts = p.parse_args()
    plan = json.loads(opts.plan.read_text())
    opts.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda")
    checks = dict(attention=check_attention(device), reducer=team.dense_test())
    print("PREFLIGHT PASSED", json.dumps(checks), flush=True)
    xs, meta = team.dataset(team.VAL)
    pairs = team.samples(xs, team.TOKENIZER)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    plan.update(job_id=os.environ.get("SLURM_JOB_ID"), commit=commit, gpu=torch.cuda.get_device_name(), checks=checks,
                validation_sha256={k: meta[k]["sha256"] for k in xs},
                code_link=f"https://github.com/Liyikang626/llm_project/blob/{commit}/experiments/rope_swa/rope08_frequency_audit/measure.py")
    (opts.output/"plan.json").write_text(json.dumps(plan, indent=2))
    import swanlab
    run = swanlab.init(workspace="liyikang24", project="llm_from_scratch",
        name="rope08-C-a-rho-"+os.environ.get("SLURM_JOB_ID", "local"), mode="online", on_online_error="offline",
        config=plan, log_dir=str(opts.output/"swanlog"))
    (opts.output/"swanlab.json").write_text(json.dumps(dict(url=str(getattr(run, "url", None)))))
    started = time.monotonic()
    try:
        for mi, (kind, checkpoint) in enumerate(plan["checkpoints"].items()):
            out = opts.output/kind
            out.mkdir()
            net = load(kind, checkpoint, device)
            theta = net.rotary_emb.inv_freq.cpu().numpy().astype(np.float64)
            mscale = getattr(net.rotary_emb, "mscale", 1.)
            (out/"pairs.json").write_text(json.dumps([{k: v for k, v in pair.items() if not k.endswith("_context")} for pair in pairs]))
            with Path(checkpoint).open("rb") as f:
                digest = hashlib.file_digest(f, "sha256").hexdigest()
            info = dict(kind=kind, checkpoint=checkpoint, checkpoint_sha256=digest, theta=theta.tolist(),
                mscale=mscale, qk_precision="FP32, TF32 disabled", accumulation="FP64 exact visible-pair rolling reducer",
                global_layers=[4, 8, 12, 16, 20], swa_max_distance=512,
                coefficient_definition="C from QK-Norm-before-RoPE; C_effective = mscale^2*C; C_logit = C_effective/sqrt(128)",
                phase_definition="a=atan2_positive(B,A)/actual_theta; rho=C/E[hypot(A_pair,B_pair)]",
                validation_sha256=plan["validation_sha256"], commit=commit)
            (out/"metadata.json").write_text(json.dumps(info, indent=2))
            for j, (source, row) in enumerate(team.schedule()[:32]):
                t0 = time.monotonic()
                chosen = [r for r in pairs if r["source"] == source and r["row"] == row]
                arrays = forward(net, xs[source][row], chosen, kind)
                temporary = out/f"row_{j:03d}.tmp.npz"
                np.savez(temporary, **arrays, source=source, row=row,
                         ids=np.array([r["pair_id"] for r in chosen], dtype="U4"))
                temporary.replace(out/f"row_{j:03d}.npz")
                seconds = time.monotonic()-t0
                swanlab.log({kind+"/completed_rows": j+1, kind+"/row_seconds": seconds,
                             kind+"/input_tokens": (j+1)*16384}, step=mi*32+j+1)
                print(json.dumps(dict(model=kind, row_order=j, source=source, row=row, seconds=seconds)), flush=True)
            export(out, kind, theta, mscale, info)
            del net
            torch.cuda.empty_cache()
        swanlab.log({"summary/completed": 1, "summary/models": 3, "summary/wall_seconds": time.monotonic()-started}, step=97)
        (opts.output/"completed.json").write_text(json.dumps(dict(status="completed", models=3, seconds=time.monotonic()-started)))
    except BaseException:
        swanlab.log({"summary/completed": 0, "summary/failed": 1})
        raise
    finally:
        swanlab.finish()


if __name__ == "__main__":
    with torch.inference_mode():
        main()
