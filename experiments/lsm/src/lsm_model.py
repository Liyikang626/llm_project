"""Assignment 3 0.1B packed training model. A/B are attention-only controls.

No second target shift here. data.construct_inputs_and_targets already handles
the shift, EOD and row ends. Positions and recurrent resets share cu_seqlens.
"""

import math
from dataclasses import replace
import torch
from torch import nn
import torch.nn.functional as F

if __package__:
    from .model_01b_optimized import Transformer, model_args_01b
    from .model_08b_optimized import _packed_projection, attention_gate, gated_output_projection
else:
    from model_01b_optimized import Transformer, model_args_01b
    from model_08b_optimized import _packed_projection, attention_gate, gated_output_projection

HALVES = (32.0, 256.0, 2048.0)
GLOBAL = (2, 3, 5, 6)
VARIANTS = {"A": "assignment3", "B": "spread", "C": "parallel", "D": "lsm-v2"}


def phase_args(dtype=torch.bfloat16, *, tiny=False, pad=False):
    args = model_args_01b("partial", dtype=dtype, pad_lm_head=pad)
    if tiny:  # keep all heads and stages, shrink widths for integration tests
        args = replace(args, vocab_size=137, embed_dim=96, inter_dim=256, head_dim=16, rope_dim=4)
    return args


def rms(x):
    return (x.float().square().mean(-1, keepdim=True) + 1e-6).sqrt()


def unit(x):
    return x.float() / rms(x)


def contrast(x, y):
    return (x - y) / (x.square().mean(-1, keepdim=True) + y.square().mean(-1, keepdim=True) + 1e-6).sqrt()


def scan(log_a, values, starts, chunk=64):
    """Segmented affine scan. Local triangular blocks, then a parallel prefix
    of block summaries. Storage is linear in T at fixed block size.
    log_a[B,T,4] is the natural log of the retention factor (before reset).
    values[B,T,4,H] includes the matched medium-timescale reference.
    """
    B, T, N, H = values.shape
    c = min(chunk, T)
    pad = (-T) % c
    with torch.autocast(device_type=values.device.type, enabled=False):
        # [batch, blocks, filters, rows in block, ...]
        a = F.pad(log_a.float(), (0, 0, 0, pad)).view(B, -1, c, N).transpose(2, 3)
        v = F.pad(values.float(), (0, 0, 0, 0, 0, pad)).view(B, -1, c, N, H).transpose(2, 3)
        reset = F.pad(starts, (0, pad)).view(B, -1, 1, c).cumsum(-1)
        prefix = a.cumsum(-1)
        carry = prefix.masked_fill(reset != 0, -torch.inf).exp()
        i = torch.arange(c, device=values.device)
        visible = (i[:, None] >= i[None, :]) & (reset[..., None] == reset[..., None, :])
        decay = (prefix[..., None] - prefix[..., None, :]).masked_fill(~visible, -torch.inf)
        weight = decay.exp() * (-torch.expm1(a)).unsqueeze(-2)
        numer = weight @ v
        mass = weight.sum(-1, keepdim=True)
        # Compose summaries (s,b) with (p,q) as (s*p, b+s*q). A reset
        # zeroes propagation across its boundary, never the new write.
        s = carry[..., -1:]
        b = torch.cat((numer[..., -1, :], mass[..., -1, :]), -1)
        offset = 1
        while offset < b.size(1):
            b = torch.cat((b[:, :offset], b[:, offset:] + s[:, offset:] * b[:, :-offset]), 1)
            s = torch.cat((s[:, :offset], s[:, offset:] * s[:, :-offset]), 1)
            offset *= 2
        prior = torch.cat((torch.zeros_like(b[:, :1]), b[:, :-1]), 1).unsqueeze(-2)
        numer = numer + carry.unsqueeze(-1) * prior[..., :H]
        mass = mass + carry.unsqueeze(-1) * prior[..., H:]
        return (numer / mass.clamp_min(1e-12)).transpose(2, 3).reshape(B, -1, N, H)[:, :T]


def _replace_linear(module, name, weight):
    # Take rows of the original draw, including for the two adapters. Shapes
    # change only AFTER constructing the original six layers from the same seed.
    out, inp = weight.shape
    proj = nn.Linear(inp, out, device="meta", bias=False)
    proj.weight = nn.Parameter(weight.detach().clone().contiguous())
    setattr(module, name, proj)


def convert_attention(attn):
    h = attn.head_dim
    q, k = attn.q_proj.weight, attn.k_proj.weight
    # Assignment 3 groups are contiguous. Preserve original rows 0:6 and
    # 9:12 for attention, use 6:9 for S. K and V group 2 follow S.
    _replace_linear(attn, "q_proj", torch.cat((q[: 6 * h], q[9 * h :])))
    _replace_linear(attn, "k_proj", torch.cat((k[: 2 * h], k[3 * h :])))
    _replace_linear(attn, "ctrl_q", q[6 * h : 8 * h])
    _replace_linear(attn, "ctrl_k", k[2 * h : 3 * h])
    back, cue = q[8 * h : 9 * h].chunk(2, dim=1)
    _replace_linear(attn, "feedback", back)
    _replace_linear(attn, "cue_proj", cue.reshape(3 * h, h))


def _attend(q, k, v, cu, maxlen, docs, global_read):
    """Course FA3 on CUDA. The CPU fallback also handles packed documents."""
    B, T, n, h = q.shape
    if q.is_cuda:
        from flash_attn_interface import flash_attn_varlen_func

        y = flash_attn_varlen_func(
            q.flatten(0, 1).contiguous(),
            k.flatten(0, 1).contiguous(),
            v.flatten(0, 1).contiguous(),
            cu_seqlens_q=cu,
            cu_seqlens_k=cu,
            max_seqlen_q=maxlen,
            max_seqlen_k=maxlen,
            seqused_q=None,
            seqused_k=None,
            causal=True,
            window_size=(-1, -1) if global_read else (512, 0),
        )
        return (y[0] if isinstance(y, tuple) else y).reshape(B, T, n, h)
    parts = []
    for start in range(0, T, 256):
        end = min(T, start + 256)
        left = 0 if global_read else max(0, start - 512)
        dist = (
            torch.arange(start, end, device=q.device)[:, None]
            - torch.arange(left, end, device=q.device)[None, :]
        )
        mask = (dist >= 0) & (docs[:, start:end, None] == docs[:, None, left:end])
        if not global_read:
            mask = mask & (dist <= 512)
        part = F.scaled_dot_product_attention(
            q[:, start:end].transpose(1, 2),
            k[:, left:end].transpose(1, 2).repeat_interleave(3, 1),
            v[:, left:end].transpose(1, 2).repeat_interleave(3, 1),
            attn_mask=mask[:, None],
        )
        parts.append(part.transpose(1, 2))
    return torch.cat(parts, 1)


def _rotate(x, angles):
    # Use Assignment 3's split-half partial RoPE and its 100000 base.
    cos, sin = (a.unsqueeze(2) for a in angles)
    h = cos.size(-1)
    l, r = x[..., :h], x[..., h : 2 * h]
    return torch.cat((l * cos - r * sin, r * cos + l * sin, x[..., 2 * h :]), -1).to(x.dtype)


def _intervene(y, branch, action, trace):
    # On an exchange, every layer receives the paired example's unmodified
    # activation, never an already-swapped activation of an earlier layer.
    if trace is not None and action is None:
        trace[branch] = y.detach()

    if action == "drop_" + branch:
        return torch.zeros_like(y)
    if action == "swap_" + branch:
        return trace[branch].roll(1, 0)
    return y


def _state(
    attn, q_ctrl, k_ctrl, candidate, q_read, previous, starts, coupled, action, observe, layer, trace
):
    B, T, h = candidate.shape
    q = unit(q_ctrl.reshape(B, T, 4, h // 2))
    k, ke = unit(k_ctrl.reshape(B, T, 2, h // 2)).unbind(2)
    u = (q[:, :, :3] * k.unsqueeze(2)).sum(-1) / math.sqrt(h // 2)
    ue = (q[:, :, 3] * ke).sum(-1) / math.sqrt(h // 2)
    # In C, both adapters are active and parameter-matched but strictly
    # intra-branch. No explicit S -> R or previous R -> S edge.
    source = previous if coupled else torch.cat((q_ctrl, candidate), -1)
    if trace is not None and action is None and coupled:
        trace["ms"] = source.detach()
    if action == "swap_ms":
        source = trace["ms"].roll(1, 0)
    v = candidate.float()
    if action in ("cut_ms", "cut_both"):
        p = torch.zeros_like(v)
    else:
        p = unit(attn.feedback(unit(source).to(candidate.dtype)))
    c = (unit(v) * p).sum(-1) / math.sqrt(h)
    event = torch.sigmoid(2 * ue - 8 + c.tanh())
    delta_t = torch.exp2(u.tanh())
    log_a = -math.log(2) * delta_t / u.new_tensor(HALVES)
    log_a = log_a + torch.log1p(-event.unsqueeze(-1) * u.new_tensor((0.5, 0.125, 0.0)))
    corrected = v + 0.25 * c.sigmoid().unsqueeze(-1) * rms(v) * p
    all_s = scan(
        torch.cat((log_a, log_a[:, :, 1:2]), -1), torch.stack((corrected, corrected, v, v), 2), starts
    )
    s = all_s[:, :, :3]
    if coupled:
        f, m, l, ref = all_s.unbind(2)
        features = torch.stack((contrast(f, m), contrast(ref, l), unit(l)), 2)
    else:
        features = unit(q_read)
    # Three independently trained H x H maps, in a single Muon parameter.
    weights = attn.cue_proj.weight.reshape(3, h, h)
    b = torch.einsum("btnj,nij->btni", features.to(candidate.dtype), weights).float()
    b = b / rms(b).clamp_min(1.0)
    if trace is not None and action is None and coupled:
        trace["sm"] = b.detach()
    if coupled and action in ("swap_sm", "swap_S"):
        b = trace["sm"].roll(1, 0)
    if observe is not None:
        observe(layer, log_a, event, delta_t, s, b if coupled else None)
    if action not in ("cut_sm", "cut_both") and not (coupled and action == "drop_S"):
        q_read = (unit(q_read.float() + 0.25 * b) * rms(q_read)).to(q_read.dtype)
    return _intervene(s.to(candidate.dtype), "S", action, trace), q_read


class PhaseModel(Transformer):
    """Same backbone, embeddings, RMSNorm, output gates, SwiGLU and LM head."""

    def __init__(self, args, variant):
        if variant not in VARIANTS:
            raise ValueError(variant)
        super().__init__(args)
        self.variant = variant
        self.logical_parameters = (
            sum(p.numel() for p in self.parameters())
            - (self.lm_head.weight.shape[0] - args.vocab_size) * args.embed_dim
        )
        if variant in ("C", "D"):
            for layer in self.layers[1:]:
                convert_attention(layer.attn)
        physical = sum(p.numel() for p in self.parameters())
        if (
            physical
            != self.logical_parameters + (self.lm_head.weight.shape[0] - args.vocab_size) * args.embed_dim
        ):
            raise RuntimeError("Conversion changed the parameter budget")

    def _attention(self, i, attn, x, cu, maxlen, docs, starts, angles, previous, action, observe, trace):
        B, T, _ = x.shape
        h = attn.head_dim
        hybrid = hasattr(attn, "ctrl_q")
        full = (i == 4) if self.variant == "A" else (i in GLOBAL)
        n_local = (0 if full else 12) if self.variant == "A" else (6 if hybrid else 9)
        projections = [attn.q_proj, attn.k_proj, attn.v_proj, attn.g_proj]
        if hybrid:
            projections += [attn.ctrl_q, attn.ctrl_k]
        packed = _packed_projection(x, torch.cat([p.weight for p in projections]))
        q, k, v, g, *ctrl = packed.split([p.weight.size(0) for p in projections], -1)
        v = v.reshape(B, T, 4, h)
        q = attn.q_norm(q.reshape(B, T, -1, h))
        k = attn.k_norm(k.reshape(B, T, -1, h))
        if hybrid:
            s, read_q = _state(
                attn,
                *ctrl,
                v[:, :, 2],
                q[:, :, 6:],
                previous,
                starts,
                self.variant == "D",
                action,
                observe,
                i,
                trace,
            )
            q = torch.cat((q[:, :, :6], read_q), 2)
            v = torch.cat((v[:, :, :2], v[:, :, 3:]), 2)
        q, k = _rotate(q, angles), _rotate(k, angles)
        if not full or not n_local:
            y = _attend(q, k, v, cu, maxlen, docs, full)
            y = _intervene(y, "M" if full else "L", action, trace)
            if hybrid:
                y = torch.cat((y[:, :, :6], s, y[:, :, 6:]), 2)
        else:
            n = n_local
            local = _attend(q[:, :, :n], k[:, :, : n // 3], v[:, :, : n // 3], cu, maxlen, docs, False)
            read = _attend(q[:, :, n:], k[:, :, n // 3 :], v[:, :, n // 3 :], cu, maxlen, docs, True)
            parts = [_intervene(local, "L", action, trace)]
            if hybrid:
                parts.append(s)
            parts.append(_intervene(read, "M", action, trace))
            y = torch.cat(parts, 2)
        y = y.flatten(2)
        # The additional feedback edge uses the gated three R heads only.
        feedback = None
        if self.variant == "D" and i < len(self.layers):
            feedback = y[:, :, -3 * h :] * g[:, :, -3 * h :].sigmoid()
        if attn._can_fuse_gate_epilogue(y, g):
            out = gated_output_projection(
                y, g, attn.o_proj.weight, direct_wgrad=getattr(attn.o_proj, "direct_wgrad_target", None)
            )
        else:
            out = attn.o_proj(attention_gate(y, g))
        return out, feedback

    def forward(
        self,
        *,
        input_ids,
        cu_seqlens=None,
        max_seqlen=None,
        intervention=None,
        observe=None,
        last_token_only=False,
        donors=None,
    ):
        actions = {None, "drop_L", "drop_M", "swap_L", "swap_M"}
        if self.variant in ("C", "D"):
            actions.update(("drop_S", "swap_S"))
        if self.variant == "D":
            actions.update(("cut_sm", "cut_ms", "cut_both", "swap_sm", "swap_ms"))
        if intervention not in actions:
            raise ValueError(f"{intervention!r} unavailable for group {self.variant}")
        B, T = input_ids.shape
        if intervention and intervention.startswith("swap_") and B < 2:
            raise ValueError("paired interventions need at least two rows")
        if intervention and intervention.startswith("swap_") and donors is None:
            donors = {}
            with torch.no_grad():
                self(
                    input_ids=input_ids,
                    cu_seqlens=cu_seqlens,
                    max_seqlen=max_seqlen,
                    donors=donors,
                    last_token_only=True,
                )
        if cu_seqlens is None:
            cu_seqlens = torch.arange(0, B * T + 1, T, dtype=torch.int32, device=input_ids.device)
        max_seqlen = T if max_seqlen is None else max_seqlen
        # Use the original Task 3 block and fused kernels on A's CUDA train path.
        # All interventions and their unmodified probe controls share one path.
        if (
            self.variant == "A"
            and input_ids.is_cuda
            and self.training
            and intervention is None
            and observe is None
            and donors is None
        ):
            return super().forward(
                input_ids=input_ids,
                cu_seqlens=cu_seqlens,
                max_seqlen=max_seqlen,
                last_token_only=last_token_only,
            )
        starts = torch.zeros(B * T, dtype=torch.bool, device=input_ids.device)
        starts[cu_seqlens[:-1].long()] = True
        starts = starts.view(B, T)
        idx = torch.arange(T, device=input_ids.device)[None, :]
        pos = idx - (idx * starts).cummax(1).values
        angles = self.rotary_emb(pos)
        docs = None if input_ids.is_cuda else starts.cumsum(1)
        x, prev = self.embed(input_ids), None
        for i, block in enumerate(self.layers, 1):
            out, prev = self._attention(
                i,
                block.attn,
                block.attn_norm(x),
                cu_seqlens,
                max_seqlen,
                docs,
                starts,
                angles,
                prev,
                intervention,
                observe,
                donors.setdefault(i, {}) if donors is not None else None,
            )
            x = x + out
            x = x + block.mlp(block.mlp_norm(x))
        return self.lm_head(self.norm(x[:, -1:] if last_token_only else x))


def load_phase_checkpoint(path, device="cpu"):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if ckpt.get("format") != "assignment3-lsm-v2-01b-v1":
        raise ValueError("Expected a Phase 1 LSM export")
    dev = torch.device(device)
    cfg = phase_args(
        torch.bfloat16 if dev.type == "cuda" else torch.float32, tiny=ckpt["training"]["tiny"]
    )
    model = PhaseModel(cfg, ckpt["variant"]).to(device=dev)
    model.load_state_dict(ckpt["model"], strict=True)
    return model.eval()
