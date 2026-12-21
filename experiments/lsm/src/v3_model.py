"""Assignment 3 LSM-v3. Preserve B's GQA layout and all of the original token masks."""
import math
import torch
from torch import nn
from torch.nn import functional as F

if __package__:
    from .lsm_model import (Transformer, phase_args, _rotate, _attend, _intervene,
                             _packed_projection, gated_output_projection, attention_gate,
                             unit, rms, contrast)
    from .model_08b_optimized import USE_TILE_KERNELS, _TileSwiGLU
    from .v3_scan import scan
else:
    from lsm_model import (Transformer, phase_args, _rotate, _attend, _intervene,
                           _packed_projection, gated_output_projection, attention_gate,
                           unit, rms, contrast)
    from model_08b_optimized import USE_TILE_KERNELS, _TileSwiGLU
    from v3_scan import scan

MIXED = (2, 3, 5, 6)
VARIANTS = {"E": "narrow-b", "F": "stateless", "G": "no-read", "H": "lsm-v3"}
PARAMS = {"E": 103478016, "F": 104657664, "G": 104657664, "H": 104657664}
ACTIONS = {"drop_L", "drop_M", "swap_L", "swap_M"}
CONTROLS = {"off", "no_q", "no_k", "no_v", "no_kv", "no_ffn", "no_injection",
            "no_event", "swap_S"}


class Controller(nn.Module):
    def __init__(self, d, head, inter, dtype):
        super().__init__()
        def linear(n, k):
            return nn.Linear(n, k, bias=False, dtype=dtype)
        self.sizes = (head * 5, head * 5 // 8, inter // 16, inter // 16)
        self.input_proj = linear(d, 96)
        self.injection = linear(d, 64)
        self.read = linear(3 * head, 64)
        self.bottleneck = linear(192, 128)
        self.output = linear(128, sum(self.sizes))
        for m in (self.input_proj, self.read, self.bottleneck):
            nn.init.normal_(m.weight, std=.02)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.injection.weight)
        half = torch.exp2(1 + torch.arange(24, dtype=torch.float32)/2).view(3, 8)
        self.register_buffer("half_lives", half)
        self.register_buffer("kappa", torch.tensor([7., 3., 0.], dtype=torch.float32).view(3, 1))

    def forward(self, x, embedding, prev, starts, variant, action, trace, record):
        b, t = starts.shape
        base, speed, gate = self.input_proj(x).float().split((64, 24, 8), -1)
        if action != "no_injection":
            base = base + self.injection(embedding).float()
        # G keeps the feedback weights active, but only uses the normalized residual.
        source = x[..., :self.read.in_features] if variant == "G" else prev
        p = unit(self.read(unit(source.float()).to(x.dtype)).float().reshape(b, t, 8, 8))
        if action == "cut_read":
            p = torch.zeros_like(p)
        v = F.silu(base).reshape(b, t, 8, 8)
        score = (unit(v) * p).sum(-1) / math.sqrt(8)
        event = torch.sigmoid(gate - 3 + score.tanh())
        if action == "no_event":
            event = torch.zeros_like(event)
        corrected = v + .25 * score.sigmoid()[..., None] * rms(v) * p
        u = speed.reshape(b, t, 3, 8)
        if variant == "F":
            f, m, l = torch.sigmoid(u + self.kappa * event.unsqueeze(-2)).unsqueeze(-1).unbind(2)
            z = torch.stack((f * corrected, m * corrected, l * v), 2).reshape(b, t, 192)
            logs = delta = state = diff = None
        else:
            delta = torch.exp2(u.tanh())
            rate = delta * (1 + self.kappa * event.unsqueeze(-2))
            logs = -math.log(2.) * rate / self.half_lives
            full_logs = torch.cat((logs, logs[:, :, 1:2]), 2).reshape(b, t, 32)
            values = torch.stack((corrected, corrected, v, v), 2).reshape(b, t, 32, 8)
            all_states = scan(full_logs, values, starts).reshape(b, t, 4, 64)
            state = all_states[:, :, :3]
            fast, med, slow, ref = all_states.unbind(2)
            diff = torch.stack((contrast(fast, med), contrast(ref, slow)), 2)
            z = torch.cat((diff.flatten(2), unit(slow)), -1)
        # Swap the unperturbed donor's 192 features at every controlled layer.
        z = _intervene(z, "S", action, trace)
        z = F.silu(self.bottleneck(unit(z).to(x.dtype)).float())
        signal = self.output(unit(z).to(x.dtype))
        info = None
        if record:
            info = dict(log_a=logs, delta_t=delta, state=state, diff=diff, event=event)
        return signal.split(self.sizes, -1), info


def _film(q, k, v, h, ctrl, action, info):
    before = torch.cat((q[..., -3*h:], k[..., -h:], v[..., -h:]), dim=-1)
    beta, gamma, gate, up = ctrl
    gamma = .25 * gamma.tanh()
    new = (before.unflatten(-1, (-1, 8)) * (1 + gamma.unsqueeze(-1))).flatten(-2)
    new = new + .10 * beta.tanh()
    if action in ("no_q", "no_k", "no_v", "no_kv"):
        a, b = {"no_q": (0, 3*h), "no_k": (3*h, 4*h), "no_v": (4*h, 5*h),
                "no_kv": (3*h, 5*h)}[action]
        new = torch.cat((new[..., :a], before[..., a:b], new[..., b:]), -1)
    out = tuple(torch.cat((x[..., :-y.size(-1)], y), -1)
                for x, y in zip((q, k, v), new.split((3*h, h, h), -1)))
    shift = .10 * torch.cat((gate, up), dim=-1).tanh()
    if info is not None:
        info.update(qkv_before=before, qkv_after=new, ffn_shift=shift)
    return *out, shift


def _conditioned_mlp(mlp, x, shift):
    packed = _packed_projection(x, torch.cat((mlp.gate_proj.weight, mlp.up_proj.weight), 0))
    width = packed.size(-1) // 2
    packed = (packed.unflatten(-1, (-1, 16)) + shift.unsqueeze(-1)).flatten(-2)
    if (USE_TILE_KERNELS and packed.is_cuda and packed.dtype == torch.bfloat16
            and packed.is_contiguous() and width % 64 == 0):
        flat = _TileSwiGLU.apply(packed.view(-1, 2 * width))
        hidden = flat.view(*packed.shape[:-1], width)
    else:
        gate, up = packed.chunk(2, -1)
        hidden = (gate * gate.sigmoid()) * up
    return mlp.down_proj(hidden)


class V3Model(Transformer):
    def __init__(self, args, variant):
        if variant not in VARIANTS:
            raise ValueError(variant)
        super().__init__(args)
        self.variant = variant
        inter = args.inter_dim - args.head_dim
        self.controllers = nn.ModuleDict()
        for i in MIXED:
            mlp = self.layers[i-1].mlp
            for layer in (mlp.gate_proj, mlp.up_proj):
                layer.weight = nn.Parameter(layer.weight.detach()[:inter].clone())
            mlp.down_proj.weight = nn.Parameter(mlp.down_proj.weight.detach()[:, :inter].contiguous())
            if variant != "E":
                self.controllers[str(i)] = Controller(args.embed_dim, args.head_dim, inter,
                                                     self.embed.weight.dtype)
        pad = (self.lm_head.weight.size(0) - args.vocab_size) * args.embed_dim
        self.logical_parameters = sum(p.numel() for p in self.parameters()) - pad
        if args.vocab_size == 32801 and self.logical_parameters != PARAMS[variant]:
            raise RuntimeError("LSM-v3 budget mismatch")

    def forward(self, *, input_ids, cu_seqlens=None, max_seqlen=None, intervention=None,
                observe=None, donors=None, last_token_only=False):
        action = intervention
        allowed = ACTIONS | (CONTROLS if self.variant != "E" else set())
        if self.variant in ("F", "H"):
            allowed = allowed | {"cut_read"}
        if action is not None and action not in allowed:
            raise ValueError(f"invalid intervention {action} on {self.variant}")
        b, t = input_ids.shape
        if action and action.startswith("swap_"):
            if b != 2:
                raise ValueError("swaps require a pair of rows")
            if donors is None:
                donors = {}
                with torch.no_grad():
                    self(input_ids=input_ids, cu_seqlens=cu_seqlens, max_seqlen=max_seqlen,
                         donors=donors, last_token_only=True)
        if cu_seqlens is None:
            cu_seqlens = torch.arange(0, b*t+1, t, dtype=torch.int32, device=input_ids.device)
        longest = t if max_seqlen is None else max_seqlen
        starts = torch.zeros(b*t, dtype=torch.bool, device=input_ids.device)
        starts[cu_seqlens[:-1].long()] = True
        starts = starts.view(b, t)
        idx = torch.arange(t, device=input_ids.device)[None, :]
        angles = self.rotary_emb(idx - (idx * starts).cummax(1).values)
        docs = None if input_ids.is_cuda else starts.cumsum(1)
        h = self.embed(input_ids)
        controlled = self.variant != "E" and action != "off"
        emb = unit(h.float()).to(h.dtype) if controlled else None
        prev = None
        for i, block in enumerate(self.layers, 1):
            attn, x = block.attn, block.attn_norm(h)
            hd = attn.head_dim
            trace = donors.setdefault(i, {}) if donors is not None else None
            packed = _packed_projection(x, torch.cat([p.weight for p in (
                attn.q_proj, attn.k_proj, attn.v_proj, attn.g_proj)]))
            q, k, v, g = packed.split((12*hd, 4*hd, 4*hd, 12*hd), -1)
            shift = None
            if controlled and i in MIXED:
                ctrl, info = self.controllers[str(i)](x, emb, prev, starts, self.variant, action,
                                                       trace, observe is not None)
                q, k, v, shift = _film(q, k, v, hd, ctrl, action, info)
                if observe is not None:
                    observe(i, **info)
            q = _rotate(attn.q_norm(q.reshape(b, t, 12, hd)), angles)
            k = _rotate(attn.k_norm(k.reshape(b, t, 4, hd)), angles)
            v = v.reshape(b, t, 4, hd)
            if i in MIXED:
                loc = _attend(q[:, :, :9], k[:, :, :3], v[:, :, :3], cu_seqlens, longest, docs, False)
                read = _attend(q[:, :, 9:], k[:, :, 3:], v[:, :, 3:], cu_seqlens, longest, docs, True)
                y = torch.cat((_intervene(loc, "L", action, trace),
                               _intervene(read, "M", action, trace)), 2)
            else:
                y = _intervene(_attend(q, k, v, cu_seqlens, longest, docs, False),
                               "L", action, trace)
            y = y.flatten(2)
            if controlled and self.variant != "G" and i in (1, 2, 3, 5):
                prev = y[..., -3*hd:] * g[..., -3*hd:].sigmoid()
            if attn._can_fuse_gate_epilogue(y, g):
                out = gated_output_projection(y, g, attn.o_proj.weight,
                                               direct_wgrad=getattr(attn.o_proj, "direct_wgrad_target", None))
            else:
                out = attn.o_proj(attention_gate(y, g))
            h = h + out
            m = block.mlp_norm(h)
            if shift is not None and action != "no_ffn":
                h = h + _conditioned_mlp(block.mlp, m, shift)
            else:
                h = h + block.mlp(m)
        return self.lm_head(self.norm(h[:, -1:] if last_token_only else h))


def load_v3_checkpoint(path, device="cpu"):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if ck["format"] != "assignment3-lsm-v3-01b-v1":
        raise ValueError("Not an LSM-v3 checkpoint")
    dev = torch.device(device)
    cfg = phase_args(torch.bfloat16 if dev.type == "cuda" else torch.float32,
                     tiny=ck["training"]["tiny"])
    model = V3Model(cfg, ck["variant"]).to(device=dev)
    model.load_state_dict(ck["model"], strict=True)
    return model.eval()
