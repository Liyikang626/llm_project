"""CPU preflight for B08. Keep the real layer/head dimensions and shrink the residual stream."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / "train"))
from data import iter_train_microbatches
from model_b08 import model_args_b08, Transformer
from window_bias import LAYERS, tables


def check_model():
    args = model_args_b08("B08")
    assert (args.n_layers, args.embed_dim, args.inter_dim, args.vocab_size, args.num_attention_heads,
            args.num_key_value_heads, args.head_dim, args.rope_dim, args.rope_theta, args.bias_mode
            ) == (20, 1536, 4096, 32801, 24, 4, 128, 32, 100000, "B08")
    assert LAYERS == tuple(i for i in range(1, 21) if i % 4)
    small = replace(args, embed_dim=24, inter_dim=48, vocab_size=64)
    net = Transformer(small)
    eta = net.bias_params
    assert eta.dtype == torch.float32 and eta.shape == (15, 24, 1)
    assert eta.requires_grad and not eta.count_nonzero() and net.local_pairs == 8
    ids = torch.arange(13)[None]
    theta = torch.tensor([100000 ** (-i/16) for i in range(16)])
    angle = ids[..., None] * theta
    slopes = torch.tensor([2 ** (-(i+1)/2) for i in range(16)]
                          + [2 ** (-(2*i+1)/4) for i in range(8)])
    for bias in tables("B08", eta, slopes, 514):
        torch.testing.assert_close(bias[:, 512], -512*slopes)
        assert not bias[:, 0].count_nonzero()

    seen = []
    def capture(block, inputs, kwargs):
        seen.append((kwargs["position_embeddings"], kwargs["power_bias"]))
    handles = [layer.register_forward_pre_hook(capture, with_kwargs=True) for layer in net.layers]
    logits = net(input_ids=ids)
    for handle in handles:
        handle.remove()
    assert len(seen) == 20
    for layer, ((cos, sin), bias) in enumerate(seen, start=1):
        n = 8 if layer % 4 else 16
        torch.testing.assert_close(cos[..., :n], angle[..., :n].cos())
        torch.testing.assert_close(sin[..., :n], angle[..., :n].sin())
        assert cos.shape == sin.shape == angle.shape
        if n == 8:
            assert (cos[..., 8:] == 1).all() and not sin[..., 8:].count_nonzero()
            torch.testing.assert_close(bias, -slopes[:, None] * ids)
        else:
            assert bias is None
        if layer in (1, 4):
            # Verify split-half coordinates directly on both Q and K.
            attn = net.layers[layer-1].attn
            qk = torch.randn(1, ids.numel(), (24 + 4)*128)
            with torch.no_grad():
                rotated = attn._eager_qk_norm_rope(qk, cos, sin)
                plain = attn._eager_qk_norm_rope(qk, torch.ones_like(cos), torch.zeros_like(sin))
                for got, x in zip(rotated, plain):
                    y = x.clone()
                    c, s = angle[..., :n].cos(), angle[..., :n].sin()
                    y[..., :n] = x[..., :n]*c - x[..., 16:16+n]*s
                    y[..., 16:16+n] = x[..., 16:16+n]*c + x[..., :n]*s
                    torch.testing.assert_close(got, y)
    (logits * torch.randn_like(logits)).mean().backward()
    assert eta.grad is not None and torch.isfinite(eta.grad).all() and eta.grad.count_nonzero() == 360
    with torch.no_grad():
        eta.add_(eta.grad, alpha=-0.1)
        assert eta.count_nonzero() == 360
        restored = Transformer(small)
        restored.load_state_dict(net.state_dict(), strict=True)
        torch.testing.assert_close(restored.bias_params, eta, rtol=0, atol=0)
        torch.testing.assert_close(restored(input_ids=ids), net(input_ids=ids), rtol=0, atol=0)
    print("B08 CPU passed: 15 truncated SWA, 5 full global, Q/K split-half, 360 slope gradients and reload")


def check_resume_sampler():
    with TemporaryDirectory() as tmp:
        for j, name in enumerate(("climbmix", "megamath-web-pro", "swallowcode-v2")):
            folder = Path(tmp)/name/"train"
            folder.mkdir(parents=True)
            for k in range(2):
                samples = np.arange(8*64+1, dtype="<u2") + 2048*j + 1024*k
                samples[::13] = 32770
                samples.tofile(folder/f"part-{k:03}.bin")
        for rank in range(8):
            def read(step):
                return list(iter_train_microbatches(tmp, 8, 2*3, rank, 8, seed=42, start_round=2*step))
            original = read(0)
            assert len(original) == 12
            for step in (1, 2, 3):
                resumed = read(step)
                assert len(resumed) == 4*(3-step)
                for (a, y), (b, z) in zip(original[4*step:], resumed):
                    assert torch.equal(y, z) and a["max_seqlen"] == b["max_seqlen"]
                    assert all(torch.equal(a[key], b[key]) for key in ("input_ids", "cu_seqlens"))
    print("B08 sampler passed: 8 ranks, 4 microbatches per step, exact resume after each step")


if __name__ == "__main__":
    assert __debug__
    torch.set_num_threads(1)
    torch.manual_seed(42)
    check_model()
    check_resume_sampler()
