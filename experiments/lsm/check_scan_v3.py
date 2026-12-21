"""Independent FP64 recurrence and packed-document checks for the v3 scan."""
import torch

from src.v3_scan import scan


def serial(logs, values, starts):
    l = logs.double()
    keep = (l.exp() * (~starts[..., None]))[..., None]
    write = -l.expm1()[..., None]
    n, z = 0., 0.
    states = []
    for k, w, x in zip(keep.unbind(1), write.unbind(1), values.double().unbind(1)):
        n = k * n + w * x
        z = k * z + w
        states.append(n / z)
    return torch.stack(states, dim=1)


def compute(fn, logs, value, starts, dy):
    l = logs.detach().requires_grad_()
    v = value.detach().requires_grad_()
    y = fn(l, v, starts)
    return (y.detach().float(), *torch.autograd.grad(y, (l, v), dy))


def check(device):
    worst = [0.] * 3
    for t in [1, 2, 3, 9, 63, 64, 65, 127, 255, 512]:
        logs = -torch.exp2(torch.rand(2, t, 32, device=device) * 16 - 14)
        values = torch.randn(2, t, 32, 8, device=device)
        dy = torch.randn_like(values)
        starts = torch.rand(2, t, device=device) < .08
        starts[:, 0] = True
        actual = compute(scan, logs, values, starts, dy)
        expect = compute(serial, logs, values, starts, dy)
        for i, (p, q) in enumerate(zip(actual, expect)):
            # log_keep is itself proportional to the speed. Scale its gradient
            # by log_keep to measure errors w.r.t. log(speed) at tiny rates.
            if i == 1:
                p, q = p * logs, q * logs
            worst[i] = max(worst[i], (p - q).abs().max().item())
            torch.testing.assert_close(p, q, atol=2e-5, rtol=1e-5)
        if t > 1:
            grad_err = (actual[1] - expect[1]).norm() / expect[1].norm().clamp_min(1.)
            assert grad_err.item() < 3e-6
        else:
            assert torch.equal(actual[0], values) and torch.equal(actual[2], dy)
            assert torch.count_nonzero(actual[1]).item() == 0
    print(device, "max errors (state, log-speed grad, value grad)", worst)
    t = 16384
    logs = -torch.exp2(torch.rand(1, t, 32, device=device) * 16 - 14)
    values = torch.randn(1, t, 32, 8, device=device)
    dy = torch.randn_like(values)
    starts = torch.zeros(1, t, dtype=torch.bool, device=device)
    first, end = 63, 8193
    starts[:, [0, first, end]] = True
    a = compute(scan, logs, values, starts, dy)
    outside = torch.ones_like(starts)
    outside[:, first:end] = False
    logs[outside] *= .01
    values[outside] *= -200
    dy[outside] *= -100
    b = compute(scan, logs, values, starts, dy)
    for x, y in zip(a, b):
        assert torch.isfinite(x).all() and torch.isfinite(y).all()
        assert torch.equal(x[:, first:end], y[:, first:end])
    print(device, "16384 tokens, exact forward and backward document isolation")


if __name__ == "__main__":
    torch.manual_seed(731)
    torch.set_num_threads(2)
    check("cpu")
    if torch.cuda.is_available():
        check("cuda")
