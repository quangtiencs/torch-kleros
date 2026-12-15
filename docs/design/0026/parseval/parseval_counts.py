"""Draft design 0026: Parseval's identity for the Poisson and negative binomial RPS.

The binomial form (binomial/proto.py) with the characteristic function of each family:
for X >= 0 on the integers with pgf G, sum_k (F(k) - 1{m <= k})^2 =
(1/pi) int_0^pi |G(e^{i theta}) - e^{i m theta}|^2 / (4 sin^2(theta/2)) d theta.

Poisson: rho = exp(-2 lam s2), psi = (lam - m) theta + lam (sin theta - theta).
NB (mean mu, shape r, b = mu / r): rho = (1 + 4 b (1 + b) s2)^(-r/2),
psi = (mu - m) theta + r g(theta), g = atan2(b sin theta, 1 + 2 b s2) - b theta,
g by a rotation with relative accuracy where b theta < 1.

Compared with the float64 forms of counts/forms.py (exact cdf; 1e-12 against 60 digits).
"""

import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parents[1] / "counts"))
import forms  # noqa: E402

from kleros._math import sin_minus_x as _sin_minus_x  # noqa: E402

F64, F32 = torch.float64, torch.float32
NODES = {F32: 24, F64: 40}
TAIL = {F32: 20.0, F64: 37.0}


def _nodes(nodes, like):
    om = [(j + 0.5) * (math.pi / 2) / nodes for j in range(nodes)]
    tan = torch.tensor([math.tan(o) for o in om], dtype=like.dtype)
    w = torch.tensor([1 / math.sin(o) ** 2 for o in om], dtype=like.dtype)
    return tan, w


def rps(mu, var, scale_exp, log_rho_fn, residual_fn, y, nodes=None, tail=None, c_extra=None):
    """Generic Parseval RPS on [0, inf); scale_exp: the exponential scale of the upper tail."""
    dt = mu.dtype
    nodes = nodes or NODES[dt]
    tail = tail or TAIL[dt]
    with torch.no_grad():
        h = tail * scale_exp + torch.sqrt((tail * scale_exp) ** 2 + 2 * tail * var)
        hi = torch.floor(mu + h)
        lo = torch.minimum(torch.clamp(torch.ceil(mu - h), min=0.0), hi)
        sd = torch.sqrt(var)
        c = torch.clamp(2 / sd, max=1.0)
        if c_extra is not None:
            c = torch.minimum(c, c_extra)
    yc = torch.minimum(torch.maximum(y, lo), hi)
    extra = (y - yc).abs()
    m = torch.floor(yc)
    t = (yc - m)[..., None]
    tan, w = _nodes(nodes, mu)
    tt = c[..., None] * tan
    th = 2 * torch.atan(tt)
    s2 = tt * tt / (1 + tt * tt)
    log_rho = log_rho_fn(s2)
    rho, gap = torch.exp(log_rho), -torch.expm1(log_rho)
    psi = (mu - m)[..., None] * th + residual_fn(th, s2)
    base = gap * gap
    n0 = base + 4 * rho * torch.sin(psi / 2) ** 2
    n1 = base + 4 * rho * torch.sin((psi - th) / 2) ** 2
    return (((1 - t) * n0 + t * n1) * w).sum(-1) / (4 * nodes * c) + extra


def poisson(lam, y, **kw):
    return rps(
        lam, lam, 1 / 3 + 0 * lam,
        lambda s2: -2 * lam[..., None] * s2,
        lambda th, s2: lam[..., None] * _sin_minus_x(th),
        y, **kw,
    )


def _nb_g(b, th, s2):
    """g = atan2(b sin th, 1 + 2 b s2) - b th, relative accuracy for b th < 1."""
    bt = b * th
    x = 1 + 2 * b * s2
    direct = torch.atan2(b * torch.sin(th), x) - bt
    small = bt < 1
    bts = torch.where(small, bt, torch.zeros_like(bt))
    sh = torch.sin(bts / 2)
    num = -bts * (2 * sh * sh + 2 * b * s2) + b * _sin_minus_x(th) * torch.cos(bts) - _sin_minus_x(
        bts
    ) * x
    den = x * torch.cos(bts) + b * torch.sin(th) * torch.sin(bts)
    rot = torch.atan2(num, den)
    return torch.where(small, rot, direct)


def nb(mu, r, y, **kw):
    b = mu / r
    var = mu * (1 + b)
    return rps(
        mu, var, (1 + b),
        lambda s2: -(r[..., None] / 2) * torch.log1p(4 * (b * (1 + b))[..., None] * s2),
        lambda th, s2: r[..., None] * _nb_g(b[..., None], th, s2),
        y, c_extra=1 / (b + 0.5), **kw,
    )


def grid(seed=0, rows=3000):
    g = torch.Generator().manual_seed(seed)
    out = []
    for log_mu in (-6, -3, -1, 0, 1, 2, 3, 4, 6):
        for log_r in (None, -2, -1, 0, 1, 3, 6):
            mu = torch.full((rows,), 10.0**log_mu, dtype=F64)
            r = None if log_r is None else torch.full((rows,), 10.0**log_r, dtype=F64)
            var = mu if r is None else mu * (1 + mu / r)
            z = torch.randn(rows, generator=g, dtype=F64) * 3
            y = torch.clamp(torch.round(mu + z * var.sqrt()), min=0)
            y[: rows // 10] = 0
            out.append((log_mu, log_r, mu, r, y))
    return out


def main():
    worst = {}
    for log_mu, log_r, mu, r, y in grid():
        if r is None:
            ref = forms.crps_poisson(mu, y, cdf="exact")
            f64, f32 = poisson(mu, y), poisson(mu.float(), y.float())
        else:
            ref = forms.crps_nb(mu, r, y, cdf="exact")
            f64, f32 = nb(mu, r, y), nb(mu.float(), r.float(), y.float())
        var = mu if r is None else mu * (1 + mu / r)
        floor = torch.maximum(ref, 1e-3 * var.sqrt())
        e64 = ((f64 - ref).abs() / floor).max().item()
        e32 = ((f32.double() - ref).abs() / floor).max().item()
        neg = int((f32 < 0).sum()) + int((~torch.isfinite(f32)).sum())
        print(f"mu=1e{log_mu:>2} r={'Poisson' if log_r is None else f'1e{log_r}':>7}: "
              f"f64 {e64:.1e}  f32 {e32:.1e}  bad {neg}", flush=True)
        key = "Poisson" if r is None else "NB"
        worst[key] = max(worst.get(key, (0, 0)), (e64, e32))
    print(worst)


if __name__ == "__main__":
    main()
