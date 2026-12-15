"""Draft design 0026: CRPS of the ordinal, discrete Laplace and zero-mass heads.

R: float64 form against an exact float64 sum or mpmath quadrature.
P: float32 against float64 on float32-rounded inputs, relative to max(score, 1e-3 * spread).
G: finite gradients; float32 against float64 gradients.
"""

import math
import time

import mpmath
import numpy as np
import torch
import torch.nn.functional as F

import kleros

torch.set_num_threads(1)
F64, F32 = torch.float64, torch.float32


# ---------------------------------------------------------------- ordinal: RPS
def ordinal_crps(loc, cut, y):
    """loc [...], cut [..., K-1], y [...]. Integral of the step cdf: RPS at labels."""
    z = cut - loc[..., None]
    f_sq = torch.exp(-2 * F.softplus(-z))  # F(k)^2
    g_sq = torch.exp(-2 * F.softplus(z))  # (1 - F(k))^2
    k = torch.arange(cut.shape[-1], dtype=cut.dtype)
    below = (y[..., None] - k).clamp(0.0, 1.0)
    last = cut.shape[-1]
    return (below * f_sq + (1 - below) * g_sq).sum(-1) + F.relu(-y) + F.relu(y - last)


def ordinal_naive(loc, cut, y):
    c = torch.sigmoid(cut - loc[..., None])
    k = torch.arange(cut.shape[-1], dtype=cut.dtype)
    return ((c - (y[..., None] <= k).to(c.dtype)) ** 2).sum(-1)


# ---------------------------------------------------------------- discrete Laplace
def dlap_crps(s1, s2, y):
    """Integral of (F(x) - 1{x >= y})^2 for the step cdf of the discrete Laplace head."""
    log_p1 = -F.softplus(-torch.log(s1))
    log_p2 = -F.softplus(-torch.log(s2))
    d = 1 + s1 + s2
    a, b = s1 / d, (1 + s2) / d  # 1 - F(k) = a p1^k (k >= 0); F(k) = b p2^-k (k < 0)
    g1 = (1 + s1) ** 2 / (1 + 2 * s1)  # 1 / (1 - p1^2)
    g2 = (1 + s2) ** 2 / (1 + 2 * s2)
    m = torch.floor(y)
    f = y - m
    # m >= 0
    mp = m.clamp(min=0.0)
    pm1 = torch.exp(mp * log_p1)  # p1^m
    below_pos = (
        b * b * torch.exp(2 * log_p2) * g2  # sum over k < 0 of F^2
        + mp
        + 2 * a * (1 + s1) * torch.expm1(mp * log_p1)  # -2a sum_{k<m} p1^k
        - a * a * g1 * torch.expm1(2 * mp * log_p1)  # +a^2 sum_{k<m} p1^2k
    )
    above_pos = a * a * g1 * pm1 * pm1 * torch.exp(2 * log_p1)
    mid_pos = f * (1 - a * pm1) ** 2 + (1 - f) * (a * pm1) ** 2
    pos = below_pos + mid_pos + above_pos
    # m < 0, j = -m >= 1
    j = (-m).clamp(min=1.0)
    pj = torch.exp(j * log_p2)  # p2^j, F(m) = b p2^j
    below_neg = b * b * g2 * pj * pj * torch.exp(2 * log_p2)  # k <= m - 1
    n = j - 1  # k = m + 1 .. -1: F(k) = b p2^i, i = 1 .. j - 1
    above_neg = (
        n
        + 2 * b * torch.exp(log_p2) * (1 + s2) * torch.expm1(n * log_p2)
        - b * b * torch.exp(2 * log_p2) * g2 * torch.expm1(2 * n * log_p2)
        + a * a * g1  # k >= 0
    )
    mid_neg = f * (b * pj) ** 2 + (1 - f) * (1 - b * pj) ** 2
    neg = below_neg + mid_neg + above_neg
    return torch.where(m >= 0, pos, neg).clamp(min=0.0)


def dlap_exact(s1, s2, y, span=None):
    """Exact float64 sum of (F(k) - 1{k >= y})^2 over unit intervals (numpy)."""
    d = 1 + s1 + s2
    a, b = s1 / d, (1 + s2) / d
    p1, p2 = s1 / (1 + s1), s2 / (1 + s2)
    sd = math.sqrt(s1 * (1 + s1) + s2 * (1 + s2))
    lo = int(min(math.floor(y), 0) - 60 * (sd + 1) - 50)
    hi = int(max(math.floor(y), 0) + 60 * (sd + 1) + 50)
    k = np.arange(lo, hi + 1, dtype=np.float64)
    Fk = np.where(k < 0, b * p2 ** (-k.clip(max=-1)), 1 - a * p1 ** k.clip(min=0))
    t = np.clip(y - k, 0, 1)
    tail = max(-(lo) - 0, 0)  # beyond lo, F ~ 0: covered by span
    return float((t * Fk**2 + (1 - t) * (1 - Fk) ** 2).sum())


# ---------------------------------------------------------------- zero-mass heads
def zero_crps(pi, base_crps_y, base_crps_0, y):
    """CRPS of pi * delta_0 + (1 - pi) * B, B >= 0, from the base's centred scores."""
    return ((1 - pi) * base_crps_y + pi * (y.abs() - (1 - pi) * base_crps_0)).clamp(min=0.0)


def quad_crps(cdf, lo, hi, y, points):
    """mpmath quadrature of the integral definition on [lo, hi] (cdf 0 below lo, 1 above)."""
    f = lambda x: (cdf(x) - (1 if x >= y else 0)) ** 2  # noqa: E731
    pts = sorted({lo, hi, *points, y} & {p for p in [lo, hi, *points, y] if lo <= p <= hi})
    val = mpmath.quad(f, pts)
    return float(val) + max(lo - y, 0) + max(y - hi, 0)


def rel(a, b, floor):
    return ((a - b).abs() / torch.maximum(b.abs(), floor)).max().item()


def report():
    print("== ordinal (K = 7)")
    g = torch.Generator().manual_seed(0)
    K = 7
    n = 20000
    for scale in (1.0, 10.0, 30.0):
        loc = scale * torch.randn(n, generator=g, dtype=F64)
        cut = torch.sort(scale * torch.randn(n, K - 1, generator=g, dtype=F64), -1).values
        y = torch.randint(0, K, (n,), generator=g).to(F64)
        y[:50] = -2.5
        y[50:100] = K + 1.5
        s64 = ordinal_crps(loc, cut, y)
        l32, c32 = loc.float(), cut.float()
        s64r = ordinal_crps(l32.double(), c32.double(), y)
        s32 = ordinal_crps(l32, c32, y.float()).double()
        n32 = ordinal_naive(l32, c32, y.float()).double()
        inside = (y >= 0) & (y <= K - 1)
        ref = ordinal_naive(l32.double(), c32.double(), y)
        r = (s64r - ref)[inside].abs().max().item()
        fl = torch.full_like(s64r, 1e-3)
        print(
            f"  raw scale {scale:4}: vs RPS sum {r:.1e}; float32 rel {rel(s32, s64r, fl):.1e}"
            f" (naive sigmoid {rel(n32[inside], s64r[inside], fl[inside]):.1e});"
            f" negative {(s32 < 0).sum().item()}, non-finite {(~torch.isfinite(s32)).sum().item()}"
        )
    # gradients
    loc = torch.randn(1000, dtype=F64, requires_grad=True)
    cut = torch.sort(torch.randn(1000, K - 1, dtype=F64), -1).values.requires_grad_()
    y = torch.randint(0, K, (1000,)).to(F64)
    ordinal_crps(loc, cut, y).sum().backward()
    g64 = loc.grad.clone()
    l32 = loc.detach().float().requires_grad_()
    ordinal_crps(l32, cut.detach().float(), y.float()).sum().backward()
    print(f"  grad float32 vs float64: {rel(l32.grad.double(), g64, torch.full_like(g64, 1e-3)):.1e}")

    print("== discrete Laplace")
    worst_r = 0.0
    for s1 in (1e-4, 0.1, 1.0, 7.0, 100.0):
        for s2 in (1e-4, 0.3, 1.0, 50.0):
            for y in (-300.0, -7.0, -1.0, -0.5, 0.0, 0.25, 1.0, 3.0, 40.0, 1000.0):
                e = dlap_exact(s1, s2, y)
                c = dlap_crps(torch.tensor(s1, dtype=F64), torch.tensor(s2, dtype=F64), torch.tensor(y, dtype=F64)).item()
                worst_r = max(worst_r, abs(c - e) / max(e, 1e-12))
    print(f"  R: float64 vs exact sum, worst relative {worst_r:.1e}")
    for spread in (1e-3, 1.0, 1e2, 1e4, 1e6):
        s1 = torch.exp(torch.randn(n, generator=g, dtype=F64)) * spread
        s2 = torch.exp(torch.randn(n, generator=g, dtype=F64)) * spread
        sd = torch.sqrt(s1 * (1 + s1) + s2 * (1 + s2))
        y = torch.round((s1 - s2) + sd * torch.randn(n, generator=g, dtype=F64) * torch.tensor([1.0, 10.0, 1000.0])[torch.randint(0, 3, (n,), generator=g)])
        s1, s2 = s1.float().double(), s2.float().double()
        y = y.float().double()
        s64 = dlap_crps(s1, s2, y)
        s32 = dlap_crps(s1.float(), s2.float(), y.float()).double()
        fl = 1e-3 * sd
        print(
            f"  rates ~{spread:g}: float32 rel {rel(s32, s64, fl):.1e};"
            f" negative {(s32 < 0).sum().item()}, non-finite {(~torch.isfinite(s32)).sum().item()}"
        )
    s1 = (torch.rand(500, dtype=F64) * 5 + 0.1).requires_grad_()
    s2 = (torch.rand(500, dtype=F64) * 5 + 0.1).requires_grad_()
    y = torch.randint(-10, 10, (500,)).to(F64)
    assert torch.autograd.gradcheck(lambda a, b: dlap_crps(a, b, y), (s1, s2))
    print("  gradcheck float64: ok")

    print("== zero-mass composition (hurdle gamma, hurdle log-normal)")
    for name, base_cls in (("gamma", "IndependentGamma"), ("lognormal", "IndependentLogNormal")):
        base = getattr(kleros.layers, base_cls)()
        worst = 0.0
        for pi in (1e-6, 0.3, 0.9, 1 - 1e-6):
            for shape in (0.3, 3.0, 300.0):
                if name == "gamma":
                    p = {"concentration": torch.tensor([shape], dtype=F64), "scale": torch.tensor([1.5], dtype=F64)}
                    import scipy.stats as st
                    cdfb = lambda x, k=shape: mpmath.gammainc(k, 0, x / 1.5, regularized=True)  # noqa: E731
                    mean = shape * 1.5
                    sd = math.sqrt(shape) * 1.5
                else:
                    p = {"loc": torch.tensor([0.4], dtype=F64), "scale": torch.tensor([1 / shape], dtype=F64)}
                    cdfb = lambda x, s=1 / shape: 0 if x <= 0 else mpmath.ncdf((mpmath.log(x) - 0.4) / s)  # noqa: E731
                    mean = math.exp(0.4 + 0.5 / shape**2)
                    sd = mean * math.sqrt(math.expm1(1 / shape**2))
                for y in (0.0, 0.5 * mean, mean, mean + 3 * sd, mean + 30 * sd):
                    yt = torch.tensor([y], dtype=F64)
                    c = zero_crps(torch.tensor(pi, dtype=F64), base.crps(p, yt), base.crps(p, torch.zeros(1, dtype=F64)), yt).item()
                    cdf = lambda x: 0 if x < 0 else pi + (1 - pi) * cdfb(x)  # noqa: E731
                    hi = mean + 60 * sd + 10
                    q = quad_crps(cdf, 0.0, hi, y, [mean, mean - sd, mean + sd]) if True else 0
                    worst = max(worst, abs(c - q) / max(q, 1e-3 * sd * math.sqrt(pi * (1 - pi) + 1e-12)))
        print(f"  R {name}: float64 composition vs quadrature, worst relative {worst:.1e}")
        # float32 vs float64
        g = torch.Generator().manual_seed(1)
        rows = 20000
        pi = torch.sigmoid(6 * torch.randn(rows, generator=g, dtype=F64))
        if name == "gamma":
            p = {"concentration": torch.exp(3 * torch.randn(rows, generator=g, dtype=F64)), "scale": torch.exp(torch.randn(rows, generator=g, dtype=F64))}
            mean = p["concentration"] * p["scale"]
        else:
            p = {"loc": torch.randn(rows, generator=g, dtype=F64), "scale": torch.exp(torch.randn(rows, generator=g, dtype=F64) - 1)}
            mean = torch.exp(p["loc"] + p["scale"] ** 2 / 2)
        p = {k: v.float().double() for k, v in p.items()}
        pi = pi.float().double()
        y = torch.where(torch.rand(rows, generator=g, dtype=F64) < 0.3, torch.zeros(rows, dtype=F64), base.sample(p, generator=g)).float().double()
        s64 = zero_crps(pi, base.crps(p, y), base.crps(p, torch.zeros_like(y)), y)
        p32 = {k: v.float() for k, v in p.items()}
        s32 = zero_crps(pi.float(), base.crps(p32, y.float()), base.crps(p32, torch.zeros_like(y.float())), y.float()).double()
        spread = base.crps(p, torch.zeros_like(y)) * 0 + mean * 0 + (1e-3 * mean)
        print(f"  P {name}: float32 rel {rel(s32, s64, spread):.1e}; negative {(s32 < 0).sum().item()}, non-finite {(~torch.isfinite(s32)).sum().item()}")

    print("== cost, 4000 elements, one thread")
    loc = torch.randn(4000, requires_grad=True)
    cut = torch.sort(torch.randn(4000, K - 1), -1).values
    y = torch.randint(0, K, (4000,)).float()
    head = kleros.layers.IndependentOrdinalLogistic(num_categories=K)

    def t(fn, reps=200):
        t0 = time.perf_counter()
        for _ in range(reps):
            fn().sum().backward()
        return (time.perf_counter() - t0) / reps * 1e3

    pp = {"loc": loc, "cutpoints": cut}
    print(f"  ordinal crps {t(lambda: ordinal_crps(loc, cut, y)):.3f} ms, nll {t(lambda: head.nll(pp, y)):.3f} ms")
    s1 = torch.rand(4000).add(0.1).requires_grad_()
    s2 = torch.rand(4000).add(0.1).requires_grad_()
    yy = torch.randint(-5, 5, (4000,)).float()
    dh = kleros.layers.IndependentDiscreteLaplace()
    print(f"  discrete Laplace crps {t(lambda: dlap_crps(s1, s2, yy)):.3f} ms, nll {t(lambda: dh.nll({'rate_pos': s1, 'rate_neg': s2}, yy)):.3f} ms")


if __name__ == "__main__":
    report()
