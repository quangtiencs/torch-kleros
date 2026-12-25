"""Halley steps of the beta quantile from the start of ``invbetai`` and from that of design 0038.

Run from this folder: ``../../../.venv/bin/python starts.py > results/starts.txt``, and
``../../../.venv/bin/python starts.py a6 > results/a6.txt`` for the comparison with scipy.

For each grid, the solver of ``beta_quantile`` (``_math.halley_bisect``) is run step by step
from both starts on the mirrored problem (the smaller tail). float64: the number of points
whose ``|g| = |log F - log q|`` still exceeds 1e-10 after K steps, among those that settle
below it. float32: the distance in float32 ulps of the smaller of ``y`` and ``1 - y`` from the
float64 root, p99.9 and max after K steps, over the points that float32 can resolve (a
normal float, and not a level below 1e-5 whose quantile lies above 1/2, where ``F = 1 - I``
rounds to 0).
"""

import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy import special

from kleros import _math
from kleros.layers.heads import beta as beta_module

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "0009"))
from halley import main_grid, residual, stats, tiny_grid  # noqa: E402

torch.set_num_threads(4)


def invbetai_start(a, b, q, z=None, log_beta=None):
    """The start before design 0038 (design 0009, D2)."""
    if z is None:
        z = -_math.ndtri(q, 1 - q)
    big = (a >= 1) & (b >= 1)
    two = torch.full_like(a, 2.0)
    ab, bb = torch.where(big, a, two), torch.where(big, b, two)
    inv_a, inv_b = 1 / (2 * ab - 1), 1 / (2 * bb - 1)
    lam = (z * z - 3) / 6
    h = 2 / (inv_a + inv_b)
    w = z * torch.sqrt(h + lam) / h - (inv_b - inv_a) * (lam + 5 / 6 - 2 / (3 * h))
    normal = torch.log(ab) - torch.log(bb) - 2 * w
    log_s = torch.log(a + b)
    log_t = a * (torch.log(a) - log_s) - torch.log(a)
    log_u = b * (torch.log(b) - log_s) - torch.log(b)
    m = torch.maximum(log_t, log_u)
    log_w = m + _math.log1p(torch.exp(-torch.abs(log_t - log_u)))
    lower = torch.log(q) < log_t - log_w
    eps = torch.finfo(a.dtype).eps
    log_y = ((torch.log(a) + log_w + torch.log(q)) / a).clamp(max=-eps)
    log_ym = ((torch.log(b) + log_w + _math.log1p(-q)) / b).clamp(max=-eps)
    lg = beta_module._log1mexp
    tails = torch.where(lower, log_y - lg(log_y), lg(log_ym) - log_ym)
    return torch.where(big, normal, tails)


STARTS = {"invbetai": invbetai_start, "0038": beta_module.beta_quantile_start}


def mirrored(a, b, q):
    """The problem the solver sees, with g, its derivatives, and the bracket."""
    mirror = q > 0.5
    aa, bb = torch.where(mirror, b, a), torch.where(mirror, a, b)
    tail = torch.where(mirror, 1 - q, q)
    betainc = _math.betainc_at(aa, bb)
    s = aa + bb
    ra, rb = aa / s, bb / s
    log_norm = beta_module._log_beta_norm(aa, bb)
    log_beta = aa * torch.log(ra) + bb * torch.log(rb) - log_norm

    def fn(t):
        y, ym = torch.exp(-F.softplus(-t)), torch.exp(-F.softplus(t))
        log_f = torch.log(betainc(y, ym))
        log_p = log_norm - (aa * _math.phi_ratio(y, ra) + bb * _math.phi_ratio(ym, rb))
        slope = torch.exp(log_p - log_f)
        return log_f - torch.log(tail), slope, slope * (aa * ym - bb * y - slope)

    info = torch.finfo(a.dtype)
    lo = torch.full_like(a, math.log(info.tiny * info.eps))
    return aa, bb, tail, log_beta, fn, lo


def trajectory(fn, lo, hi, x0, steps):
    """``_math.halley_bisect``, keeping ``x`` after every step."""
    x = torch.minimum(torch.maximum(x0, lo), hi)
    lo0, hi0 = lo, hi
    xs = [x]
    for _ in range(steps):
        g, slope, curvature = fn(x)
        up = g < 0
        lo = torch.where(up, x, lo)
        hi = torch.where(up, hi, x)
        newton = g / slope
        halley = x - newton / (1 - newton * curvature / (2 * slope)).clamp(0.5, 2.0)
        inside = (halley >= lo) & (halley <= hi)
        to_lo = (halley < lo) & (lo == lo0) & (x != lo0)
        to_hi = (halley > hi) & (hi == hi0) & (x != hi0)
        x = torch.where(inside, halley, (lo + hi) / 2)
        x = torch.where(to_lo, lo0, torch.where(to_hi, hi0, x))
        xs.append(x)
    return torch.stack(xs)


def run(a, b, q, start, steps):
    aa, bb, tail, log_beta, fn, lo = mirrored(a, b, q)
    x0 = STARTS[start](aa, bb, tail, None, log_beta)
    return trajectory(fn, lo, -lo, x0, steps), fn, lo, tail


def grid(kind, dtype, seed, n=100_000):
    rng = np.random.default_rng(seed)

    def lu(lo, hi):
        return np.exp(rng.uniform(np.log(lo), np.log(hi), n))

    if kind == "main":
        return main_grid(n, seed, dtype)
    if kind == "tiny":
        return tiny_grid(n, seed, dtype)
    deep = 1e-300 if dtype == torch.float64 else 1e-30
    if kind == "served":  # the main shapes at the served levels of evaluate_heads
        a, b = lu(0.05, 1e5), lu(0.05, 1e5)
        levels = [0.001, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 0.999]
        q = rng.choice(levels, n)
    else:
        if kind == "unequal":  # one shape at least 1, the other below 1
            a, b = lu(1, 1e6), lu(1e-4, 1)
        elif kind == "edge":  # both near the switches at 1
            a, b = lu(0.5, 4), lu(0.3, 2)
        else:  # "huge"
            a, b = lu(1e5, 1e8), lu(1e-3, 3)
        lv = lu(deep, 0.5)
        q = np.where(rng.uniform(size=n) < 0.5, lv, 1 - lv)
        swap = rng.uniform(size=n) < 0.5
        a, b = np.where(swap, b, a), np.where(swap, a, b)
    return tuple(torch.tensor(v, dtype=dtype) for v in (a, b, q))


def smaller(t):
    """The smaller of y and 1 - y from logit y, each with its relative accuracy."""
    return torch.exp(-F.softplus(torch.abs(t))).double().numpy()


def main():
    print(f"torch {torch.__version__}")
    print("float64: points with |log F - log q| > 1e-10 after K = 2..7 steps")
    print("float32: ulps of the smaller of y, 1 - y from the float64 root, p99.9 / max")
    with torch.no_grad():
        for kind in ("main", "served", "tiny", "unequal", "edge", "huge"):
            a, b, q = grid(kind, torch.float64, 0)
            for start in STARTS:
                xs, fn, lo, _ = run(a, b, q, start, 12)
                g = torch.stack([fn(x)[0] for x in xs]).abs()
                settled = (xs[-1] > lo) & (xs[-1] < -lo) & (g[9:].amax(0) <= 1e-10)
                row = [int(((g[k] > 1e-10) & settled).sum()) for k in range(2, 8)]
                print(f"{kind:8s} float64 {start:9s} of {int(settled.sum())}: {row}", flush=True)
            a, b, q = grid(kind, torch.float32, 1)
            xr, *_ = run(a.double(), b.double(), q.double(), "0038", 20)
            ref = smaller(xr[-1])
            tail = torch.minimum(q, 1 - q).double().numpy()
            ok = (ref > torch.finfo(torch.float32).tiny) & ((xr[-1].numpy() <= 0) | (tail >= 1e-5))
            spacing = np.spacing(ref.astype(np.float32)).astype(np.float64)
            for start in STARTS:
                xs, *_ = run(a, b, q, start, 12)
                cells = []
                for k in (3, 4, 5, 7, 12):
                    e = (np.abs(smaller(xs[k]) - ref) / spacing)[ok]
                    cells.append(f"K={k} {np.quantile(e, 0.999):.2g}/{e.max():.2g}")
                print(f"{kind:8s} float32 {start:9s} " + "  ".join(cells), flush=True)


def a6():
    """``|F(Q(q)) - q|`` against scipy on the grids of design 0009, A6: the library (5 steps
    from the start of this design) against 7 steps from ``invbetai``."""
    print(f"torch {torch.__version__}")
    for dtype in (torch.float32, torch.float64):
        thr = 1e-5 if dtype == torch.float32 else 1e-12
        least = float(torch.finfo(dtype).tiny * torch.finfo(dtype).eps)
        for name, make in (("main", main_grid), ("tiny", tiny_grid)):
            for seed in (0, 1):
                a, b, q = make(100_000, seed, dtype)
                with torch.no_grad():
                    new = beta_module.beta_quantile(a, b, q)
                    beta_module.beta_quantile_start = invbetai_start
                    beta_module.QUANTILE_STEPS = 7
                    old = beta_module.beta_quantile(a, b, q)
                    beta_module.beta_quantile_start = STARTS["0038"]
                    beta_module.QUANTILE_STEPS = 5
                an, bn, qn = (v.double().numpy() for v in (a, b, q))
                below = special.betainc(an, bn, least) > qn
                above = special.betainc(bn, an, least) > 1 - qn
                rep = ~(below | above)
                e_new, e_old = residual(a, b, q, new), residual(a, b, q, old)
                fmt = lambda e: " ".join(f"{k} {v:.2e}" for k, v in stats(e[rep]).items())  # noqa: E731
                ends = []
                for y, ym in (old, new):
                    y, ym = y.double().numpy(), ym.double().numpy()
                    ends.append(int((y == least)[below].sum() + (ym == least)[above].sum()))
                print(
                    f"{name} {str(dtype)[6:]} seed {seed}: invbetai 7 [{fmt(e_old)}] | "
                    f"0038 5 [{fmt(e_new)}] | worse {int(((e_new - e_old) > thr)[rep].sum())} "
                    f"better {int(((e_old - e_new) > thr)[rep].sum())} | below every float "
                    f"{int(below.sum() + above.sum())}, least subnormal {ends[0]} / {ends[1]}",
                    flush=True,
                )


if __name__ == "__main__":
    a6() if sys.argv[1:] == ["a6"] else main()
