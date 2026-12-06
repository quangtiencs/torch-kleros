"""Halley steps for the beta quantile (appendices A6 and B6 of design 0009, decision D8).

Run from this folder: ``../../../.venv/bin/python halley.py results/halley.json``.

Compares the library's beta quantile (Halley, 7 steps) with prototypes of the same solver:
Newton with the slope recomputed by ``log_beta_prefactor`` at every step (the library before
D8), Newton with that slope hoisted, and Halley with 4 to 7 steps. Accuracy is
``|F(Q(q)) - q|`` against scipy on the grid of A3 and on a grid of tiny shapes, split into
quantiles that a float can hold and those below every float. Latency is the median of
repeated calls in eager mode, one thread.
"""

import json
import math
import statistics
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from scipy import special

from kleros import _math
from kleros.layers.heads import beta as beta_module

torch.set_num_threads(1)


def solve(fn, lo, hi, x0, steps: int, halley: bool) -> torch.Tensor:
    """Safeguarded Newton or Halley, as ``_math.newton_bisect`` before D8 (no end snapping)."""
    x = torch.minimum(torch.maximum(x0, lo), hi)
    for _ in range(steps):
        g, slope, curv = fn(x)
        up = g < 0
        lo = torch.where(up, x, lo)
        hi = torch.where(up, hi, x)
        step = g / slope
        if halley:
            step = step / (1 - step * curv / (2 * slope)).clamp(0.5, 2.0)
        new = x - step
        inside = (new >= lo) & (new <= hi)
        x = torch.where(inside, new, (lo + hi) / 2)
    return x


def prototype(a, b, q, steps: int, halley: bool, hoist: bool):
    """The beta quantile before D8 (``halley=False, hoist=False``) and its variants."""
    mirror = q > 0.5
    aa, bb = torch.where(mirror, b, a), torch.where(mirror, a, b)
    tail = torch.where(mirror, 1 - q, q)
    betainc = _math.betainc_at(aa, bb)
    log_tail = torch.log(tail)
    s = aa + bb
    log_norm = (
        0.5 * (torch.log(aa) + torch.log(bb) - torch.log(s))
        - _math.LOG_SQRT_2PI
        - (_math.stirling_rem(aa) + _math.stirling_rem(bb) - _math.stirling_rem(s))
    )

    def fn(t):
        y, ym = torch.exp(-F.softplus(-t)), torch.exp(-F.softplus(t))
        log_f = torch.log(betainc(y, ym))
        if hoist:
            log_p = log_norm - (aa * _math.phi_ratio(y, aa / s) + bb * _math.phi_ratio(ym, bb / s))
        else:
            log_p = _math.log_beta_prefactor(aa, bb, y, ym)
        g1 = torch.exp(log_p - log_f)
        return log_f - log_tail, g1, g1 * (aa * ym - bb * y - g1)

    info = torch.finfo(a.dtype)
    lo = torch.full_like(a, math.log(info.tiny * info.eps) - 2)  # the bracket before D8
    t = solve(fn, lo, -lo, beta_module.beta_quantile_start(aa, bb, tail), steps, halley)
    t = torch.where(mirror, -t, t)
    upper, lower = torch.exp(-F.softplus(t)), torch.exp(-F.softplus(-t))
    return torch.where(t > 0, 1 - upper, lower), torch.where(t > 0, upper, 1 - lower)


def main_grid(n: int, seed: int, dtype):
    rng = np.random.default_rng(seed)
    a, b = (np.exp(rng.uniform(np.log(0.05), np.log(1e5), n)) for _ in range(2))
    q = rng.uniform(1e-4, 1 - 1e-4, n)
    return tuple(torch.tensor(v).to(dtype) for v in (a, b, q))


def tiny_grid(n: int, seed: int, dtype):
    rng = np.random.default_rng(seed)

    def lu(lo, hi):
        return np.exp(rng.uniform(np.log(lo), np.log(hi), n))

    a, b = lu(0.003, 0.3), lu(0.003, 1e5)
    swap = rng.uniform(size=n) < 0.5
    a, b = np.where(swap, b, a), np.where(swap, a, b)
    q = np.where(rng.uniform(size=n) < 0.5, lu(1e-4, 0.5), 1 - lu(1e-4, 0.5))
    return tuple(torch.tensor(v).to(dtype) for v in (a, b, q))


def residual(a, b, q, pair) -> np.ndarray:
    an, bn, qn = (v.double().numpy() for v in (a, b, q))
    y, ym = (v.double().numpy() for v in pair)
    cdf = np.where(y > 0.5, 1 - special.betainc(bn, an, ym), special.betainc(an, bn, y))
    return np.abs(cdf - qn)


def stats(err: np.ndarray) -> dict:
    return {k: float(f(err)) for k, f in (("max", np.max), ("p99.9", lambda e: np.quantile(e, 0.999)), ("p99", lambda e: np.quantile(e, 0.99)))}


def library(a, b, q):
    return beta_module.beta_quantile(a, b, q)


def newton10(a, b, q):
    return prototype(a, b, q, 10, halley=False, hoist=False)


def a6() -> dict:
    out: dict = {}
    for dtype in (torch.float32, torch.float64):
        thr = 1e-5 if dtype == torch.float32 else 1e-12
        least = float(torch.finfo(dtype).tiny * torch.finfo(dtype).eps)
        for seed in (0, 1, 2, 3):
            a, b, q = main_grid(100_000, seed, dtype)
            with torch.no_grad():
                e_new, e_old = residual(a, b, q, library(a, b, q)), residual(a, b, q, newton10(a, b, q))
            key = f"main {dtype} seed {seed}"
            out[key] = {"newton 10": stats(e_old), "halley 7 (library)": stats(e_new),
                        "worse": int((e_new - e_old > thr).sum()), "better": int((e_old - e_new > thr).sum())}
            if seed == 0:
                with torch.no_grad():
                    for steps in (4, 5, 6):
                        e = residual(a, b, q, prototype(a, b, q, steps, halley=True, hoist=True))
                        out[key][f"halley {steps} (prototype)"] = stats(e)
                    e = residual(a, b, q, prototype(a, b, q, 6, halley=False, hoist=True))
                    out[key]["newton 6 (prototype)"] = stats(e)
        for seed in (0, 1):
            a, b, q = tiny_grid(100_000, seed, dtype)
            an, bn, qn = (v.double().numpy() for v in (a, b, q))
            below = special.betainc(an, bn, least) > qn
            above = special.betainc(bn, an, least) > 1 - qn
            rep = ~(below | above)
            with torch.no_grad():
                pn, po = library(a, b, q), newton10(a, b, q)
            e_new, e_old = residual(a, b, q, pn), residual(a, b, q, po)
            row = {"representable": int(rep.sum()), "newton 10": stats(e_old[rep]),
                   "halley 7 (library)": stats(e_new[rep]),
                   "worse": int((e_new - e_old > thr)[rep].sum()),
                   "better": int((e_old - e_new > thr)[rep].sum())}
            for name, (y, ym) in (("newton 10", po), ("halley 7 (library)", pn)):
                y, ym = y.double().numpy(), ym.double().numpy()
                row[f"{name}: below every float, answered 0"] = int((y == 0)[below].sum() + (ym == 0)[above].sum())
                row[f"{name}: below every float, answered the least subnormal"] = int(
                    ((y > 0) & (y <= least))[below].sum() + ((ym > 0) & (ym <= least))[above].sum())
            row["below every float"] = int(below.sum() + above.sum())
            out[f"tiny shapes {dtype} seed {seed}"] = row
            print(f"A6 {dtype} seed {seed} done", flush=True)
    return out


def b6() -> dict:
    def bench(f, reps: int) -> float:
        for _ in range(5):
            f()
        times = []
        for _ in range(reps):
            t = time.perf_counter()
            f()
            times.append(time.perf_counter() - t)
        return statistics.median(times) * 1e3

    out: dict = {}
    for dtype in (torch.float32, torch.float64):
        for n, reps in ((1, 300), (256, 100), (16384, 7)):
            a, b, q = main_grid(n, 1, dtype)
            with torch.no_grad():
                row = {
                    "newton 10": bench(lambda: newton10(a, b, q), reps),
                    "newton 10, hoisted": bench(lambda: prototype(a, b, q, 10, False, True), reps),
                    "library (halley 7)": bench(lambda: library(a, b, q), reps),
                }
                for k in (5, 6, 7):
                    row[f"halley {k}, hoisted"] = bench(lambda: prototype(a, b, q, k, True, True), reps)
            out[f"{dtype} N={n}"] = row
            print(f"B6 {dtype} N={n}", {k: round(v, 3) for k, v in row.items()}, flush=True)
    return out


if __name__ == "__main__":
    result = {"torch": torch.__version__, "A6": a6(), "B6": b6()}
    with open(sys.argv[1], "w") as f:
        json.dump(result, f, indent=1)
