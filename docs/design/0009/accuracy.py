"""Accuracy of the methods of design 0009 against scipy (appendix A of the design).

Run from this folder: ``../../../.venv/bin/python accuracy.py results/accuracy.json``.

Every measurement draws shapes log-uniformly and levels uniformly in [1e-4, 1 - 1e-4], the
range of the contract tests. Arguments are rounded to the dtype first; the reference is
scipy in float64 at the rounded values, so a float32 result is charged only for its own
arithmetic. Beta arguments are built from ``t = logit y`` exactly as the library builds
them (``y = exp(-softplus(-t))``, ``1 - y = exp(-softplus(t))``), and residuals near 1 use
the complement, which float64 keeps where ``y`` rounds to 1.
"""

import json
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from scipy import special

import proto
from kleros import _math

F32, F64 = torch.float32, torch.float64
NP = {F32: np.float32, F64: np.float64}
SEED = 0


def stats(err: np.ndarray) -> dict[str, float]:
    """Summary of absolute errors: max, p99.9, p99, median."""
    if err.size == 0:
        return {}
    return {
        "max": float(np.max(err)),
        "p99.9": float(np.quantile(err, 0.999)),
        "p99": float(np.quantile(err, 0.99)),
        "median": float(np.median(err)),
        "n": int(err.size),
    }


def bands(values: np.ndarray, edges: list[float], err: np.ndarray) -> dict[str, dict]:
    out = {}
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        m = (values > lo) & (values <= hi)
        out[f"({lo:g}, {hi:g}]"] = stats(err[m])
    return out


def loguniform(rng: np.random.Generator, lo: float, hi: float, n: int) -> np.ndarray:
    return np.exp(rng.uniform(np.log(lo), np.log(hi), n))


# ---------------------------------------------------------------- A1: incomplete beta


def beta_inputs(n: int, dtype: torch.dtype, hi: float = 1e6):
    rng = np.random.default_rng(SEED)
    a, b = loguniform(rng, 0.05, hi, n), loguniform(rng, 0.05, hi, n)
    q = rng.uniform(1e-4, 1 - 1e-4, n)
    x = special.betaincinv(a, b, q)
    with np.errstate(divide="ignore"):
        t = np.log(x) - np.log1p(-x)
    t = np.clip(t, -700, 700)
    A, B, T = (v.astype(NP[dtype]) for v in (a, b, t))
    ta, tb, tt = (torch.tensor(v) for v in (A, B, T))
    X, Y = torch.exp(-F.softplus(-tt)), torch.exp(-F.softplus(tt))
    Ad, Bd = A.astype(float), B.astype(float)
    Xd, Yd = X.double().numpy(), Y.double().numpy()
    # The reference at the arguments actually passed: the smaller of x, 1 - x is exact.
    ref = np.where(Xd > 0.5, 1 - special.betainc(Bd, Ad, Yd), special.betainc(Ad, Bd, Xd))
    return ta, tb, X, Y, Ad, Bd, ref


def a1_betainc() -> dict:
    out: dict = {}
    for dtype in (F32, F64):
        ta, tb, X, Y, Ad, Bd, ref = beta_inputs(400_000, dtype)
        h = Ad * Bd / (Ad + Bd)
        mx = np.maximum(Ad, Bd)
        series = h <= 1000
        methods = {
            "baseline": lambda: _math.betainc_at(ta, tb)(X, Y),
            "chunked": lambda: proto.betainc_chunked_at(ta, tb)(X, Y),
        }
        depths = (64, 106) if dtype == F32 else (128, 170)
        for d in depths:
            methods[f"cf{d}"] = lambda d=d: proto.betainc_cf_at(ta, tb, d)(X, Y)
        res = {}
        with torch.no_grad():
            base = None
            for name, fn in methods.items():
                v = fn().double().numpy()
                err = np.abs(v - ref)
                entry = {
                    "series region": stats(err[series]),
                    "Paulson region": stats(err[~series]),
                    "series region by max(a, b)": bands(
                        mx[series], [0, 1e2, 1e3, 1e4, 1e5, 1e6], err[series]
                    ),
                }
                if base is None:
                    base = v
                else:
                    entry["largest |method - baseline|"] = float(np.max(np.abs(v - base)))
                    entry["bitwise equal to baseline"] = float(np.mean(v == base))
                res[name] = entry
        out[str(dtype)] = res
    return out


# ---------------------------------------------------------------- A2: incomplete gamma


def a2_gammainc() -> dict:
    out: dict = {}
    rng = np.random.default_rng(SEED)
    n = 400_000
    a = loguniform(rng, 0.05, 299.0, n)
    q = rng.uniform(1e-4, 1 - 1e-4, n)
    x = special.gammaincinv(a, q)
    for dtype in (F32, F64):
        A, X = a.astype(NP[dtype]), x.astype(NP[dtype])
        ref = special.gammainc(A.astype(float), X.astype(float))
        ta, tx = torch.tensor(A), torch.tensor(X)
        res = {}
        with torch.no_grad():
            base = _math.gammainc_at(ta)(tx).double().numpy()
            for name, fn in {
                "baseline": lambda: _math.gammainc_at(ta)(tx),
                "chunked": lambda: proto.gammainc_chunked_at(ta)(tx),
                "split, 128 terms + CF 16": lambda: proto.gammainc_split_at(ta, 128, 16)(tx),
            }.items():
                v = fn().double().numpy()
                err = np.abs(v - ref)
                res[name] = {
                    "all": stats(err),
                    "by a": bands(A.astype(float), [0, 1, 10, 100, 300], err),
                    "largest |method - baseline|": float(np.max(np.abs(v - base))),
                }
        out[str(dtype)] = res
    return out


def a2b_log_gammainc_pair() -> dict:
    """The library's log P, log Q pair by branch (finding F1, not a candidate).

    Half the points have ``x`` at uniform levels, half just above the split ``a + sqrt(a) + 1``,
    where the continued fraction converges slowest. Only normal-float ``x``: below, ``Q``
    rounds to 1 and ``log Q`` to 0.
    """
    rng = np.random.default_rng(SEED)
    out: dict = {}
    for dtype in (F32, F64):
        a = loguniform(rng, 0.05, 299.0, 200_000)
        x = special.gammaincinv(a, rng.uniform(1e-4, 1 - 1e-4, a.size))
        a2 = loguniform(rng, 0.05, 299.0, 100_000)
        x2 = a2 + np.sqrt(a2) + 1 + rng.uniform(0, 0.5, a2.size) * np.sqrt(a2)
        A = np.concatenate([a, a2]).astype(NP[dtype])
        X = np.concatenate([x, x2]).astype(NP[dtype])
        keep = X >= np.finfo(NP[dtype]).tiny
        Ad, Xd = A[keep].astype(float), X[keep].astype(float)
        pair = _math.log_gammainc_pair(torch.tensor(A[keep]), torch.tensor(X[keep]))
        lp, lq = (v.double().numpy() for v in pair)
        elp = np.abs(lp - np.log(special.gammainc(Ad, Xd)))
        elq = np.abs(lq - np.log(special.gammaincc(Ad, Xd)))
        split = Ad + np.sqrt(Ad) + 1
        branches = {
            "small-a series": (Xd <= split) & (Ad < 0.5),
            "series": (Xd <= split) & (Ad >= 0.5),
            "continued fraction": Xd > split,
        }
        out[str(dtype)] = {
            name: {"log P": stats(elp[m]), "log Q": stats(elq[m])} for name, m in branches.items()
        }
    return out


# ---------------------------------------------------------------- A3: beta quantiles


def beta_residual(a: np.ndarray, b: np.ndarray, q: np.ndarray, pair) -> np.ndarray:
    y, ym = (v.double().numpy() for v in pair)
    F_ = np.where(y > 0.5, 1 - special.betainc(b, a, ym), special.betainc(a, b, y))
    return np.abs(F_ - q)


def a3_beta_quantile() -> dict:
    from kleros.layers.heads.beta import beta_quantile

    out: dict = {}
    rng = np.random.default_rng(SEED + 1)
    n = 100_000
    a, b = loguniform(rng, 0.05, 1e5, n), loguniform(rng, 0.05, 1e5, n)
    q = rng.uniform(1e-4, 1 - 1e-4, n)
    for dtype in (F32, F64):
        A, B, Q = (v.astype(NP[dtype]) for v in (a, b, q))
        Ad, Bd, Qd = A.astype(float), B.astype(float), Q.astype(float)
        ta, tb, tq = (torch.tensor(v) for v in (A, B, Q))
        series = Ad * Bd / (Ad + Bd) <= 1000
        mn = np.minimum(Ad, Bd)
        res = {}
        with torch.no_grad():
            base = beta_residual(Ad, Bd, Qd, beta_quantile(ta, tb, tq, 30))

            def entry(err: np.ndarray) -> dict:
                return {
                    "series region": stats(err[series]),
                    "Paulson region": stats(err[~series]),
                    "series region by min(a, b)": bands(
                        mn[series], [0, 1, 10, 100, 1e5], err[series]
                    ),
                    "excess over baseline (series region)": stats(
                        np.maximum(err - base, 0)[series]
                    ),
                }

            res["baseline: bisection 30, series"] = entry(base)
            cdfs = ("chunked",) if dtype == F32 else ("chunked", "cf")
            for cdf in cdfs:
                for steps in (4, 5, 6, 7, 8, 10):
                    pair = proto.beta_quantile_newton(ta, tb, tq, steps, cdf=cdf, depth=170)
                    res[f"newton {steps}, {cdf}"] = entry(beta_residual(Ad, Bd, Qd, pair))
        out[str(dtype)] = res
    return out


# ---------------------------------------------------------------- A4: gamma quantiles


def a4_gamma_quantile() -> dict:
    out: dict = {}
    rng = np.random.default_rng(SEED + 2)
    n = 100_000
    a = loguniform(rng, 0.05, 1e4, n)
    q = rng.uniform(1e-4, 1 - 1e-4, n)
    for dtype in (F32, F64):
        A, Q = a.astype(NP[dtype]), q.astype(NP[dtype])
        Ad, Qd = A.astype(float), Q.astype(float)
        ta, tq = torch.tensor(A), torch.tensor(Q)
        series = Ad < 300

        def resid(y: torch.Tensor) -> np.ndarray:
            return np.abs(special.gammainc(Ad, y.double().numpy()) - Qd)

        res = {}
        with torch.no_grad():
            base = resid(proto.gamma_quantile_baseline(ta, tq))

            def entry(err: np.ndarray) -> dict:
                return {
                    "series region (a < 300)": stats(err[series]),
                    "Wilson-Hilferty region": stats(err[~series]),
                    "series region by a": bands(Ad[series], [0, 1, 10, 100, 300], err[series]),
                    "excess over baseline (series region)": stats(
                        np.maximum(err - base, 0)[series]
                    ),
                }

            res["baseline: bisection 30, series"] = entry(base)
            for start in ("wh", "nr"):
                for steps in (3, 4, 5, 6, 8):
                    y = proto.gamma_quantile_newton(ta, tq, steps, start=start, cdf="chunked")
                    res[f"newton {steps}, start {start}, chunked"] = entry(resid(y))
        out[str(dtype)] = res
    return out


# ---------------------------------------------------------------- A5: gradients


def a5_gradients(beta_steps: int, gamma_steps: int) -> dict:
    """d Q / d shape and d Q / d level against central differences (float64)."""
    rng = np.random.default_rng(SEED + 3)
    n = 400
    out: dict = {}

    def check(fn, params: list[np.ndarray]) -> dict:
        ts = [torch.tensor(p, requires_grad=True) for p in params]
        y = fn(*ts)
        grads = torch.autograd.grad(y.sum(), ts)
        rel = []
        for i, g in enumerate(grads):
            eps = 1e-6 * np.maximum(np.abs(params[i]), 1e-3)
            up = [torch.tensor(p + (eps if j == i else 0)) for j, p in enumerate(params)]
            dn = [torch.tensor(p - (eps if j == i else 0)) for j, p in enumerate(params)]
            with torch.no_grad():
                fd = ((fn(*up) - fn(*dn)) / torch.tensor(2 * eps)).numpy()
            g = g.numpy()
            rel.append(np.abs(g - fd) / np.maximum(np.abs(fd), 1e-12))
        r = np.concatenate(rel)
        return {"median rel": float(np.median(r)), "p99 rel": float(np.quantile(r, 0.99))}

    from kleros.layers.heads.beta import beta_quantile

    a, b = loguniform(rng, 0.3, 300, n), loguniform(rng, 0.3, 300, n)
    q = rng.uniform(0.05, 0.95, n)
    out["beta, baseline"] = check(lambda a, b, q: beta_quantile(a, b, q, 30)[0], [a, b, q])
    out[f"beta, newton {beta_steps}"] = check(
        lambda a, b, q: proto.beta_quantile_newton(a, b, q, beta_steps, cdf="chunked")[0],
        [a, b, q],
    )
    k = loguniform(rng, 0.3, 200, n)
    out["gamma, baseline"] = check(proto.gamma_quantile_baseline, [k, q])
    out[f"gamma, newton {gamma_steps}"] = check(
        lambda k, q: proto.gamma_quantile_newton(k, q, gamma_steps, start="wh", cdf="chunked"),
        [k, q],
    )
    return out


def main() -> None:
    path = sys.argv[1]
    results: dict = {"torch": torch.__version__}
    for name, fn in (
        ("A1 betainc", a1_betainc),
        ("A2 gammainc", a2_gammainc),
        ("A2b log_gammainc_pair", a2b_log_gammainc_pair),
        ("A3 beta quantile", a3_beta_quantile),
        ("A4 gamma quantile", a4_gamma_quantile),
        ("A5 gradients", lambda: a5_gradients(int(sys.argv[2]), int(sys.argv[3]))),
    ):
        t = time.perf_counter()
        results[name] = fn()
        print(f"{name}: {time.perf_counter() - t:.0f} s", flush=True)
        with open(path, "w") as f:
            json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
