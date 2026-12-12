"""Accuracy of the special functions of ``kleros._math`` against scipy (design 0021).

``python accuracy.py <label>`` writes ``results/accuracy_<label>.json``: for every function
and dtype, the largest absolute error and the largest relative error of the smaller tail
(``min(P, 1 - P)`` for a probability, the value itself otherwise), over grids that reach
far into the tails. The arguments are rounded to the dtype first and the reference is
computed in float64 at the rounded arguments, so the errors are the function's own.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy import special as sc

from kleros import _math

RESULTS = Path(__file__).parent / "results"
DTYPES = {"float32": torch.float32, "float64": torch.float64}


def _rounded(dtype: torch.dtype, *arrays: np.ndarray) -> list[np.ndarray]:
    return [torch.as_tensor(a, dtype=dtype).double().numpy() for a in arrays]


def _t(a: np.ndarray, dtype: torch.dtype) -> torch.Tensor:
    return torch.as_tensor(a, dtype=dtype)


def _summary(
    value: np.ndarray, ref: np.ndarray, tail: np.ndarray | None = None, **args: np.ndarray
) -> dict:
    """Largest absolute error, and largest relative error where the reference is normal.

    ``args`` are the arguments, reported at the worst point of each error.
    """
    ok = np.isfinite(ref)
    err = np.abs(value - ref)
    out = {"points": int(ok.sum()), "abs": float(np.nanmax(np.where(ok, err, 0.0)))}
    scale = np.abs(ref) if tail is None else np.abs(tail)
    normal = ok & (scale > np.finfo(np.float32).tiny * 1e3)
    rel = np.where(normal, err / np.where(normal, scale, 1.0), 0.0)
    out["rel"] = float(np.nanmax(rel))
    out["nonfinite"] = int((ok & ~np.isfinite(value)).sum())
    if args:
        i, j = int(np.nanargmax(np.where(ok, err, 0.0))), int(np.nanargmax(rel))
        out["abs_at"] = {k: float(v[i]) for k, v in args.items()} | {"ref": float(ref[i])}
        out["rel_at"] = {k: float(v[j]) for k, v in args.items()} | {"ref": float(ref[j])}
    return out


# ---------------------------------------------------------------------------- grids

A_GAMMA = np.geomspace(0.01, 1e4, 49)
A_BETA = np.geomspace(0.05, 2e5, 19)
# Levels of P from 1e-30 to 1 - 1e-30: the arguments where the cdf takes them.
LEVELS = np.concatenate([np.geomspace(1e-30, 0.5, 31), 1 - np.geomspace(1e-16, 0.5, 17)[::-1]])


def gamma_grid() -> tuple[np.ndarray, np.ndarray]:
    a = np.repeat(A_GAMMA, LEVELS.size)
    p = np.tile(LEVELS, A_GAMMA.size)
    x = sc.gammaincinv(a, p)
    upper = np.tile(LEVELS < 0.5, A_GAMMA.size)
    x = np.where(upper, x, sc.gammainccinv(a, np.tile(1 - LEVELS, A_GAMMA.size)))
    keep = np.isfinite(x) & (x > 0)
    return a[keep], x[keep]


def beta_grid() -> tuple[np.ndarray, ...]:
    aa, bb = np.meshgrid(A_BETA, A_BETA, indexing="ij")
    a = np.repeat(aa.ravel(), LEVELS.size)
    b = np.repeat(bb.ravel(), LEVELS.size)
    p = np.tile(LEVELS, aa.size)
    x = sc.betaincinv(a, b, p)
    y = sc.betainccinv(b, a, p)  # 1 - x exactly where x is close to 1
    y = np.where(p < 0.5, 1 - x, y)
    x = np.where(p < 0.5, x, 1 - y)
    keep = (x > 0) & (y > 0) & np.isfinite(x)
    return a[keep], b[keep], x[keep], y[keep]


# ---------------------------------------------------------------------------- functions


def _regions(regions: dict[str, np.ndarray], value, ref, tail=None, **args) -> dict:
    """One summary per region; ``tail=inf`` leaves a point out of the relative error."""
    out = {}
    for name, keep in regions.items():
        if keep.any():
            sub = {k: v[keep] for k, v in args.items()}
            t = None if tail is None else tail[keep]
            out[name] = _summary(value[keep], ref[keep], t, **sub)
    return out


def m_gammainc(dtype: torch.dtype) -> dict:
    """P alone: absolute error, and relative error in the lower tail only (1 - P is lost)."""
    a, x = _rounded(dtype, *gamma_grid())
    p = sc.gammainc(a, x)
    v = _math.gammainc(_t(a, dtype), _t(x, dtype)).double().numpy()
    tail = np.where(p < 0.5, p, np.inf)
    regions = {"a<300": a < 300, "a>=300": a >= 300}
    return _regions(regions, v, p, tail, a=a, x=x)


def m_log_gammainc_pair(dtype: torch.dtype) -> dict:
    """Absolute error of log P and log Q: the relative error of P and of Q."""
    a, x = _rounded(dtype, *gamma_grid())
    lp, lq = _math.log_gammainc_pair(_t(a, dtype), _t(x, dtype))
    ref_p, ref_q = np.log(sc.gammainc(a, x)), np.log(sc.gammaincc(a, x))
    normal = x > np.finfo(np.float32 if dtype == torch.float32 else np.float64).tiny
    documented = (a >= 0.05) & (a < 300) & normal
    regions = {"documented": documented, "a<0.05": (a < 0.05) & normal, "a>=300": a >= 300}
    inf = np.full_like(a, np.inf)  # logs: the absolute error is what matters
    return {
        "log_p": _regions(regions, lp.double().numpy(), ref_p, inf, a=a, x=x),
        "log_q": _regions(regions, lq.double().numpy(), ref_q, inf, a=a, x=x),
    }


def m_betainc(dtype: torch.dtype) -> dict:
    """Absolute error, and relative error in the lower tail (the value, not 1 - value)."""
    a, b, x, y = _rounded(dtype, *beta_grid())
    # the reference at the arguments the function uses: x below 1/2, y above
    ref = np.where(x <= 0.5, sc.betainc(a, b, x), 1 - sc.betainc(b, a, y))
    v = _math.betainc(_t(a, dtype), _t(b, dtype), _t(x, dtype), _t(y, dtype)).double().numpy()
    tail = np.where(ref < 0.5, ref, np.inf)
    h = a * b / (a + b)
    regions = {"h<=1000": h <= 1000, "h>1000": h > 1000}
    return _regions(regions, v, ref, tail, a=a, b=b, x=x)


def m_log_betainc_lower(dtype: torch.dtype) -> dict:
    """Absolute error of log I for x <= 1/2: its relative error. Used with b = 1/2."""
    a, b, x, y = _rounded(dtype, *beta_grid())
    keep = x <= 0.5
    a, b, x, y = a[keep], b[keep], x[keep], y[keep]
    ref = np.log(sc.betainc(a, b, x))
    args = (_t(a, dtype), _t(b, dtype), _t(x, dtype), _t(y, dtype))
    v = _math.log_betainc_lower(*args).double().numpy()
    regions = {"b<=1": b <= 1, "b>1": b > 1}
    return _regions(regions, v, ref, np.full_like(a, np.inf), a=a, b=b, x=x)


def m_lgamma(dtype: torch.dtype) -> dict:
    (x,) = _rounded(dtype, np.geomspace(1e-6, 1e6, 2001))
    return _summary(_math.lgamma(_t(x, dtype)).double().numpy(), sc.gammaln(x))


def m_ndtr(dtype: torch.dtype) -> dict:
    (z,) = _rounded(dtype, np.linspace(-37, 8, 4501))
    ref = sc.ndtr(z)
    return _summary(_math.ndtr(_t(z, dtype)).double().numpy(), ref)


def m_log_ndtr_safe(dtype: torch.dtype) -> dict:
    (z,) = _rounded(
        dtype, np.concatenate([-np.geomspace(1e4, 1e-3, 2001), np.linspace(0, 30, 301)])
    )
    return _summary(_math.log_ndtr_safe(_t(z, dtype)).double().numpy(), sc.log_ndtr(z))


def m_ndtri(dtype: torch.dtype) -> dict:
    p = np.concatenate([np.geomspace(1e-30, 0.5, 1001)])
    (p,) = _rounded(dtype, p)
    ref = sc.ndtri(p)
    v = _math.ndtri(_t(p, dtype), _t(1 - p, dtype)).double().numpy()
    return _summary(v, ref)


def m_ndtri_log(dtype: torch.dtype) -> dict:
    (lp,) = _rounded(dtype, -np.geomspace(1e-8, 1e6, 2001))
    ref = sc.ndtri_exp(lp)
    lq = np.log(-np.expm1(lp))
    v = _math.ndtri_log(_t(lp, dtype), _t(lq, dtype)).double().numpy()
    return _summary(v, ref)


def m_bessel(dtype: torch.dtype) -> dict:
    out = {}
    (k,) = _rounded(dtype, np.geomspace(1e-3, 1e6, 1001))
    for nu in (0.0, 0.5, 1.0, 4.5, 50.0, 511.5):
        ref = np.log(sc.ive(nu, k)) - nu * np.log(k)
        v = _math.log_bessel_iv_scaled(nu, _t(k, dtype)).double().numpy()
        out[f"nu={nu:g}"] = _summary(v, ref)
    return out


def m_expm1(dtype: torch.dtype) -> dict:
    (x,) = _rounded(
        dtype, np.concatenate([-np.geomspace(1e-10, 50, 1001), np.geomspace(1e-10, 50, 1001)])
    )
    return _summary(_math.expm1(_t(x, dtype)).double().numpy(), np.expm1(x))


def m_log1p(dtype: torch.dtype) -> dict:
    (x,) = _rounded(
        dtype, np.concatenate([-np.geomspace(1e-10, 0.999, 1001), np.geomspace(1e-10, 1e6, 1001)])
    )
    return _summary(_math.log1p(_t(x, dtype)).double().numpy(), np.log1p(x))


def m_erf_small(dtype: torch.dtype) -> dict:
    (x,) = _rounded(
        dtype, np.concatenate([-np.geomspace(1e-10, 0.5, 501), np.geomspace(1e-10, 0.5, 501)])
    )
    return _summary(_math.erf_small(_t(x, dtype)).double().numpy(), sc.erf(x))


def m_ein_exp(dtype: torch.dtype) -> dict:
    (t,) = _rounded(dtype, np.linspace(-20, 6, 1301))
    u = np.exp(t)
    # Ein(u) = E1(u) + gamma + log u, and its series where that difference cancels
    big = sc.exp1(u) + np.euler_gamma + t
    small = -sc.expm1(0) * 0  # placeholder, replaced below
    k = np.arange(1, 40)
    terms = ((-1.0) ** (k + 1))[None, :] * u[:, None] ** k[None, :] / (k * sc.factorial(k))[None, :]
    small = terms.sum(-1)
    ref = np.where(u < 1, small, big)
    return _summary(_math.ein_exp(_t(t, dtype)).double().numpy(), ref)


def m_weibull_moments(dtype: torch.dtype) -> dict:
    (k,) = _rounded(dtype, np.geomspace(0.05, 1e4, 801))
    m, s = _math.weibull_moments(_t(k, dtype))
    ref_m = sc.gamma(1 + 1 / k)
    ref_s = np.sqrt(np.exp(sc.gammaln(1 + 2 / k)) - ref_m**2)
    # direct reference cancels at large k: use the log-space variance there
    d = sc.gammaln(1 + 2 / k) - 2 * sc.gammaln(1 + 1 / k)
    ref_s = np.where(k > 4, ref_m * np.sqrt(np.expm1(d)), ref_s)
    return {"mean": _summary(m.double().numpy(), ref_m), "std": _summary(s.double().numpy(), ref_s)}


FUNCTIONS = {
    "gammainc": m_gammainc,
    "log_gammainc_pair": m_log_gammainc_pair,
    "betainc": m_betainc,
    "log_betainc_lower": m_log_betainc_lower,
    "lgamma": m_lgamma,
    "ndtr": m_ndtr,
    "log_ndtr_safe": m_log_ndtr_safe,
    "ndtri": m_ndtri,
    "ndtri_log": m_ndtri_log,
    "log_bessel_iv_scaled": m_bessel,
    "expm1": m_expm1,
    "log1p": m_log1p,
    "erf_small": m_erf_small,
    "ein_exp": m_ein_exp,
    "weibull_moments": m_weibull_moments,
}


def _flatten(r: dict, prefix: str = "") -> list[tuple[str, dict]]:
    if "abs" in r and "rel" in r and "points" in r:
        return [(prefix or "all", r)]
    out = []
    for k, v in r.items():
        if isinstance(v, dict):
            out += _flatten(v, f"{prefix}/{k}" if prefix else k)
    return out


def main() -> None:
    label = sys.argv[1] if len(sys.argv) > 1 else "current"
    only = sys.argv[2:] or list(FUNCTIONS)
    out: dict = {}
    for name in only:
        out[name] = {}
        for dname, dtype in DTYPES.items():
            with torch.no_grad():
                out[name][dname] = FUNCTIONS[name](dtype)
            for key, r in _flatten(out[name][dname]):
                print(f"{name:22} {key:24} {dname:8} abs {r['abs']:.1e} rel {r['rel']:.1e}")
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"accuracy_{label}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
