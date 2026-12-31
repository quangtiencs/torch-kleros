"""Every error bound of the "Special functions" table of ``CATALOG.md``, measured.

The bounds are read from ``CATALOG.md``: in the last column of the table, each number
written with a negative exponent (``6e-6``, ``1.4e-8``) is a claim, and ``CLAIMS`` holds one
measurement for it, in the order of the row. A number changed, added or removed in the
table without its measurement here fails :func:`test_every_bound_has_a_measurement`.

Each measurement returns the largest error on a grid that covers the domain the table
states, its switch points and its ends, against mpmath or scipy at the rounded argument.
It must stay within the bound, and above a tenth of it: a bound the code has outgrown is
re-measured rather than left to drift from it.
"""

from __future__ import annotations

import functools
import math
import re
from collections.abc import Callable
from pathlib import Path

import mpmath
import numpy as np
import pytest
import torch
from scipy import special, stats

from kleros import _math

F32, F64 = torch.float32, torch.float64
CATALOG = Path(__file__).parents[1] / "CATALOG.md"
TIGHTNESS = 10  # a bound may exceed the measured error by at most this factor
_BOUND = re.compile(r"(?<![\w.])\d+(?:\.\d+)?e-\d+\b")


def _t(x, dtype: torch.dtype) -> torch.Tensor:
    return torch.as_tensor(np.asarray(x, dtype=np.float64), dtype=dtype)


def _rounded(x, dtype: torch.dtype) -> np.ndarray:
    """``x`` rounded to ``dtype`` and back: the argument the function really receives."""
    return _t(x, dtype).double().numpy()


def _relative(got: np.ndarray, ref: np.ndarray, floor: float = 0.0) -> float:
    """Largest ``|got - ref| / max(floor, |ref|)``."""
    return float(np.max(np.abs(got - ref) / np.maximum(floor, np.abs(ref))))


def _mp(fn: Callable[[mpmath.mpf], mpmath.mpf], x: np.ndarray, dps: int = 40) -> np.ndarray:
    mpmath.mp.dps = dps
    return np.array([float(fn(mpmath.mpf(float(v)))) for v in x])


# ---------------------------------------------------------------- lgamma, stirling_rem


def _lgamma(dtype: torch.dtype) -> float:
    # The largest float32 error is near x = 3, where lgamma is about 1.
    x = np.concatenate([np.logspace(-30, 30, 1201), np.linspace(0.3, 6, 57001)])
    x = _rounded(x, dtype)
    ref = np.array([math.lgamma(v) for v in x])
    return _relative(_math.lgamma(_t(x, dtype)).double().numpy(), ref, floor=1.0)


def _stirling_reference(a: np.ndarray) -> np.ndarray:
    return _mp(
        lambda v: (
            mpmath.loggamma(v) - ((v - 0.5) * mpmath.log(v) - v) - mpmath.log(2 * mpmath.pi) / 2
        ),
        a,
    )


_STIRLING_BELOW = np.logspace(-4, 0, 400)[:-1]
_STIRLING_ABOVE = np.linspace(1, 10, 2000)[:-1]


def _stirling(fn: Callable[[torch.Tensor], torch.Tensor], a: np.ndarray, dtype) -> float:
    a = _rounded(a, dtype)
    return float(np.max(np.abs(fn(_t(a, dtype)).double().numpy() - _stirling_reference(a))))


# ---------------------------------------------------------------- digamma (design 0027)


def _digamma(dtype: torch.dtype) -> float:
    x = np.concatenate([np.logspace(-6, 8, 1500), np.linspace(0.05, 12, 6000)])
    x = _rounded(x, dtype)
    ref = _mp(mpmath.digamma, x)
    return _relative(_math.digamma(_t(x, dtype)).double().numpy(), ref, floor=1.0)


def _rem_derivative(dtype: torch.dtype, below_one: bool) -> float:
    """Absolute from ``a = 1`` in float32, relative to ``max(1, |r'|)`` otherwise."""
    if below_one:
        a = np.logspace(-6, 0, 600)[:-1]
    else:
        a = np.concatenate([np.linspace(1, 10, 4000), np.logspace(1, 8, 300)])
    a = _rounded(a, dtype)
    ref = _mp(lambda v: mpmath.digamma(v) - mpmath.log(v) + 1 / (2 * v), a)
    got = _math.stirling_rem_derivative_safe(_t(a, dtype)).double().numpy()
    if below_one or dtype == F64:
        return _relative(got, ref, floor=1.0)
    return float(np.max(np.abs(got - ref)))


# ---------------------------------------------------------------- normal distribution


def _ndtr_lower_tail(dtype: torch.dtype) -> float:
    # Down to the smallest normal float: below it float32 keeps fewer digits.
    # scipy's own ndtr loses 2e-13 near z = -37.
    z = _rounded(np.linspace(-37.5, -3, 2071), dtype)
    ref = _mp(mpmath.ncdf, z)
    keep = ref >= torch.finfo(dtype).tiny
    got = _math.ndtr(_t(z[keep], dtype)).double().numpy()
    return _relative(got, ref[keep])


def _ndtri(dtype: torch.dtype) -> float:
    smallest = 1e-300 if dtype == F64 else 1e-37
    p = np.concatenate([np.geomspace(smallest, 0.5, 30000), np.linspace(0.01, 0.5, 4901)])
    p = _rounded(p, dtype)
    lower = _math.ndtri(_t(p, dtype), _t(1 - p, dtype)).double().numpy()
    upper = _math.ndtri(_t(1 - p, dtype), _t(p, dtype)).double().numpy()
    ref = special.ndtri(p)
    return float(max(np.max(np.abs(lower - ref)), np.max(np.abs(upper + ref))))


def _log_ndtr_reference(x: np.ndarray) -> np.ndarray:
    return _mp(lambda v: mpmath.log(mpmath.ncdf(v)), x, dps=400)


def _log_ndtr_safe(dtype: torch.dtype) -> float:
    # float32 has its largest error near x = 1.4; float64 below the switch at -1.5.
    x = np.concatenate(
        [-np.geomspace(1e4, 1.5, 600), np.linspace(-1.5, 3, 451), np.linspace(3, 37, 341)]
    )
    if dtype == F32:
        x = x[x < 13]  # above, log Phi(x) is not a normal float32
    x = _rounded(x, dtype)
    got = _math.log_ndtr_safe(_t(x, dtype)).double().numpy()
    return _relative(got, _log_ndtr_reference(x))


def _ndtri_log(dtype: torch.dtype) -> float:
    """Relative to ``max(1, |z|)``: next to the median ``z`` is a difference of logs."""
    log_p = -np.geomspace(6e8, 1e-3, 600)
    log_p = np.concatenate([log_p, math.log(0.5) + np.linspace(-0.05, 0.05, 41)])
    log_p = _rounded(log_p[log_p < 0], dtype)
    t = _t(log_p, dtype)
    got = _math.ndtri_log(t, torch.log(-torch.expm1(t))).double().numpy()
    mpmath.mp.dps = 60
    ref = []
    for lp in log_p:
        guess = -math.sqrt(-2 * lp) if lp < -1 else 0.0
        ref.append(float(mpmath.findroot(lambda v, lp=lp: mpmath.log(mpmath.ncdf(v)) - lp, guess)))
    return _relative(got, np.array(ref), floor=1.0)


def _log_ndtr(dtype: torch.dtype, gradient: bool) -> float:
    x = np.concatenate(
        [-np.logspace(6, -2, 300), np.linspace(-30, 8, 1521), np.linspace(8, 37, 30)]
    )
    t = _t(x, dtype).requires_grad_()
    value = _math.log_ndtr(t)
    (grad,) = torch.autograd.grad(value.sum(), t)
    x = t.detach().double().numpy()
    if not gradient:
        ref = special.log_ndtr(x)
        keep = np.abs(ref) >= torch.finfo(dtype).tiny
        return _relative(value.detach().double().numpy()[keep], ref[keep])
    ref = _mp(lambda v: mpmath.npdf(v) / mpmath.ncdf(v), x)
    keep = ref >= torch.finfo(dtype).tiny
    return _relative(grad.double().numpy()[keep], ref[keep])


def _erf_small(dtype: torch.dtype) -> float:
    x = _rounded(
        np.concatenate([np.linspace(-0.5, 0.5, 4001), np.geomspace(1e-30, 0.5, 300)]), dtype
    )
    keep = x != 0
    ref = _mp(mpmath.erf, x[keep])
    return _relative(_math.erf_small(_t(x[keep], dtype)).double().numpy(), ref)


def _expm1(dtype: torch.dtype, small: bool) -> float:
    x = np.concatenate([-np.logspace(-30, 0.5, 4000), np.logspace(-30, 0.5, 4000)])
    x = _rounded(x, dtype)
    x = x[(np.abs(x) < 0.1) == small]
    ref = np.array([math.expm1(v) for v in x])
    return _relative(_math.expm1(_t(x, dtype)).double().numpy(), ref)


# ---------------------------------------------------------------- incomplete gamma


def _gammainc_series(dtype: torch.dtype) -> float:
    """``a < 300``, from 6 standard deviations below the mean to 60 above, and far tails."""
    a = np.repeat(np.geomspace(0.05, 299.9, 60), 100)
    z = np.tile(np.concatenate([np.linspace(-6, 60, 80), np.zeros(20)]), 60)
    x = np.maximum(a + z * np.sqrt(a), 1e-30)
    x[z == 0] = np.tile(np.logspace(-30, 7, 20), 60)[: int((z == 0).sum())]
    a, x = _rounded(a, dtype), _rounded(x, dtype)
    got = _math.gammainc(_t(a, dtype), _t(x, dtype)).double().numpy()
    return float(np.max(np.abs(got - special.gammainc(a, x))))


def _log_gammainc_reference(a: float, x: float) -> tuple[float, float]:
    """``log P`` and ``log Q``, 40 digits: the series of ``P`` below ``a``, Legendre's
    continued fraction of ``Q`` above (mpmath's own ``gammainc`` fails there for large
    ``a``)."""
    mpmath.mp.dps = 40
    a, x = mpmath.mpf(a), mpmath.mpf(x)
    log_front = a * mpmath.log(x) - x - mpmath.loggamma(a)
    if x < a:
        log_p = log_front - mpmath.log(a) + mpmath.log(mpmath.hyp1f1(1, a + 1, x, maxterms=10**7))
        return float(log_p), float(mpmath.log(-mpmath.expm1(log_p)))
    tiny = mpmath.mpf(10) ** -300
    b = x + 1 - a
    c, d = 1 / tiny, 1 / b
    h = d
    for i in range(1, 10**7):
        an = -i * (i - a)
        b += 2
        d, c = an * d + b, b + an / c
        d, c = 1 / (d if d != 0 else tiny), c if c != 0 else tiny
        h *= d * c
        if abs(d * c - 1) < mpmath.mpf(10) ** -35:
            break
    log_q = log_front + mpmath.log(h)
    return float(mpmath.log(-mpmath.expm1(log_q))), float(log_q)


def _temme_points(dtype: torch.dtype) -> tuple[np.ndarray, np.ndarray]:
    """``a`` from 300 to 1e6: 38 standard deviations around the mean, and far tails."""
    rng = np.random.default_rng(1)
    a = np.exp(rng.uniform(np.log(300), np.log(1e6), 600))
    x = a + rng.uniform(-38, 38, a.size) * np.sqrt(a)
    a = np.concatenate([a, a[:200], [300.0] * 7])
    tails = a[600:800] * np.exp(rng.uniform(np.log(1e-4), np.log(1e3), 200))
    x = np.concatenate([x, tails, 300 + np.array([-17, -1, -1e-3, 0, 1e-3, 1, 17.0])])
    keep = x > 0
    return _rounded(a[keep], dtype), _rounded(x[keep], dtype)


def _gammainc_temme_f64() -> float:
    a, x = _temme_points(F64)
    got = _math.gammainc(_t(a, F64), _t(x, F64)).numpy()
    ref = np.array(
        [math.exp(_log_gammainc_reference(ai, xi)[0]) for ai, xi in zip(a, x, strict=True)]
    )
    return float(np.max(np.abs(got - ref)))


def _gammainc_temme_f32() -> float:
    """``a`` from 300 to 1e6: the points of float64, six standard deviations around the
    mean, and the band just beyond ``|x/a - 1| = 0.01``, where ``eta`` switches from its
    series to ``x/a - 1 - log1p(x/a - 1)``, whose float32 difference loses digits."""
    a, x = _temme_points(F32)
    bulk = np.repeat(np.geomspace(300, 1e6, 60), 121)
    z = np.tile(np.linspace(-6, 6, 121), 60)
    band = np.repeat(np.geomspace(300, 1e6, 200), 202)
    beyond = np.linspace(0.01, 0.013, 101)
    lm1 = np.tile(np.concatenate([beyond, -beyond]), 200)
    a = np.concatenate([a, _rounded(bulk, F32), _rounded(band, F32)])
    x_bulk, x_band = bulk + z * np.sqrt(bulk), band * (1 + lm1)
    x = np.concatenate([x, _rounded(x_bulk, F32), _rounded(x_band, F32)])
    got = _math.gammainc(_t(a, F32), _t(x, F32)).double().numpy()
    return float(np.max(np.abs(got - special.gammainc(a, x))))


def _gamma_pair_points(dtype: torch.dtype) -> tuple[np.ndarray, np.ndarray]:
    """Shapes in [0.05, 299]: x at uniform levels, and x packed just above the split."""
    rng = np.random.default_rng(0)
    a = np.exp(rng.uniform(math.log(0.05), math.log(299.0), 20_000))
    x = special.gammaincinv(a, rng.uniform(1e-4, 1 - 1e-4, a.size))
    a2 = np.exp(rng.uniform(math.log(0.05), math.log(299.0), 20_000))
    x2 = a2 + np.sqrt(a2) + 1 + rng.uniform(0, 0.5, a2.size) * np.sqrt(a2)
    a, x = _rounded(np.concatenate([a, a2]), dtype), _rounded(np.concatenate([x, x2]), dtype)
    keep = x >= torch.finfo(dtype).tiny  # normal floats, as the table states
    return a[keep], x[keep]


def _log_gammainc_pair_series(dtype: torch.dtype) -> float:
    a, x = _gamma_pair_points(dtype)
    log_p, log_q = (v.double().numpy() for v in _math.log_gammainc_pair(_t(a, dtype), _t(x, dtype)))
    return float(
        max(
            np.max(np.abs(log_p - np.log(special.gammainc(a, x)))),
            np.max(np.abs(log_q - np.log(special.gammaincc(a, x)))),
        )
    )


def _log_gammainc_pair_temme(dtype: torch.dtype) -> float:
    a, x = _temme_points(dtype)
    log_p, log_q = (v.double().numpy() for v in _math.log_gammainc_pair(_t(a, dtype), _t(x, dtype)))
    ref = np.array([_log_gammainc_reference(ai, xi) for ai, xi in zip(a, x, strict=True)])
    return max(_relative(log_p, ref[:, 0], floor=1.0), _relative(log_q, ref[:, 1], floor=1.0))


# ---------------------------------------------------------------- incomplete beta


def _betainc_errors(a, b, x, dtype: torch.dtype) -> np.ndarray:
    """Errors against scipy, ``y = 1 - x`` rounded once in the dtype."""
    xt = _t(x, dtype)
    yt = 1 - xt if dtype == F64 else _t(1 - x, dtype)
    got = _math.betainc(_t(a, dtype), _t(b, dtype), xt, yt).double().numpy()
    ad, bd, xd, yd = (_rounded(v, dtype) for v in (a, b, x, 1 - x))
    ref = np.where(xd > 0.5, 1 - special.betainc(bd, ad, yd), special.betainc(ad, bd, xd))
    return np.abs(got - ref)


def _betainc(dtype: torch.dtype, paulson: bool = True) -> float:
    """Shapes on both sides of the switch to Paulson's approximation, 9 sd around the mean.

    The last block puts either shape up to 1e8, the other below 1e5: where the mean is
    near 0 or 1, Paulson's approximation rounded its logs to 1.6e-4 in float32.
    ``paulson=False`` keeps the continued fraction and the series alone.
    """
    rng = np.random.default_rng(0)
    a = np.exp(rng.uniform(np.log(0.1), np.log(1e5), 80000))
    b = np.exp(rng.uniform(np.log(0.1), np.log(3e6), 80000))
    near = rng.uniform(5, 2100, (2, 40000))
    large = np.exp(rng.uniform(np.log(1e3), np.log(1e8), 40000))
    small = np.exp(rng.uniform(np.log(0.1), np.log(1e5), 40000))
    flip = rng.random(40000) < 0.5
    a = np.concatenate([a, near[0], np.where(flip, large, small)])
    b = np.concatenate([b, near[1], np.where(flip, small, large)])
    if dtype == F32:
        keep = np.minimum(a, b) < 1e5
        a, b = a[keep], b[keep]
    sd = np.sqrt(a * b / ((a + b) ** 2 * (a + b + 1)))
    x = np.clip(a / (a + b) + rng.uniform(-9, 9, a.size) * sd, 1e-300, 1 - 1e-16)
    if dtype == F32:
        x = np.clip(x, 1e-30, 1 - 1e-7)
    err = _betainc_errors(a, b, x, dtype)
    if not paulson:
        a, b = _rounded(a, dtype), _rounded(b, dtype)
        below = (np.minimum(a, b) < 1) | (a * b / (a + b) <= _math.BETAINC_SWITCHES[dtype])
        err = err[below]
    return float(err.max())


def _betainc_tails() -> float:
    """float32, every ``x``: shapes from 1e-4 to 1e8, ``min(a, b) < 1e5``.

    The second block packs one small and one large shape with ``x (a + b)`` up to 700 on
    the far side of the mean: for the series, where the result is near 0 or 1 and its
    prefactor and the log of its sum, each several hundred, cancel (2e-4 with the 512
    terms before design 0039).
    """
    rng = np.random.default_rng(1)
    a = np.exp(rng.uniform(np.log(1e-4), np.log(1e8), 150000))
    b = np.exp(rng.uniform(np.log(1e-4), np.log(1e8), 150000))
    x = special.expit(rng.uniform(-40, 40, a.size))
    small = np.exp(rng.uniform(np.log(1e-4), np.log(30), 150000))
    large = np.exp(rng.uniform(np.log(10), np.log(1e8), 150000))
    far = np.exp(rng.uniform(0, np.log(700), 150000)) / (small + large)
    keep = far < 0.5
    small, large, far = small[keep], large[keep], far[keep]
    flip = rng.random(small.size) < 0.5
    a = np.concatenate([a, np.where(flip, large, small)])
    b = np.concatenate([b, np.where(flip, small, large)])
    x = np.concatenate([x, np.where(flip, 1 - far, far)])
    keep = np.minimum(a, b) < 1e5
    a, b, x = a[keep], b[keep], np.clip(x[keep], 1e-30, 1 - 1e-7)
    return float(_betainc_errors(a, b, x, F32).max())


# ---------------------------------------------------------------- Weibull


def _weibull(k_low: float, k_high: float) -> float:
    k = np.concatenate([[3.9, 4.0], np.geomspace(k_low, 1e6, 300)])
    k = k[k <= k_high] if k_high else k
    mean, sd = _math.weibull_moments(_t(k, F32))
    k = _rounded(k, F32)
    ref_mean = _mp(lambda v: mpmath.gamma(1 + 1 / v), k)
    ref_sd = _mp(lambda v: mpmath.sqrt(mpmath.gamma(1 + 2 / v) - mpmath.gamma(1 + 1 / v) ** 2), k)
    return max(_relative(mean.double().numpy(), ref_mean), _relative(sd.double().numpy(), ref_sd))


# ---------------------------------------------------------------- Student's t


def _student_t_ppf_mpmath(q: float, df: float, start: float) -> float:
    """The exact quantile of the float ``q``: Newton on ``log F`` from ``start``, 60 digits."""
    mpmath.mp.dps = 60
    if q > 0.5:
        return -_student_t_ppf_mpmath(1 - q, df, -start)
    nu, half = mpmath.mpf(df), mpmath.mpf(1) / 2
    log_c = mpmath.loggamma((nu + 1) / 2) - mpmath.loggamma(nu / 2) - mpmath.log(nu * mpmath.pi) / 2
    t, log_q = mpmath.mpf(start), mpmath.log(q)
    for _ in range(100):
        f = mpmath.betainc(nu / 2, half, 0, nu / (nu + t * t), regularized=True) / 2
        density = mpmath.exp(log_c - (nu + 1) / 2 * mpmath.log1p(t * t / nu))
        step = (mpmath.log(f) - log_q) * f / density
        t = t - step if t - step < 0 else t / 2
        if abs(step) < abs(t) * mpmath.mpf(10) ** -30:
            break
    return float(t)


@functools.cache
def _student_t_ppf_errors() -> dict[float, float]:
    """The largest relative error of each ``df``, over levels from 1e-300 to the median."""
    lower = np.concatenate([np.geomspace(1e-300, 0.5, 30), np.linspace(0.01, 0.49, 13)])
    levels = [*lower, 0.5 - 1e-10, 0.5 + 1e-10, 0.9, 1 - 1e-8, 1 - 1e-14, 1 - 2**-53]
    errors = {}
    for df in (0.3, 1, 3, 30, 300, 1e3, 1e4, 1e5, 1e6):
        errors[df] = 0.0
        for q in map(float, levels):
            got = _math.student_t_ppf(q, df)
            if abs(got) > 1e140 or got == 0:  # beyond the bracket for heavy tails
                continue
            ref = _student_t_ppf_mpmath(q, df, got)
            errors[df] = max(errors[df], abs(got - ref) / abs(ref))
    return errors


def _student_t_ppf(largest_df: float) -> float:
    return max(e for df, e in _student_t_ppf_errors().items() if df <= largest_df)


_CHEB_Z = np.concatenate([-np.geomspace(1e-6, 1e12, 2000), [0.0], np.geomspace(1e-6, 1e12, 2000)])


def _student_t_cdf_reference(z: np.ndarray, df: float) -> np.ndarray:
    # The arctan form of df = 1 is exact; scipy's betainc loses 1e-11 there.
    return 0.5 + np.arctan(z) / np.pi if df == 1.0 else stats.t.cdf(z, df)


def _cheb_cdf(fit: torch.dtype, evaluate: torch.dtype, dfs) -> float:
    worst = 0.0
    for df in dfs:
        coeffs = _math.student_t_cdf_chebyshev(df, fit)
        assert coeffs is not None, df
        z = _rounded(_CHEB_Z, evaluate)
        got = _math.student_t_cdf_cheb(_t(z, evaluate), df, coeffs).double().numpy()
        worst = max(worst, float(np.max(np.abs(got - _student_t_cdf_reference(z, df)))))
    return worst


def _cheb_log_tail(dtype: torch.dtype, dfs) -> float:
    """``log P(T > t)`` for ``t >= 0``, its domain, up to ``t = 1e30``."""
    t = _rounded(np.concatenate([[0.0], np.geomspace(1e-6, 1e30, 600)]), dtype)
    worst = 0.0
    for df in dfs:
        coeffs = _math.student_t_cdf_chebyshev(df, dtype)
        assert coeffs is not None, df
        got = _math.student_t_log_tail_cheb(_t(t, dtype), df, coeffs).double().numpy()
        nu = mpmath.mpf(df)
        ref = _mp(
            lambda v, nu=nu: mpmath.log(
                mpmath.betainc(nu / 2, 0.5, 0, nu / (nu + v * v), regularized=True) / 2
            ),
            t,
        )
        worst = max(worst, _relative(got, ref, floor=1.0))
    return worst


# ---------------------------------------------------------------- Bessel


BESSEL_ORDERS = (0.0, 0.5, 1.0, 4.0, 11.5, 63.5, 383.0, 511.5)
BESSEL_KAPPAS = np.array([1e-6, 1e-3, 0.1, 1.0, 5.0, 14.9, 15.1, 30.0, 100.0, 1e3, 1e4, 1e5, 1e6])


def _bessel_reference(nu: float, kappas: np.ndarray):
    mpmath.mp.dps = 50
    g, gap, var = [], [], []
    for k in map(mpmath.mpf, kappas):
        i0, i1 = mpmath.besseli(nu, k), mpmath.besseli(nu + 1, k)
        a = i1 / i0
        g.append(float(mpmath.log(i0) - nu * mpmath.log(k) - k))
        gap.append(float(1 - a))
        var.append(float(1 - a * a - (2 * nu + 1) * a / k))
    return np.array(g), np.array(gap), np.array(var)


def _log_bessel(dtype: torch.dtype) -> float:
    worst = 0.0
    for nu in BESSEL_ORDERS:
        k = _rounded(BESSEL_KAPPAS, dtype)
        want, _, _ = _bessel_reference(nu, k)
        got = _math.log_bessel_iv_scaled(nu, _t(k, dtype)).double().numpy()
        worst = max(worst, _relative(got, want, floor=1.0))
    return worst


def _bessel_ratio(dtype: torch.dtype) -> float:
    worst = 0.0
    for nu in BESSEL_ORDERS:
        k = _rounded(BESSEL_KAPPAS, dtype)
        _, gap, var = _bessel_reference(nu, k)
        log_a, got_var = _math.bessel_ratio_moments(nu, _t(k, dtype))
        got_gap = -torch.expm1(log_a.double()).numpy()
        worst = max(worst, _relative(got_gap, gap), _relative(got_var.double().numpy(), var))
    return worst


# ---------------------------------------------------------------- Ein


def _ein_exp(dtype: torch.dtype, gradient: bool) -> float:
    switch = _math.EIN_LOG_SWITCH
    edge = [switch, switch - 1e-6, switch + 1e-6, 20.0, 80.0, 500.0]
    t = _t(np.concatenate([np.linspace(-40, 6, 1841), edge]), dtype).requires_grad_()
    value = _math.ein_exp(t)
    (grad,) = torch.autograd.grad(value.sum(), t)
    x = t.detach().double().numpy()
    if gradient:
        return _relative(grad.double().numpy(), -np.expm1(-np.exp(x)))
    mpmath.mp.dps = 40

    def ref(v: float) -> float:
        e = mpmath.exp(mpmath.mpf(v))
        return (
            float(mpmath.e1(e) + mpmath.mpf(v) + mpmath.euler) if v > -30 else float(e - e * e / 4)
        )

    return _relative(value.detach().double().numpy(), np.array([ref(v) for v in x]))


def _vonmises_crps(dtype: torch.dtype) -> float:
    """Against the Fourier series of the score, summed exactly from scipy's Bessel ratios."""

    def reference(a: np.ndarray, k: float) -> np.ndarray:
        n = np.arange(1, int(12 * math.sqrt(k) + 60), 2, dtype=np.float64)
        r = special.ive(n, k) / special.ive(0, k)
        sums = [math.fsum((r * np.cos(n * v) - r * r / 2) / n**2) for v in a]
        return math.pi / 4 - 4 / math.pi * np.array(sums)

    worst = 0.0
    for k in np.concatenate([np.logspace(-4, 6, 81), [49.9, 50.0, 50.1]]):
        k = float(_rounded(k, dtype))
        a = np.concatenate([np.linspace(0, np.pi, 81), np.linspace(0, 4 / max(k, 1) ** 0.5, 41)])
        a_t = _t(a, dtype)
        got = _math.vonmises_crps(a_t, torch.full_like(a_t, k)).double().numpy()
        worst = max(worst, _relative(got, reference(a_t.double().numpy(), k)))
    return worst


# ---------------------------------------------------------------- the claims


CLAIMS: dict[str, list[Callable[[], float]]] = {
    "lgamma": [lambda: _lgamma(F32), lambda: _lgamma(F64)],
    "stirling_rem": [
        lambda: _stirling(_math.stirling_rem, _STIRLING_ABOVE, F32),
        lambda: _stirling(_math.stirling_rem, _STIRLING_BELOW, F32),
        lambda: _stirling(_math._stirling_rem_lanczos, _STIRLING_ABOVE, F32),
        lambda: _stirling(_math._stirling_rem_lanczos, _STIRLING_BELOW, F32),
        lambda: _stirling(
            _math.stirling_rem,
            np.concatenate([_STIRLING_BELOW, _STIRLING_ABOVE, np.logspace(1, 6, 200)]),
            F64,
        ),
    ],
    "digamma": [lambda: _digamma(F64), lambda: _digamma(F32)],
    "stirling_rem_derivative_safe": [
        lambda: _rem_derivative(F32, False),
        lambda: _rem_derivative(F32, True),
        lambda: max(_rem_derivative(F64, False), _rem_derivative(F64, True)),
    ],
    "ndtr": [
        lambda: _ndtr_lower_tail(F64),
        lambda: _ndtr_lower_tail(F32),
        lambda: _ndtri(F64),
        lambda: _ndtri(F32),
    ],
    "gammainc": [
        lambda: _gammainc_series(F32),
        _gammainc_temme_f32,
        lambda: _gammainc_series(F64),
        _gammainc_temme_f64,
    ],
    "log_gammainc_pair": [
        lambda: _log_gammainc_pair_series(F64),
        lambda: _log_gammainc_pair_series(F32),
        lambda: _log_gammainc_pair_temme(F64),
        lambda: _log_gammainc_pair_temme(F32),
    ],
    "expm1": [
        lambda: _expm1(F64, True),
        lambda: _expm1(F64, False),
        lambda: _expm1(F32, True),
        lambda: _expm1(F32, False),
    ],
    "betainc": [
        lambda: _betainc(F32),
        _betainc_tails,
        lambda: _betainc(F64),
        lambda: _betainc(F64, paulson=False),
    ],
    "weibull_moments": [lambda: _weibull(0.1, 0), lambda: _weibull(0.05, 0.1)],
    "student_t_ppf": [lambda: _student_t_ppf(1e4), lambda: _student_t_ppf(1e6)],
    "student_t_cdf_cheb": [
        lambda: _cheb_cdf(F64, F64, (0.3, 1.0, 4.0, 30.0, 100.0, 269.0)),
        lambda: _cheb_cdf(F32, F64, (0.3, 1.0, 4.0, 30.0, 100.0, 1000.0, 1897.0)),
        lambda: _cheb_cdf(F32, F32, (1000.0,)),
    ],
    "student_t_log_tail_cheb": [
        lambda: _cheb_log_tail(F64, (0.3, 1.0, 4.0, 30.0, 100.0, 269.0)),
        lambda: _cheb_log_tail(F32, (0.3, 1.0, 4.0, 30.0, 1000.0, 1897.0)),
    ],
    "log_ndtr_safe": [lambda: _log_ndtr_safe(F64), lambda: _log_ndtr_safe(F32)],
    "ndtri_log": [lambda: _ndtri_log(F64), lambda: _ndtri_log(F32)],
    "log_bessel_iv_scaled": [lambda: _log_bessel(F64), lambda: _log_bessel(F32)],
    "bessel_ratio_moments": [lambda: _bessel_ratio(F64), lambda: _bessel_ratio(F32)],
    "log_ndtr": [lambda: _log_ndtr(F32, False), lambda: _log_ndtr(F32, True)],
    "ein_exp": [
        lambda: _ein_exp(F64, False),
        lambda: _ein_exp(F32, False),
        lambda: max(_ein_exp(F64, True), _ein_exp(F32, True)),
    ],
    "erf_small": [lambda: _erf_small(F64), lambda: _erf_small(F32)],
    "vonmises_crps": [lambda: _vonmises_crps(F64), lambda: _vonmises_crps(F32)],
}


def _table() -> dict[str, list[str]]:
    """The bounds of each row of the table, in order, keyed by the row's function."""
    text = CATALOG.read_text().split("## Special functions", 1)[1]
    rows = {}
    for line in text.splitlines():
        if not line.startswith("| `"):
            if rows and not line.startswith("|"):
                break
            continue
        cells = [c.strip() for c in line.strip("|").split(" | ")]
        name = re.match(r"`(\w+)", cells[0]).group(1)
        rows[name] = _BOUND.findall(cells[-1])
    return rows


def test_every_bound_has_a_measurement() -> None:
    table = _table()
    assert set(table) == set(CLAIMS)
    for name, bounds in table.items():
        assert len(bounds) == len(CLAIMS[name]), (name, bounds)


@pytest.mark.parametrize(
    ("name", "index"), [(n, i) for n, fns in CLAIMS.items() for i in range(len(fns))]
)
def test_bound_holds_and_is_tight(name: str, index: int) -> None:
    bound = float(_table()[name][index])
    measured = CLAIMS[name][index]()
    assert measured <= bound, f"{name}: measured {measured:.2g} above the bound {bound:g}"
    assert measured * TIGHTNESS >= bound, (
        f"{name}: measured {measured:.2g}, more than {TIGHTNESS} times below the bound "
        f"{bound:g}; write the measured bound in CATALOG.md"
    )
