"""Student's t in Python floats: entropies, Chebyshev cdf, quantiles."""

import functools
import math
from collections.abc import Sequence

import torch
from torch import Tensor

from kleros._math.basic import LOG_SQRT_2PI, log1p
from kleros._math.beta import BETAINC_SWITCH, BETAINC_TERMS
from kleros._math.gamma import _DIGAMMA_SERIES, DIGAMMA_SHIFT


def _stirling_rem_float(a: float) -> float:
    if a >= 10:
        inv2 = 1 / (a * a)
        return (1 / 12 - inv2 * (1 / 360 - inv2 * (1 / 1260 - inv2 / 1680))) / a
    return math.lgamma(a) - ((a - 0.5) * math.log(a) - a + LOG_SQRT_2PI)


def _digamma_half_step_float(x: float) -> float:
    """Return ``digamma(x + 1/2) - digamma(x) > 0`` without cancellation, in Python.

    Upward shifts add the positive terms ``1/(x + j) - 1/(x + j + 1/2)``; from 10, the
    difference of the asymptotic series, with ``log1p(1/(2x)) + 1/(2x (2x + 1))`` for its
    leading terms.
    """
    shift = 0.0
    while x < DIGAMMA_SHIFT:
        shift += 0.5 / (x * (x + 0.5))
        x += 1
    out = math.log1p(0.5 / x) + 1 / (2 * x * (2 * x + 1))
    for n, c in enumerate(_DIGAMMA_SERIES, start=1):
        out += c * ((x + 0.5) ** (-2 * n) - x ** (-2 * n))
    return out + shift


def _u_minus_log1p_float(u: float) -> float:
    """Return ``u - log1p(u) >= 0`` for ``0 < u``, from its series below 0.1."""
    if u >= 0.1:
        return u - math.log1p(u)
    out, term = 0.0, -u
    for n in range(2, 24):
        term *= -u
        out += term / n
    return out


def student_t_entropy_float(df: float) -> float:
    """Return the entropy of the standard Student's t distribution with ``df`` > 0.

    ``(df + 1)/2 (digamma((df + 1)/2) - digamma(df/2)) + log(sqrt(df) B(df/2, 1/2))``.
    The difference of digammas comes from :func:`_digamma_half_step_float`; from
    ``df = 40`` the beta term from Stirling's formula,
    ``log(2 pi)/2 + x (u - log1p(u)) + rem(x) - rem(x + 1/2)`` with ``x = df/2``,
    ``u = 1/(2x)``, so that nothing cancels as ``df`` grows to the normal's
    ``log(2 pi e)/2`` (design 0027).
    """
    x = df / 2
    if x < 2 * DIGAMMA_SHIFT:  # rem's series has 4 terms: 1.6e-15 from x = 20
        beta = 0.5 * math.log(df) + math.lgamma(x) + 0.5 * math.log(math.pi) - math.lgamma(x + 0.5)
    else:
        beta = (
            LOG_SQRT_2PI
            + x * _u_minus_log1p_float(0.5 / x)
            + (_stirling_rem_float(x) - _stirling_rem_float(x + 0.5))
        )
    return (df + 1) / 2 * _digamma_half_step_float(x) + beta


def multivariate_student_t_entropy_float(df: float, n: int) -> float:
    """Return the entropy of the standard ``n``-variate Student's t with ``df`` > 0.

    ``(df + n)/2 (digamma((df + n)/2) - digamma(df/2)) + n/2 log(df pi)
    + lgamma(df/2) - lgamma((df + n)/2)``, the joint entropy for an identity scale;
    ``n = 1`` is :func:`student_t_entropy_float`. The difference of digammas is a sum
    of ``n/2`` positive steps ``1/(x + j)``, with :func:`_digamma_half_step_float` for
    odd ``n``.
    From ``df = 40`` the rest comes from Stirling's formula as
    ``n/2 (log(2 pi) + 1) - (x + n/2 - 1/2) log1p(n/(2x)) + rem(x) - rem(x + n/2)``,
    ``x = df/2``, so that the terms of size ``n log df`` never cancel (design 0027).
    """
    x, h = df / 2, n / 2
    if n % 2:
        steps = _digamma_half_step_float(x) + sum(1 / (x + 0.5 + j) for j in range(n // 2))
    else:
        steps = sum(1 / (x + j) for j in range(n // 2))
    if x < 2 * DIGAMMA_SHIFT:
        rest = h * math.log(df * math.pi) + math.lgamma(x) - math.lgamma(x + h)
    else:
        rest = (
            h * (2 * LOG_SQRT_2PI + 1)
            - (x + h - 0.5) * math.log1p(h / x)
            + (_stirling_rem_float(x) - _stirling_rem_float(x + h))
        )
    return (x + h) * steps + rest


def _phi_ratio_float(num: float, den: float) -> float:
    r = num / den
    return (r - 1) - (math.log1p(r - 1) if r >= 0.5 else math.log(num) - math.log(den))


def _log_beta_prefactor_float(a: float, b: float, x: float, y: float) -> float:
    s = a + b
    return (
        -(a * _phi_ratio_float(x, a / s) + b * _phi_ratio_float(y, b / s))
        + 0.5 * math.log(a * b / s)
        - LOG_SQRT_2PI
        - (_stirling_rem_float(a) + _stirling_rem_float(b) - _stirling_rem_float(s))
    )


def _betainc_float(a: float, b: float, x: float, y: float) -> float:
    """Return the scalar float64 ``I_x(a, b)`` by the series and Paulson's approximation.

    The algorithm of :func:`betainc` before design 0039, which it keeps where
    ``min(a, b) < 1``, the shapes of its callers (``a = 1/2``); the series stops once its
    terms no longer change the sum.
    """
    if x <= 0.0:
        return 0.0
    if y <= 0.0:
        return 1.0
    if a * b / (a + b) > BETAINC_SWITCH:
        c1, c2 = 1 / (9 * a), 1 / (9 * b)
        lf3 = min(max((math.log(b / a) + math.log(x) - math.log(y)) / 3, -30.0), 30.0)
        f3 = math.exp(lf3)
        z = ((1 - c2) * math.expm1(lf3) + (c1 - c2)) / math.sqrt(c2 * f3 * f3 + c1)
        return 0.5 * math.erfc(-z / math.sqrt(2))
    swap = x > 0.5
    if swap:
        a, b, x, y = b, a, y, x
    log_pref = _log_beta_prefactor_float(a, b, x, y) - math.log(a)
    s = a + b
    total, term = 1.0, 0.0
    for n in range(BETAINC_TERMS - 1):
        term += math.log(x * (s + n) / (a + 1 + n))
        if term > 700:  # far above the mean: I = 1
            total = math.inf
            break
        total += math.exp(term)
        if term < math.log(total) - 40:
            break
    v = 1.0 if total == math.inf else min(math.exp(log_pref + math.log(total)), 1.0)
    return 1 - v if swap else v


# Chebyshev form of the standard Student's t cdf for a fixed df (design 0021). Coefficients
# come from STUDENT_T_CHEB_NODES points; a dtype keeps the terms above its tolerance, at most
# STUDENT_T_CHEB_MAX_DEGREE + 1, and None (use the exact cdf) when that is not enough.
STUDENT_T_CHEB_NODES = 96


STUDENT_T_CHEB_MAX_DEGREE = 40


STUDENT_T_CHEB_TOL = {torch.float32: 1e-8, torch.float64: 1e-14}


def _betacf_float(a: float, b: float, x: float) -> float:
    """Return the continued fraction of ``I_x(a, b) = x^a (1 - x)^b / (a B(a, b)) * cf``.

    The modified Lentz method on the even and odd terms of the classical fraction; it
    converges quickly for ``x < (a + 1) / (a + b + 2)`` and keeps relative accuracy.
    """
    tiny = 1e-300
    c, d = 1.0, 1.0 - (a + b) * x / (a + 1)
    d = 1 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 2000):
        m2 = 2 * m
        for num in (
            m * (b - m) * x / ((a + m2 - 1) * (a + m2)),
            -(a + m) * (a + b + m) * x / ((a + m2) * (a + m2 + 1)),
        ):
            d = 1 + num * d
            d = 1 / (d if abs(d) > tiny else tiny)
            c = 1 + num / c
            c = c if abs(c) > tiny else tiny
            h *= d * c
        if abs(d * c - 1) < 1e-17:
            break
    return h


def _student_t_h_float(u: float, df: float) -> float:
    """Return ``h(u) = F(t) / w^(df/2)`` for ``u in (-1, 0)``, ``w = 1 - u^2``.

    ``t = u sqrt(df / w)`` is the point with ``u = t / sqrt(df + t^2)``. With ``x = w`` and
    ``a = df / 2``, ``F(t) = I_x(a, 1/2) / 2``, so ``h = |u| cf / (2 a B(a, 1/2))`` from the
    continued fraction of :func:`_betacf_float`, which keeps relative accuracy and never
    forms ``w^a``. Beyond its range of fast convergence, ``F = (1 - I_{u^2}(1/2, a)) / 2``
    is not small and ``w^a >= ((a + 1) / (a + 5/2))^a > e^-1.5``.
    """
    w = (1 - u) * (1 + u)
    a = df / 2
    if w < (a + 1) / (a + 2.5):
        log_b = math.lgamma(a) + math.lgamma(0.5) - math.lgamma(a + 0.5)
        return abs(u) * _betacf_float(a, 0.5, w) / (2 * a) * math.exp(-log_b)
    return 0.5 * (1 - _betainc_float(0.5, a, u * u, w)) / math.pow(w, a)


@functools.lru_cache(maxsize=1024)
def _student_t_cheb_all(df: float) -> tuple[float, ...]:
    """All Chebyshev coefficients of ``h(u(s))``, ``u = (s - 1) / 2``, on ``s in [-1, 1]``."""
    n = STUDENT_T_CHEB_NODES
    nodes = [math.cos(math.pi * (j + 0.5) / n) for j in range(n)]
    values = [_student_t_h_float((s - 1) / 2, df) for s in nodes]
    coeffs = []
    for k in range(n):
        c = sum(v * math.cos(math.pi * k * (j + 0.5) / n) for j, v in enumerate(values))
        coeffs.append(c * (1 if k == 0 else 2) / n)
    return tuple(coeffs)


def student_t_cdf_chebyshev(df: float, dtype: torch.dtype) -> tuple[float, ...] | None:
    """Return the Chebyshev coefficients of :func:`student_t_cdf_cheb` for ``df`` and a dtype.

    The degree is the smallest after which the coefficients stay below a quarter of the
    dtype's tolerance (``STUDENT_T_CHEB_TOL``), the absolute error of the cdf. ``None`` when more
    than ``STUDENT_T_CHEB_MAX_DEGREE + 1`` terms would be needed: for large ``df``, where
    ``h`` dips by many orders of magnitude, the exact cdf is used instead.
    """
    coeffs = _student_t_cheb_all(float(df))
    tol = STUDENT_T_CHEB_TOL.get(dtype, STUDENT_T_CHEB_TOL[torch.float64])
    # The coefficients fall geometrically to a floor of rounding, about 1e-16: the degree
    # is where the next six are all below a quarter of the tolerance.
    for k in range(STUDENT_T_CHEB_MAX_DEGREE + 2):
        if max(abs(c) for c in coeffs[k : k + 6]) < tol / 4:
            return coeffs[:k]
    return None


def student_t_cdf_cheb(z: Tensor, df: float, coeffs: Sequence[float]) -> Tensor:
    """Return the standard Student's t cdf at ``z`` from its Chebyshev form, ONNX-safe.

    For ``z <= 0``, ``F(z) = w^(df/2) h(u)`` with ``w = df / (df + z^2)`` and
    ``u = -|z| / sqrt(df + z^2)``: ``h`` is analytic on ``[-1, 0]``, so its Chebyshev series
    in ``s = 2u + 1`` converges geometrically, and the factor ``w^(df/2)``, formed in log
    space, carries the polynomial tail. ``F(z) = 1 - F(-z)`` above 0. The series meets the
    tolerance that chose the coefficients (:func:`student_t_cdf_chebyshev`), 1e-8 in
    float32 and 1e-14 in float64; evaluated in float32, the rounding of ``w^(df/2)`` adds
    up to 4e-7 in absolute terms (at ``df = 1000``).
    """
    a = z.abs()
    zz = a * a
    log_w = -log1p(zz / df)
    s = 1 - 2 * a / torch.sqrt(df + zz)  # 2u + 1; at z^2 = inf it is 1, where w^(df/2) = 0
    lower = torch.exp(df / 2 * log_w) * _student_t_h(s, coeffs)
    return torch.where(z <= 0, lower, 1 - lower)


def _student_t_h(s: Tensor, coeffs: Sequence[float]) -> Tensor:
    """Return the Chebyshev series of ``h`` at ``s = 2u + 1`` (Clenshaw's recurrence)."""
    two_s = 2 * s
    b1 = torch.zeros_like(s)
    b2 = torch.zeros_like(s)
    for c in reversed(coeffs[1:]):
        b1, b2 = c + two_s * b1 - b2, b1
    return coeffs[0] + s * b1 - b2


def student_t_log_w(t: Tensor, df: float) -> tuple[Tensor, Tensor]:
    """Return ``log(df / (df + t^2))`` and ``t / sqrt(df + t^2)`` for ``t >= 0``.

    Beyond ``t = sqrt(df)`` both come from ``r = sqrt(df) / t``, so ``t^2``, which
    overflows float32 from 1.8e19, is never formed (design 0023, D2). Each branch gets a
    harmless input elsewhere, so its gradient never enters the other.
    """
    root = math.sqrt(df)
    big = t > root
    ts = torch.where(big, torch.full_like(t, root), t)
    # log r, not log(root / t): the reciprocal's gradient is 0 * inf in float32 at 1e37.
    log_r = math.log(root) - torch.log(torch.where(big, t, torch.full_like(t, root)))
    r = torch.exp(log_r)  # <= 1
    log_w = torch.where(big, 2 * log_r - log1p(r * r), -log1p(ts * ts / df))
    ratio = torch.where(big, 1 / torch.sqrt(1 + r * r), ts / torch.sqrt(df + ts * ts))
    return log_w, ratio


def student_t_log_tail_cheb(t: Tensor, df: float, coeffs: Sequence[float]) -> Tensor:
    """Return ``log P(T > t)`` for ``t >= 0`` from the Chebyshev form, ONNX-safe.

    ``(df/2) log w + log h(s)`` with the ``h`` of :func:`student_t_cdf_cheb`. ``h`` stays
    above 0.009 on ``[-1, 0]`` for ``df <= 1900``, so the absolute tolerance of its
    series is a relative one of the tail. The error of ``log P`` stays below
    ``1.5e-6 * max(1, |log P|)`` in float32 and
    ``5e-14 * max(1, |log P|)`` in float64: the tail keeps its relative accuracy far
    below the smallest float, where the series of
    :func:`betainc` underflows (design 0023, D2), and far out, where ``|log P|`` is large,
    the rounding of ``(df/2) log w`` dominates.
    """
    log_w, ratio = student_t_log_w(t, df)
    return df / 2 * log_w + torch.log(_student_t_h(1 - 2 * ratio, coeffs))


def _student_t_below_float(t: float, q: float, df: float) -> bool:
    """Return whether ``F(t) < q`` for ``t <= 0`` and ``q < 1/2``, with ``F`` the t cdf.

    Far from the median, ``log F = a log w + log |u| + log cf - log(2a B(a, 1/2))``, with
    ``w = df / (df + t^2)``, ``a = df / 2`` and the continued fraction of
    :func:`_betacf_float`, compared with ``log q``: it keeps its relative accuracy far
    below the smallest float, where ``1 - I`` of the symmetric series is rounding noise.
    ``a log w = -a log1p(t^2 / df)`` and ``log B`` from Stirling's formula keep it centred
    for large ``df``. Near the median, ``1 - 2F = I_{u^2}(1/2, a)`` is compared with
    ``1 - 2q``, exact for ``q >= 1/4``, so that levels next to 1/2 keep their digits.
    """
    a = df / 2
    t2 = t * t
    s = df + t2
    w = df / s
    if w < (a + 1) / (a + 2.5):
        log_b = (
            math.lgamma(0.5)
            - 0.5 * math.log(a)
            - a * math.log1p(0.5 / a)
            + 0.5
            + _stirling_rem_float(a)
            - _stirling_rem_float(a + 0.5)
        )
        log_f = (
            -a * math.log1p(t2 / df)
            - 0.5 * math.log1p(df / t2)
            + math.log(_betacf_float(a, 0.5, w))
            - math.log(2 * a)
            - log_b
        )
        return log_f < math.log(q)
    return _betainc_float(0.5, a, t2 / s, w) > 1 - 2 * q


@functools.lru_cache(maxsize=4096)
def student_t_ppf(q: float, df: float) -> float:
    """Return the Student's t quantile as a Python float (a constant of the hyper-parameter).

    ``q > 1/2`` is the mirror of ``1 - q``, which is exact. Below, bisection on
    ``u = asinh(t)`` over ``[-340, 0]``, 110 steps, on the float64 cdf of
    :func:`_student_t_below_float`, which keeps its relative accuracy in the far tail.
    Relative error of the exact quantile of the float ``q`` below 1e-13 for ``df`` from 0.3
    to 1e4 and 5e-12 up to 1e6, where the float64 cdf loses digits, for every ``q`` whose
    quantile is below ``sinh(340)`` in size.
    """
    if q > 0.5:
        return -student_t_ppf(1 - q, df)
    if q == 0.5:
        return 0.0
    lo, hi = -340.0, 0.0
    for _ in range(110):
        mid = 0.5 * (lo + hi)
        if _student_t_below_float(math.sinh(mid), q, df):
            lo = mid
        else:
            hi = mid
    return math.sinh(0.5 * (lo + hi))
