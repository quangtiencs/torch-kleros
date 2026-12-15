"""Centred closed-form CRPS of IndependentWeibull (draft design 0026): prototype and tables.

Run: python weibull.py

With ``a = 1/k``, ``z = y / scale`` and ``u = z^k`` (``F(y) = 1 - exp(-u)``), the score is
``scale * S`` with

    S = a L(a, u) + 2^-a Gamma(1 + a) Q(a, 2u),     L(a, u) = int_0^u (1 - e^-w)^2 w^(a-1) dw

(the integral of F^2 below y and of (1 - F)^2 above it, in w = (x / scale)^k). Below
``u0 = 1/2`` ``a L`` is a power series and ``Q(a, 2u)`` has ``2u <= 1``; above, the part from
``u0`` to ``u`` is written in closed form, in which the ``Q(a, 2u)`` terms cancel exactly:

    S = a L(a, u0) + (z - u0^a) - 2 Gamma(1 + a) [P(a, u) - P(a, u0)] + 2^-a Gamma(1 + a) Q(a, 1)

Every term is of the order of ``a`` (the relative spread) for large ``k``; see NOTES.md.
"""

import math
import sys

import mpmath as mp
import numpy as np
import torch
from torch import Tensor

from common import F32, F64, expm1, fmt, lgamma1p, rel_err, time_ms
import kleros
from kleros import _math

LOG2 = math.log(2.0)
U0 = 0.5
LOG_U0 = math.log(U0)
# Above u = e^6 = 403, Q(a, u) < 1e-160 for a <= 34 (where Gamma(1 + a) is a float32):
# it is set to 0, so that exp(t) never overflows.
CAP_T = 6.0
# Terms of the series in x <= 2 (T, M and the series of a L): the next term of the
# slowest, 2^n / n!, is below 1e-21 at n = 30.
TERMS = 30
# Steps of Legendre's continued fraction of Gamma(a, x) for x >= 2, a <= 1, by dtype:
# measured against scipy, 20 steps reach 5e-10 at x = 2 and 48 reach 1e-14.
CF_STEPS = {torch.float32: 20, torch.float64: 48}
X_CF = 2.0
LOG_X_CF = math.log(X_CF)
# Below this a = 1/k the small-a forms of Gamma(1 + a) Q(a, x) are used.
A_SMALL = 1.0
# (-1)^n (2^n - 2) / n!, n >= 2: the coefficients of (1 - e^-w)^2.
_C = tuple((-1) ** n * (2**n - 2) / math.factorial(n) for n in range(2, TERMS + 2))


def _t_series(a: Tensor, x: Tensor) -> Tensor:
    """``T(a, x) = sum_{n>=1} (-x)^n / (n! (a + n))``, ``x <= 2``: ``P = x^a (1 + aT)/Gamma(1+a)``."""
    c = torch.ones_like(x)
    total = torch.zeros_like(x)
    for n in range(1, TERMS + 1):
        c = c * (-x / n)
        total = total + c / (a + n)
    return total


def lower_a(a: Tensor, log_x: Tensor) -> Tensor:
    """``a gamma(a, x) = Gamma(1+a) P(a, x) = x^a e^-x sum_j x^j / ((a+1)...(a+j))``, x <= 2.

    A series of positive terms: relatively accurate, no Gamma function needed.
    """
    x = torch.exp(log_x)
    term = torch.ones_like(x)
    total = torch.ones_like(x)
    for j in range(1, TERMS + 1):
        term = term * x / (a + j)
        total = total + term
    return torch.exp(a * log_x - x) * total


def _cf(a: Tensor, x: Tensor) -> Tensor:
    """Legendre's continued fraction, ``Gamma(a, x) = x^a e^-x h`` (modified Lentz)."""
    tiny = torch.finfo(x.dtype).tiny * 1e10
    b = x + 1 - a
    c = torch.full_like(b, 1 / tiny)
    d = 1 / b
    h = d
    for i in range(1, CF_STEPS.get(x.dtype, 48) + 1):
        an = -i * (i - a)
        b = b + 2
        d = an * d + b
        d = torch.where(d.abs() < tiny, torch.full_like(d, tiny), d)
        c = b + an / c
        c = torch.where(c.abs() < tiny, torch.full_like(c, tiny), c)
        d = 1 / d
        h = h * d * c
    return h


# Gamma(a, 1/2) and Gamma(a, 1) for a in [0, 1], as Chebyshev series in 2a - 1 (degree 12,
# fitted once to mpmath; relative error 2e-15 in float64). Both are entire in a; they are
# the constants of the score that a series in x would only reach with cancellation.
CHEB_DEGREE = 12


def _cheb_fit(x: float) -> tuple[float, ...]:
    from numpy.polynomial import chebyshev

    def f(a: float) -> float:
        with mp.workdps(30):
            return float(mp.e1(x)) if a == 0 else float(mp.gammainc(mp.mpf(a), x, mp.inf))

    fv = np.vectorize(f)
    return tuple(chebyshev.chebinterpolate(lambda s: fv((s + 1) / 2), CHEB_DEGREE))


_GAMMA_HALF = _cheb_fit(0.5)
_GAMMA_ONE = _cheb_fit(1.0)


def _clenshaw(coeffs: tuple[float, ...], a: Tensor) -> Tensor:
    s = 2 * a - 1
    b1 = torch.zeros_like(a)
    b2 = torch.zeros_like(a)
    for c in reversed(coeffs[1:]):
        b1, b2 = 2 * s * b1 - b2 + c, b1
    return s * b1 - b2 + coeffs[0]


def upper_small_x(a: Tensor, log_x: Tensor) -> Tensor:
    """``a Gamma(a, x) = Gamma(1+a) Q(a, x)`` for ``a <= 1`` and ``x <= 1``, from ``log x``.

    ``a Gamma(a, 1) + (1 - x^a) + a (T(a, 1) - x^a T(a, x))``: the integral from ``x`` to 1
    with the alternating series ``T``; every term is ``O(a)``, ``1 - x^a = -expm1(a log x)``,
    and ``Gamma(a, 1)`` comes from its Chebyshev series. ``x`` itself may underflow.
    """
    x_a = torch.exp(a * log_x)
    one = torch.ones_like(log_x)
    return (
        a * _clenshaw(_GAMMA_ONE, a)
        - expm1(a * log_x)
        + a * (_t_series(a, one) - x_a * _t_series(a, torch.exp(log_x)))
    )


def upper_cf(a: Tensor, log_x: Tensor) -> Tensor:
    """``a Gamma(a, x) = a x^a e^-x h`` for ``a <= 1`` and ``x >= 2`` (``h`` the continued fraction)."""
    lb = log_x.clamp(max=CAP_T)  # Gamma(a, e^6) < 1e-175: the cap changes no float
    xb = torch.exp(lb)
    return a * torch.exp(a * lb - xb) * _cf(a, xb)


def upper_a(a: Tensor, log_x: Tensor, g1: Tensor) -> Tensor:
    """``Gamma(1+a) Q(a, x)`` for ``x <= 1`` and any ``a`` (``g1 = Gamma(1 + a)``).

    The small-``a`` form for ``a <= 1``; above, ``Gamma(1+a) - a gamma(a, x)``, where
    ``P(a, x) <= P(1, 1) = 0.63``.
    """
    small = a <= A_SMALL
    a_s = torch.where(small, a, torch.full_like(a, A_SMALL))
    return torch.where(small, upper_small_x(a_s, log_x), g1 - lower_a(a, log_x))


def _a_l_series(a: Tensor, log_u: Tensor, log_z: Tensor) -> Tensor:
    """Return ``a L(a, u) = z a sum_n c_n u^n / (n + a)`` for ``u <= u0`` (``z = u^a``)."""
    u = torch.exp(log_u)
    total = torch.zeros_like(u)
    for i in range(len(_C) - 1, -1, -1):  # Horner in u, n = i + 2
        total = total * u + _C[i] / (i + 2 + a)
    return torch.exp(log_z) * a * total * u * u


def log_ratio(y: Tensor, scale: Tensor) -> Tensor:
    """``log(y / scale)``: ``log1p((y - scale) / scale)`` from ``y >= scale / 2``.

    There ``y - scale`` is exact (Sterbenz), so ``k log z`` keeps the relative accuracy
    of the difference; ``log y - log scale`` below, where the ratio may underflow.
    """
    near = y >= 0.5 * scale
    d = torch.where(near, (y - scale) / scale, torch.zeros_like(y))
    return torch.where(near, torch.log1p(d), torch.log(y) - torch.log(scale))


def crps_weibull(scale: Tensor, k: Tensor, y: Tensor) -> Tensor:
    """Centred CRPS of ``Weibull(scale, k)`` at ``y`` (training path; any ``y``)."""
    a = 1 / k
    positive = y > 0
    ys = torch.where(positive, y, scale)
    log_z = log_ratio(ys, scale)
    t = k * log_z  # log u
    lg = lgamma1p(a)
    g1 = torch.exp(lg)  # Gamma(1 + a), the mean / scale
    m2 = torch.exp(lg - a * LOG2)  # 2^-a Gamma(1 + a), the score at y = 0, / scale
    small = a <= A_SMALL
    a_s = torch.where(small, a, torch.full_like(a, A_SMALL))
    a_log_u0 = a * LOG_U0
    log_u0 = torch.full_like(a, LOG_U0)
    lp0 = lower_a(a, log_u0)  # Gamma(1+a) P(a, u0)
    # Gamma(1+a) Q(a, u0) and Gamma(1+a) Q(a, 2 u0): Chebyshev series for a <= 1.
    uq0 = torch.where(small, a_s * _clenshaw(_GAMMA_HALF, a_s), g1 - lp0)
    uq1 = torch.where(small, a_s * _clenshaw(_GAMMA_ONE, a_s), g1 - lower_a(a, torch.zeros_like(a)))
    a_l0 = _a_l_series(a, log_u0, a_log_u0)
    # Below u0: a L(a, u) + 2^-a Gamma(1+a) Q(a, 2u).
    low = t <= LOG_U0
    t_low = torch.where(low, t, log_u0)
    lz_low = torch.where(low, log_z, a_log_u0)
    s_low = _a_l_series(a, t_low, lz_low) + torch.exp(-a * LOG2) * upper_a(a, t_low + LOG2, g1)
    # Above u0: a L(a, u0) + (z - u0^a) - 2 Gamma(1+a) [P(a, u) - P(a, u0)] + 2^-a ... Q(a, 1).
    t_high = torch.where(low, log_u0 + 1.0, t)
    lz_high = torch.where(low, a_log_u0 + 1.0, log_z)
    # z - u0^a: from expm1 near u0; far above, z = y / scale directly, since exp(log z)
    # would carry the rounding of log z, eps |log z| (2e-6 at z = 1e13).
    gap = lz_high - a_log_u0
    close = gap < 1.0
    z_minus = torch.where(
        close,
        torch.exp(a_log_u0) * expm1(torch.where(close, gap, torch.zeros_like(gap))),
        torch.where(low, torch.full_like(ys, 3.0), ys / scale) - torch.exp(a_log_u0),
    )
    near = t_high < LOG_X_CF  # u0 < u < 2
    t_near = torch.where(near, t_high, log_u0)
    t_far = torch.where(near, torch.full_like(t, LOG_X_CF), t_high)
    # a <= 1, u < 2: (u^a - u0^a) + a (u^a T(u) - u0^a T(u0)); no Gamma(1 + a) at all.
    z_near = torch.exp(torch.where(near, lz_high, a_log_u0))
    diff_small_near = torch.where(near, z_minus, torch.zeros_like(t)) + a_s * (
        z_near * _t_series(a_s, torch.exp(t_near))
        - torch.exp(a_s * LOG_U0) * _t_series(a_s, torch.full_like(t, U0))
    )
    # a <= 1, u >= 2: Gamma(1+a) Q(a, u0) - a Gamma(a, u).
    diff_small_far = uq0 - upper_cf(a_s, t_far)
    # a > 1, u < 2: a gamma(a, u) - a gamma(a, u0), both positive series.
    diff_big_near = lower_a(a, t_near) - lp0
    # a > 1, u >= 2: the library's log P and log Q, each from its accurate side.
    beyond = t_far > CAP_T
    t_cap = torch.where(beyond, torch.full_like(t, CAP_T), t_far)
    log_p, log_q = _math.log_gammainc_pair(a, torch.exp(t_cap))
    lower_side = (log_p < math.log(0.5)) & ~beyond
    q_u = torch.where(beyond, torch.zeros_like(t), torch.exp(log_q))
    diff_big_far = torch.where(lower_side, g1 * torch.exp(log_p) - lp0, uq0 - g1 * q_u)
    diff = torch.where(
        small,
        torch.where(near, diff_small_near, diff_small_far),
        torch.where(near, diff_big_near, diff_big_far),
    )
    s_high = a_l0 + z_minus - 2 * diff + torch.exp(-a * LOG2) * uq1
    s = torch.where(low, s_low, s_high)
    # Rounding can leave a few ulp below 0 only where the score is ~0 (never on the grid).
    inside = scale * s.clamp(min=0)
    outside = scale * m2 - y
    return torch.where(positive, inside, outside)


def crps_weibull_published(scale: Tensor, k: Tensor, y: Tensor) -> Tensor:
    """``y (2F - 1) - 2 scale Gamma(1+a) P(1+a, u) + scale Gamma(1+a) 2^-a``, as published."""
    a = 1 / k
    positive = y > 0
    ys = torch.where(positive, y, scale)
    u = torch.exp(k * torch.log(ys / scale))
    f = -torch.expm1(-u)
    g1 = torch.exp(torch.lgamma(1 + a))
    p = _math.gammainc(1 + a, u)
    inside = ys * (2 * f - 1) - 2 * scale * g1 * p + scale * g1 * torch.exp(-a * LOG2)
    return torch.where(positive, inside, scale * g1 * torch.exp(-a * LOG2) - y)


# ------------------------------------------------------------------ references (mpmath)

mp.mp.dps = 60


def ref_published_mp(scale: float, k: float, y: float) -> float:
    """The published form at 60 digits (its cancellation is harmless there)."""
    lam, k, y = mp.mpf(scale), mp.mpf(k), mp.mpf(y)
    a = 1 / k
    g1 = mp.gamma(1 + a)
    if y <= 0:
        return float(lam * g1 * mp.power(2, -a) - y)
    u = mp.power(y / lam, k)
    f = -mp.expm1(-u)
    if u < 1:
        p = mp.gammainc(1 + a, 0, u, regularized=True)
    elif u < 1e5:  # mpmath hangs on huge arguments; Q < exp(-1e5) beyond
        p = 1 - mp.gammainc(1 + a, u, mp.inf, regularized=True)
    else:
        p = mp.mpf(1)
    return float(y * (2 * f - 1) - 2 * lam * g1 * p + lam * g1 * mp.power(2, -a))


def ref_quadrature_mp(scale: float, k: float, y: float) -> float:
    """The integral definition, in t = log u: x = scale e^(t/k)."""
    lam, k = mp.mpf(scale), mp.mpf(k)
    a = 1 / k
    with mp.workdps(30):
        if y <= 0:
            ty = None
        else:
            ty = k * mp.log(mp.mpf(y) / lam)

        def low(t):
            return (-mp.expm1(-mp.exp(t))) ** 2 * mp.exp(a * t)

        def high(t):
            return mp.exp(-2 * mp.exp(t) + a * t)

        # Finite limits: below t_min both integrands are below e^(-80) of their peak
        # (they grow like e^((2 + a) t) and e^(a t)), above t = 6 below e^(-800).
        t_min = -80 / a
        t_max = mp.mpf(6)
        knots = [p for p in (-40, -10, -3, -1, 0, 1, 2, 4) if p > t_min]
        if ty is None:
            total = mp.quad(high, [t_min, *knots, t_max])
            return float(lam * a * total - mp.mpf(y))
        ty = min(max(ty, mp.mpf(t_min)), t_max)
        below = [p for p in knots if p < ty]
        above = [p for p in knots if p > ty]
        lo = mp.quad(low, [t_min, *below, ty]) if ty > t_min else mp.mpf(0)
        hi = mp.quad(high, [ty, *above, t_max]) if ty < t_max else mp.mpf(0)
        if ty == t_max:  # far above: the rest of the integral of F^2 is the distance
            lo += (mp.mpf(y) / lam - mp.exp(t_max / k)) / a
        return float(lam * a * (lo + hi))


def cdf64(scale: np.ndarray, k: np.ndarray, y: np.ndarray) -> np.ndarray:
    with np.errstate(all="ignore"):
        u = np.exp(k * np.log(np.where(y > 0, y, 1.0) / scale))
        return np.where(y > 0, -np.expm1(-u), 0.0)


# ------------------------------------------------------------------ the grid

K_LIST = [0.1, 0.3, 1.0, 3.0, 10.0, 100.0, 1e3, 1e4, 1.28e6]
ROWS = 300  # rows per cell: the scale is log-uniform on [1e-2, 1e2], k jittered by 5 %


def sd_mean(k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean and sd of Weibull(1, k), float64 (centred for large k)."""
    a = 1 / k
    import scipy.special as sc

    lg1 = sc.gammaln(1 + a)
    d = sc.gammaln(1 + 2 * a) - 2 * lg1
    return np.exp(lg1), np.exp(lg1) * np.sqrt(np.expm1(d))


def targets(kind: str, scale: np.ndarray, k: np.ndarray, rng) -> np.ndarray:
    """Targets of one regime, float64."""
    mean, sd = sd_mean(k)
    mean, sd = scale * mean, scale * sd

    def q(level):
        return scale * (-np.log1p(-level)) ** (1 / k)

    n = len(k)
    if kind == "bulk":  # levels 1e-3 to 0.999
        return q(rng.uniform(1e-3, 0.999, n))
    if kind == "mode":
        mode = scale * np.where(k > 1, np.abs((k - 1) / k), 1.0) ** (1 / k)
        return np.where(k > 1, mode, q(np.full(n, 0.01)))
    if kind == "tail 1e-6":  # both tails at 1e-6
        lv = np.where(rng.uniform(size=n) < 0.5, 1e-6, 1 - 1e-6)
        return q(lv)
    if kind == "+10 sd":
        return mean + 10 * sd
    if kind == "+1000 sd":
        return mean + 1000 * sd
    if kind == "-10 sd":  # where above 0; else a tenth of the mean
        y = mean - 10 * sd
        return np.where(y > 0, y, 0.1 * mean)
    if kind == "y -> 0":
        return scale * 10.0 ** rng.uniform(-30, -5, n)
    if kind == "y <= 0":
        return -scale * rng.uniform(0, 2, n)
    raise ValueError(kind)


KINDS = ["bulk", "mode", "tail 1e-6", "+10 sd", "+1000 sd", "-10 sd", "y -> 0", "y <= 0"]


def make_rows(k0: float, kind: str, seed: int, rows: int = ROWS):
    rng = np.random.default_rng(seed)
    scale = 10 ** rng.uniform(-2, 2, rows)
    k = k0 * np.exp(rng.uniform(-0.05, 0.05, rows))
    y = targets(kind, scale, k, rng)
    # Inputs rounded to float32 once; the float64 reference sees the same values.
    s32, k32, y32 = (torch.tensor(v, dtype=F32) for v in (scale, k, y))
    return s32, k32, y32


def table_r() -> list[str]:
    """R: float64 centred form against the published form at 60 digits, 12 rows per cell;
    and 3 rows per k against quadrature of the definition."""
    out = ["R - float64 against mpmath (60 digits; quadrature check on 3 rows per k)", ""]
    out.append("| k | rows | largest relative error | published mp vs quadrature |")
    out.append("|---|---|---|---|")
    for k0 in K_LIST:
        worst, worst_q, n = 0.0, 0.0, 0
        for j, kind in enumerate(KINDS):
            s32, k32, y32 = make_rows(k0, kind, 100 + j, rows=12)
            got = crps_weibull(s32.double(), k32.double(), y32.double())
            for i in range(len(y32)):
                ref = ref_published_mp(s32[i].item(), k32[i].item(), y32[i].item())
                worst = max(worst, abs(got[i].item() - ref) / abs(ref))
                n += 1
                if i == 0 and kind in ("bulk", "+10 sd", "y <= 0"):
                    qd = ref_quadrature_mp(s32[i].item(), k32[i].item(), y32[i].item())
                    worst_q = max(worst_q, abs(qd - ref) / abs(ref))
        out.append(f"| {k0:g} | {n} | {fmt(worst)} | {fmt(worst_q)} |")
        print(out[-1], file=sys.stderr, flush=True)  # progress
    return out


def table_p() -> list[str]:
    """P: float32 against float64 on the same rounded inputs; the published form too."""
    out = [
        "P - float32 against float64 (same inputs), error relative to max(score, 1e-3 sd);",
        "    in brackets the error relative to the score alone; published form in float32;",
        "    log_prob: |lp32 - lp64| / (1 + |lp64|) on the same rows (y > 0 only)",
        "",
    ]
    head = kleros.layers.IndependentWeibull()
    out.append("| k | target | centred f32 | published f32 | log_prob | neg / non-finite (centred) | neg (published) |")
    out.append("|---|---|---|---|---|---|---|")
    for k0 in K_LIST:
        for j, kind in enumerate(KINDS):
            s32, k32, y32 = make_rows(k0, kind, 1000 * j + int(k0 * 7) % 997)
            ref = crps_weibull(s32.double(), k32.double(), y32.double())
            got = crps_weibull(s32, k32, y32)
            pub = crps_weibull_published(s32, k32, y32)
            _, sd = sd_mean(k32.double().numpy())
            floor = 1e-3 * s32.double() * torch.tensor(sd)
            ok = torch.isfinite(ref) & (ref < 1e30)
            e = rel_err(got, ref, floor)[ok]
            e0 = rel_err(got, ref, torch.zeros_like(floor))[ok]
            ep = rel_err(pub, ref, floor)[ok].nan_to_num(1e30)
            ep0 = rel_err(pub, ref, torch.zeros_like(floor))[ok].nan_to_num(1e30)
            bad = int((~torch.isfinite(got[ok])).sum())
            neg = int((got[ok] < 0).sum())
            negp = int((pub[ok] < 0).sum())
            pos = (y32 > 0) & ok
            if bool(pos.any()):
                p64 = {"scale": s32.double(), "concentration": k32.double()}
                p32 = {"scale": s32, "concentration": k32}
                lp64 = head.log_prob(p64, y32.double())
                lp32 = head.log_prob(p32, y32)
                lpe = ((lp32.double() - lp64).abs() / (1 + lp64.abs()))[pos & torch.isfinite(lp64)]
                lp_s = fmt(float(lpe.max())) if lpe.numel() else "-"
            else:
                lp_s = "-"
            over = int((~ok).sum())
            note = f" ({over} rows overflow)" if over else ""
            out.append(
                f"| {k0:g} | {kind} | {fmt(float(e.max()))} [{fmt(float(e0.max()))}] | "
                f"{fmt(float(ep.max()))} [{fmt(float(ep0.max()))}] | {lp_s} | {neg} / {bad}{note} | {negp} |"
            )
    return out


GROUPS = {"near": ["bulk", "mode", "tail 1e-6"], "far": ["+10 sd", "+1000 sd", "-10 sd", "y -> 0", "y <= 0"]}


def table_g() -> list[str]:
    """G: gradients finite; float32 against float64; d CRPS / dy against 2F - 1."""
    out = [
        "G - gradients: non-finite count; d/dscale and d/dk float32 against float64, relative",
        "    to max(|g64|, 1e-3 sd / param), near = bulk, mode, 1e-6 tails, far = +-10 sd,",
        "    +1000 sd, y -> 0, y <= 0; d/dy against 2F - 1 (absolute), float32 and float64",
        "",
        "| k | non-finite grads | d/dscale f32 near, far | d/dk f32 near, far | dy f32 | dy f64 |",
        "|---|---|---|---|---|---|",
    ]
    for k0 in K_LIST:
        worst = {"nf": 0, "dy32": 0.0, "dy64": 0.0}
        for group, kinds in GROUPS.items():
            worst["ds" + group] = worst["dk" + group] = 0.0
            for j, kind in enumerate(kinds):
                s32, k32, y32 = make_rows(k0, kind, 7000 + KINDS.index(kind))
                grads = {}
                for dt in (F32, F64):
                    s, kk, yy = (v.to(dt).clone().requires_grad_() for v in (s32, k32, y32))
                    c = crps_weibull(s, kk, yy)
                    grads[dt] = torch.autograd.grad(c.sum(), (s, kk, yy))
                ref = crps_weibull(s32.double(), k32.double(), y32.double())
                ok = torch.isfinite(grads[F64][0]) & (ref < 1e30)
                worst["nf"] += sum(int((~torch.isfinite(g[ok])).sum()) for g in grads[F32])
                _, sd = sd_mean(k32.double().numpy())
                sdt = s32.double() * torch.tensor(sd)
                for idx, key, den in ((0, "ds", s32.double()), (1, "dk", k32.double())):
                    e = rel_err(grads[F32][idx], grads[F64][idx], 1e-3 * sdt / den)[ok]
                    worst[key + group] = max(worst[key + group], float(e.max()))
                f = torch.tensor(cdf64(s32.double().numpy(), k32.double().numpy(), y32.double().numpy()))
                exact = 2 * f - 1
                worst["dy32"] = max(worst["dy32"], float((grads[F32][2].double() - exact)[ok].abs().max()))
                worst["dy64"] = max(worst["dy64"], float((grads[F64][2] - exact)[ok].abs().max()))
        out.append(
            f"| {k0:g} | {worst['nf']} | {fmt(worst['dsnear'])}, {fmt(worst['dsfar'])} | "
            f"{fmt(worst['dknear'])}, {fmt(worst['dkfar'])} | {fmt(worst['dy32'])} | {fmt(worst['dy64'])} |"
        )
    return out


def table_a6() -> list[str]:
    """Design 0011 A6: gradient in the raw values through the head, raw ~ N(0, s^2)."""
    out = [
        "G' - gradient in the raw values (design 0011 A6): raw ~ N(0, s^2), y drawn from the",
        "    head, |g32 - g64| / (1 + |g64|), 20000 rows",
        "",
        "| raw scale s | centred | non-finite (f32), rows compared |",
        "|---|---|---|",
    ]
    for spread in (1.0, 3.0):
        g = torch.Generator().manual_seed(5)
        head = kleros.layers.IndependentWeibull()
        raw32 = spread * torch.randn(20000, head.input_size, generator=g)
        grads, y32 = [], None
        for dt in (F32, F64):
            h = kleros.layers.IndependentWeibull().to(dt)
            raw = raw32.to(dt).clone().requires_grad_()
            p = h(raw)
            if y32 is None:
                y32 = h.sample(p, generator=g)
            c = crps_weibull(p["scale"], p["concentration"], y32.to(dt))
            c.sum().backward()
            grads.append(raw.grad.double())
        # Rows whose mean scale * Gamma(1 + 1/k) exceeds 1e30 are not compared (design
        # 0011): float32 ends at 3.4e38, and Gamma(1 + 1/k) overflows it below k = 0.029.
        mean = p["scale"].detach() * torch.exp(torch.lgamma(1 + 1 / p["concentration"].detach()))
        ok = (mean < 1e30) & torch.isfinite(grads[1]).all(-1)
        e = ((grads[0] - grads[1]).abs() / (1 + grads[1].abs()))[ok]
        nf = int((~torch.isfinite(grads[0][ok])).sum())
        out.append(f"| {spread:g} | {fmt(float(e.nan_to_num(1e30).max()))} | {nf} ({int((~ok).sum())} rows with a mean beyond 1e30) |")
    return out


def table_c() -> list[str]:
    torch.set_num_threads(1)
    head = kleros.layers.IndependentWeibull()
    g = torch.Generator().manual_seed(0)
    n = 4000
    scale = torch.exp(torch.randn(n, generator=g)).requires_grad_()
    k = torch.exp(torch.empty(n).uniform_(math.log(0.3), math.log(100), generator=g)).requires_grad_()
    with torch.no_grad():
        y = head.sample({"scale": scale, "concentration": k}, generator=g)
    p = {"scale": scale, "concentration": k}
    t_nll = time_ms(lambda: head.nll(p, y), [scale, k])
    t_c = time_ms(lambda: crps_weibull(scale, k, y), [scale, k])
    t_p = time_ms(lambda: crps_weibull_published(scale, k, y), [scale, k])
    return [
        "C - cost, 4000 elements, float32, one thread, forward + backward, median of 50",
        "",
        "| nll | centred CRPS | published CRPS |",
        "|---|---|---|",
        f"| {t_nll:.3f} ms | {t_c:.3f} ms ({t_c / t_nll:.0f}x) | {t_p:.3f} ms ({t_p / t_nll:.0f}x) |",
    ]


def main() -> None:
    parts = sys.argv[1:] or ["R", "P", "G", "A6", "C"]
    lines: list[str] = []
    for part in parts:
        table = {"R": table_r, "P": table_p, "G": table_g, "A6": table_a6, "C": table_c}[part]()
        print("\n".join(table) + "\n", flush=True)


if __name__ == "__main__":
    main()
