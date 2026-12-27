"""The regularised incomplete beta function (TOMS 708, designs 0039, 0040, 0042)."""

import functools
import math
from collections.abc import Callable

import torch
from torch import Tensor

from kleros._math.basic import (
    EULER_GAMMA,
    LOG_SQRT_2PI,
    expm1,
    log1p,
    log_sum_exp_series_blocks,
    normal_cdf,
    phi_ratio,
)
from kleros._math.gamma import _stirling_rem_lanczos, stirling_rem
from kleros._math.roots import no_grad_below_normal

BETAINC_TERMS = 512


# The smallest block that keeps one beta quantile at N = 1 within 1.5 times the latency of
# 0.6.0 in eager mode and .pt2 (design 0009, D5, appendix B). Smaller blocks need less
# memory and more operations. The series of log_betainc_lower and of _betainc_float.
BETAINC_BLOCK = 128


BETAINC_SWITCH = 1000.0


# betainc, per dtype (design 0039): the steps of the continued fraction (a power of 2, for
# the pairwise product), the switch to Paulson's approximation in h = ab/(a + b), and the
# terms of the series where min(a, b) < 1. Other dtypes take the float64 values.
BETAINC_CF_STEPS = {torch.float32: 64, torch.float64: 256}


BETAINC_SWITCHES = {torch.float32: 1000.0, torch.float64: 30000.0}


BETAINC_SERIES_TERMS = {torch.float32: 64, torch.float64: 128}


# TOMS 708's bgrat where b < 1 <= a (design 0040), per dtype: the least a and its terms;
# its Q(b, z) from a series below z = 2 and from Legendre's continued fraction above
# (steps a power of 2, for the pairwise product).
BETAINC_BGRAT_MIN = {torch.float32: 3.0, torch.float64: 8.0}


BETAINC_BGRAT_TERMS = {torch.float32: 4, torch.float64: 8}


BETAINC_BGRAT_Q_SWITCH = 2.0


BETAINC_BGRAT_Q_TERMS = {torch.float32: 12, torch.float64: 20}


BETAINC_BGRAT_Q_STEPS = {torch.float32: 8, torch.float64: 64}


# Terms of the series of lgamma(2 + b) in its lgamma(1 + b), b <= 1 (design 0042).
BETAINC_BGRAT_LGAMMA_TERMS = {torch.float32: 24, torch.float64: 48}


def log_beta_prefactor(
    a: Tensor, b: Tensor, x: Tensor, y: Tensor, rem: Callable[[Tensor], Tensor] = stirling_rem
) -> Tensor:
    """Return ``log(x^a y^b / B(a, b))`` for ``x + y = 1``, centred: no large terms cancel.

    ``rem`` is the Stirling remainder; the series of the incomplete beta function pass
    :func:`_stirling_rem_lanczos`.
    """
    s = a + b
    return (
        -(a * phi_ratio(x, a / s) + b * phi_ratio(y, b / s))
        + 0.5 * (torch.log(a) + torch.log(b) - torch.log(s))  # a * b overflows float32
        - LOG_SQRT_2PI
        - (rem(a) + rem(b) - rem(s))
    )


def _bfrac_coefficients(a: Tensor, b: Tensor, steps: int) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Return the parts of TOMS 708's continued fraction ``bfrac`` that depend on ``a, b``.

    For ``n = 1, ..., steps`` the fraction has the partial numerators ``alpha_n = k_n x^2``
    and denominators ``beta_n = n + l_n x + e_n (1 + lam + n (1 + y))``,
    ``lam = a - (a + b) x``, with ``p = 1 + (n - 1)/a``, ``s = a + 1 + 2(n - 1)``,
    ``t = n/a``: ``k_n = p (p + b/a) (a/s)^2 n (b - n)``, ``l_n = n (b - n)/s`` and
    ``e_n = (1 + t)/(1 + 1/a + 2t)``. Returns ``k``, ``l`` and ``e`` of shape
    ``a.shape + (steps,)`` and ``c1 = 1 + 1/a``.
    """
    n = torch.arange(1, steps + 1, dtype=a.dtype, device=a.device)
    aa, bb = a[..., None], b[..., None]
    p = 1 + (n - 1) / aa
    s = aa + 1 + 2 * (n - 1)
    t = n / aa
    c1 = 1 + 1 / aa
    w = n * (bb - n)
    return p * (p + bb / aa) * (aa / s) ** 2 * w, w / s, (1 + t) / (c1 + 2 * t), c1[..., 0]


def _continuant_product(beta: Tensor, alpha: Tensor) -> tuple[Tensor, Tensor]:
    """Return the first row of ``M_N ... M_1``, ``M_n = [[beta_n, alpha_n], [1, 0]]``.

    The matrices of the recurrences of a continued fraction's numerators and denominators,
    one per step along the last axis, whose length is a power of 2. The product is reduced
    pairwise, in ``log2 N`` levels of the same operations, so that a graph grows with
    ``log N``; each level divides the entries of each product by the largest, a factor
    that cancels in every ratio of entries, so it is detached. Returns the row up to that
    common factor.
    """
    m00, m01 = beta, alpha
    m10, m11 = torch.ones_like(beta), torch.zeros_like(beta)
    while m00.shape[-1] > 1:
        # Later steps multiply from the left.
        e00, e01, e10, e11 = (v[..., 0::2] for v in (m00, m01, m10, m11))
        l00, l01, l10, l11 = (v[..., 1::2] for v in (m00, m01, m10, m11))
        q00 = l00 * e00 + l01 * e10
        q01 = l00 * e01 + l01 * e11
        q10 = l10 * e00 + l11 * e10
        q11 = l10 * e01 + l11 * e11
        scale = torch.maximum(
            torch.maximum(q00.abs(), q01.abs()), torch.maximum(q10.abs(), q11.abs())
        ).detach()
        m00, m01, m10, m11 = q00 / scale, q01 / scale, q10 / scale, q11 / scale
    return m00[..., 0], m01[..., 0]


def _bfrac_value(
    k: Tensor, l_: Tensor, e: Tensor, c1: Tensor, x: Tensor, y: Tensor, lam: Tensor
) -> Tensor:
    """Return the continued fraction of :func:`_bfrac_coefficients` at ``x``, ``lam >= 0``.

    The convergents of ``M_n = [[beta_n, alpha_n], [1, 0]]`` are ``P = M_N ... M_1``
    applied to ``(1, 0)`` (numerators) and ``(c / c1, 1)`` (denominators), ``c = 1 + lam``,
    so the fraction is ``P00 / (P00 c / c1 + P01)``, the product from
    :func:`_continuant_product`.
    """
    n = torch.arange(1, k.shape[-1] + 1, dtype=x.dtype, device=x.device)
    xx, yy, cc = x[..., None], y[..., None], (1 + lam)[..., None]
    m00 = n + l_ * xx + e * (cc + n * (1 + yy))
    # k grows as b^2 (1e28 at b = 1e14): x meets it first, so that the gradient, which
    # multiplies the incoming one by k before x in k * (x * x), stays finite in float32.
    m01 = k * xx * xx
    p00, p01 = _continuant_product(m00, m01)
    return p00 / (p00 * (1 + lam) / c1 + p01)


def _stirling_series(a: Tensor) -> Tensor:
    """Return the Stirling remainder from seven terms of its asymptotic series, ``a >= 3``.

    Absolute error 8e-10 at ``a = 3`` and below 1e-16 from ``a = 8`` (against mpmath):
    cheaper than
    :func:`stirling_rem` where ``a`` is known to be large (``bgrat``, design 0040).
    """
    inv = 1 / a
    inv2 = inv * inv
    poly = 1 / 156 - inv2 * 3617 / 122400
    for c in (691 / 360360, 1 / 1188, 1 / 1680, 1 / 1260, 1 / 360):
        poly = c - inv2 * poly
    return inv * (1 / 12 - inv2 * poly)


def _bgrat_coefficients(b: Tensor, terms: int) -> list[Tensor]:
    """Return ``d_1, ..., d_terms`` of TOMS 708's ``bgrat`` for the small shape ``b``.

    ``d_n = (b - 1) c_n + (1/n) sum_{i < n} (i b - n) c_i d_{n - i}``,
    ``c_n = 1 / (2n + 1)!``: the coefficients of the expansion in ``(log x)^2 / 4``.
    """
    c = [1.0 / math.factorial(2 * n + 1) for n in range(terms + 1)]
    d: list[Tensor] = []
    for n in range(1, terms + 1):
        s = torch.zeros_like(b)
        for i in range(1, n):
            s = s + (i * b - n) * c[i] * d[n - i - 1]
        d.append((b - 1) * c[n] + s / n)
    return d


@functools.cache
def _lgamma2p_series() -> tuple[float, ...]:
    """Coefficients of ``lgamma(2 + b) = (1 - gamma) b + sum_k (-1)^k (zeta(k) - 1) b^k / k``.

    ``k = 2, ..., 49``; ``zeta(k) - 1`` summed from 2, without the rounding of ``zeta(k)``.
    """
    m = 64
    fm = float(m)
    out = []
    for k in range(2, 50):
        head = sum(float(j) ** -k for j in range(2, m))
        tail = fm ** (1 - k) / (k - 1) + 0.5 * fm**-k + k / 12 * fm ** (-k - 1)
        tail -= k * (k + 1) * (k + 2) / 720 * fm ** (-k - 3)
        out.append((-1) ** k * (head + tail) / k)
    return tuple(out)


def _lgamma1p(b: Tensor) -> Tensor:
    """Return ``lgamma(1 + b)`` for ``0 < b <= 1``, relative near ``b = 0`` (design 0042).

    ``lgamma(2 + b) - log1p(b)``, the first from its series in ``zeta(k) - 1``, whose terms
    fall as ``2^-k`` up to ``b = 1``: 24 terms in float32, 48 in float64 (3e-15 there).
    They are summed along one axis, so that the graph does not grow with them, and the
    powers are ``exp(k log b)``, several times faster than ``pow`` in eager mode.
    """
    terms = BETAINC_BGRAT_LGAMMA_TERMS.get(b.dtype, 48)
    k = torch.arange(2, terms + 2, dtype=b.dtype, device=b.device)
    c = torch.tensor(_lgamma2p_series()[:terms], dtype=b.dtype, device=b.device)
    powers = torch.exp(torch.log(b)[..., None] * k)
    return (1 - EULER_GAMMA) * b + (powers * c).sum(-1) - log1p(b)


def _log_gammaincc_below_one(b: Tensor, z: Tensor, lgamma1p_b: Tensor, lgamma_b: Tensor) -> Tensor:
    """Return ``log Q(b, z)`` for ``0 < b < 1``, with relative accuracy (design 0040).

    Below ``z = 2``: ``Q = -expm1(e) - e^e b T``, ``e = b log z - lgamma(1 + b)``,
    ``T = sum_{n >= 1} (-z)^n / (n! (b + n))``, both terms of order ``b`` where ``Q`` is
    (as :func:`_log_gammaincc_small_a`). From ``z = 2``: Legendre's continued fraction,
    ``Gamma(b, z) = z^b e^-z / (b_0 + a_1 / (b_1 + ...))``, ``b_n = z + 2n + 1 - b``,
    ``a_n = -n (n - b)``, its convergents by :func:`_continuant_product`.
    ``lgamma1p_b`` and ``lgamma_b`` are hoisted by the caller.
    """
    dtype = z.dtype
    above = z >= BETAINC_BGRAT_Q_SWITCH
    zt = torch.where(above, torch.ones_like(z), z)
    # The terms along one axis, so that the graph does not grow with them; z^n as
    # exp(n log z), several times faster than pow in eager mode.
    terms = BETAINC_BGRAT_Q_TERMS.get(dtype, 20)
    n = torch.arange(1, terms + 1, dtype=dtype, device=z.device)
    c = torch.tensor(
        [(-1) ** i / math.factorial(i) for i in range(1, terms + 1)], dtype=dtype, device=z.device
    )
    log_zt = torch.log(zt)
    t_sum = (torch.exp(log_zt[..., None] * n) * c / (b[..., None] + n)).sum(-1)
    e = b * log_zt - lgamma1p_b
    q = -expm1(e) - torch.exp(e) * b * t_sum
    log_q_series = torch.log(q.clamp(min=torch.finfo(dtype).tiny))
    zc = torch.where(above, z, torch.full_like(z, BETAINC_BGRAT_Q_SWITCH))
    k = torch.arange(1, BETAINC_BGRAT_Q_STEPS.get(dtype, 64) + 1, dtype=dtype, device=z.device)
    bb = b[..., None]
    p00, p01 = _continuant_product(zc[..., None] + 2 * k + 1 - bb, -k * (k - bb))
    frac = (zc + 1 - b) + p01 / p00
    log_q_cf = -zc + b * torch.log(zc) - lgamma_b - torch.log(frac)
    return torch.where(above, log_q_cf, log_q_series)


def _bgrat_log(
    a: Tensor,
    b: Tensor,
    log_m: Tensor,
    lgamma1p_b: Tensor,
    lgamma_b: Tensor,
    d: list[Tensor],
    y: Tensor,
) -> Tensor:
    """Return ``log I_x(a, b)`` by TOMS 708's ``bgrat``, ``a`` large, ``b < 1``, ``y = 1 - x``.

    With ``nu = a + (b - 1)/2`` and ``z = -nu log x``, the expansion of DiDonato and Morris
    in the limit where ``nu (-log x)`` follows a gamma distribution:
    ``I_x(a, b) = M (Q(b, z) + r sum_n d_n J_n)``, ``M = Gamma(a + b) / (Gamma(a) nu^b)``
    (``exp(log_m)``), ``r = z^b e^-z / Gamma(b)``, ``J_n`` by its recurrence in
    ``(log x)^2 / 4`` and ``1 / (4 nu^2)``. ``Q`` keeps its relative accuracy in its upper
    tail (:func:`_log_gammaincc_below_one`), so does the result, in ``log``.
    """
    nu = a + (b - 1) / 2
    log_x = log1p(-y)
    z = -nu * log_x
    log_q = _log_gammaincc_below_one(b, z, lgamma1p_b, lgamma_b)
    ratio = torch.exp(-z + b * torch.log(z) - lgamma_b - log_q)  # r / Q
    t = log_x * log_x / 4
    v = 1 / (4 * nu * nu)
    k = torch.ones_like(z)  # J_n r / Q
    power = torch.ones_like(z)
    total = torch.ones_like(z)
    for n, dn in enumerate(d, start=1):
        k = ((b + 2 * n - 2) * (b + 2 * n - 1) * k + (z + b + 2 * n - 1) * ratio * power) * v
        power = power * t
        total = total + dn * k
    return log_m + log_q + torch.log(total)


def betainc_at(
    a: Tensor,
    b: Tensor,
    series_only: bool = False,
    *,
    a_at_least_one: bool = False,
    b_at_least_one: bool = False,
) -> Callable[[Tensor, Tensor], Tensor]:
    """Return ``(x, y) -> betainc(a, b, x, y)`` with the terms of ``a`` and ``b`` computed once.

    The prefactor's terms, the coefficients of the continued fraction in both orientations
    (the side depends on ``x``) and the shapes of the series are prepared, so a root finder
    evaluates only the terms that depend on ``x``. ``series_only`` is for callers whose
    ``min(a, b)`` is below 1 by construction and who never need a small ``I`` beyond
    ``x = 1/2`` (the Student's t, ``b = 1/2``, whose far tails come from
    :func:`log_betainc_lower`): only the series is built, without ``bgrat``, which would
    otherwise replace it beyond 1/2 for a large ``a``.

    ``b_at_least_one`` and ``a_at_least_one`` are for callers whose shapes are at least 1
    by construction (design 0042): ``bgrat``, which applies only where ``b < 1``, is not
    built for ``b_at_least_one``, nor the series for both. The result is the same where
    the shapes hold; elsewhere it comes from the methods that are built.
    """
    steps = BETAINC_CF_STEPS.get(a.dtype, 256)
    switch = BETAINC_SWITCHES.get(a.dtype, 30000.0)
    terms = BETAINC_SERIES_TERMS.get(a.dtype, 128)
    ab = a + b
    use_series = series_only or not (a_at_least_one and b_at_least_one)
    use_bgrat = not series_only and not b_at_least_one
    if series_only:
        small = torch.ones_like(a, dtype=torch.bool)
    elif use_series:
        small = torch.minimum(a, b) < 1
    else:
        small = torch.zeros_like(a, dtype=torch.bool)
    big = (a * b / ab > switch) & ~small
    mid = ~small & ~big
    one = torch.ones_like(a)
    # The prefactor x^a y^b / B(a, b) of the series and of the continued fraction, the same
    # with (a, x) and (b, y) exchanged: computed once. Stand-in shapes where Paulson applies.
    pa, pb = torch.where(big, one, a), torch.where(big, one, b)
    ps = pa + pb
    rem = _stirling_rem_lanczos(pa) + _stirling_rem_lanczos(pb) - _stirling_rem_lanczos(ps)
    half_log = 0.5 * (torch.log(pa) + torch.log(pb) - torch.log(ps)) - LOG_SQRT_2PI - rem
    two = torch.full_like(a, 2.0)
    ca, cb = torch.where(mid, a, two), torch.where(mid, b, two)  # continued fraction
    cab = ca + cb
    if not series_only:
        cf_ab, cf_ba = _bfrac_coefficients(ca, cb, steps), _bfrac_coefficients(cb, ca, steps)
    if use_series:
        sa, sb = torch.where(small, a, one), torch.where(small, b, one)  # series
        ss = sa + sb
    if use_bgrat:
        # bgrat where a >= BETAINC_BGRAT_MIN > 1 > b: stand-in shapes elsewhere.
        grat = (b < 1) & (a >= BETAINC_BGRAT_MIN.get(a.dtype, 8.0))
        ga = torch.where(grat, a, torch.full_like(a, 10.0))
        gb = torch.where(grat, b, torch.full_like(a, 0.5))
        g_nu = ga + (gb - 1) / 2
        g_log_m = (
            (ga - 0.5) * log1p(gb / ga)
            - gb
            + gb * log1p((gb + 1) / (2 * g_nu))
            + (_stirling_series(ga + gb) - _stirling_series(ga))
        )
        g_lgamma1p = _lgamma1p(gb)
        g_lgamma = g_lgamma1p - torch.log(gb)
        g_d = _bgrat_coefficients(gb, BETAINC_BGRAT_TERMS.get(a.dtype, 8))
    c1, c2 = 1 / (9 * a), 1 / (9 * b)  # Paulson
    log_ba = torch.log(b) - torch.log(a)

    def _series(x: Tensor, y: Tensor, log_pref: Tensor) -> Tensor:
        """Return the series 2F1(a + b, 1; a + 1; x), after the symmetry at x > 1/2."""
        swap = x > 0.5
        qa = torch.where(swap, sb, sa)
        qx = torch.where(swap, y, x)

        def log_step(n: Tensor) -> Tensor:
            ratio = qx[..., None] * ((ss[..., None] + n) / (qa[..., None] + 1 + n))
            return torch.log(no_grad_below_normal(ratio))

        log_sum, last = log_sum_exp_series_blocks(qx, log_step, terms - 1, terms)
        # The terms left out, as a geometric series in the ratio r of the next one: the
        # ratios change slowly that far out. Where the terms still grow (r >= 1) the peak
        # lies beyond the series and the result is 1.
        nxt = float(terms - 1)
        r = qx * ((ss + nxt) / (qa + 1 + nxt))
        growing = r >= 1
        rc = torch.where(growing, torch.full_like(r, 0.5), r)
        log_tail = last + torch.log(no_grad_below_normal(rc)) - log1p(-rc)
        # Where the terms grow the result is 1, and the tail would overflow exp.
        log_tail = torch.where(growing, torch.full_like(r, -math.inf), log_tail)
        log_sum = log_sum + log1p(torch.exp(log_tail - log_sum))
        # The exponent clamped, not the result: exp may overflow where the clamp would
        # then pass 0 * inf to the gradient.
        vs = torch.exp((log_pref - torch.log(qa) + log_sum).clamp(max=0.0))
        vs = torch.where(growing, torch.ones_like(vs), vs)
        return torch.where(swap, 1 - vs, vs)

    def evaluate(x: Tensor, y: Tensor) -> Tensor:
        # I_0 = 0 and I_1 = 1, selected at the end: stand-ins keep log 0 out of the
        # gradient, and below the smallest normal number x and y pass none.
        at_zero, at_one = x <= 0, y <= 0
        ends = at_zero | at_one
        half = torch.full_like(x, 0.5)
        x = no_grad_below_normal(torch.where(ends, half, x))
        y = no_grad_below_normal(torch.where(ends, half, y))
        log_pref = -(pa * phi_ratio(x, pa / ps) + pb * phi_ratio(y, pb / ps)) + half_log
        if series_only:
            series = _series(x, y, log_pref)
            return torch.where(at_zero, torch.zeros_like(series), torch.where(at_one, 1.0, series))

        # Where a is large and b below 1, I_x(a, b) beyond x = 1/2 from bgrat, with its
        # relative accuracy, not as 1 - I_y(b, a) from the series. Where b is the large
        # shape, the series keeps the relative accuracy of I below 1/2, and beyond it I
        # is near 1.
        if use_bgrat:
            use = grat & (y < 0.5)
            yg = torch.where(use, y, torch.full_like(x, 0.25))
            w = torch.exp(_bgrat_log(ga, gb, g_log_m, g_lgamma1p, g_lgamma, g_d, yg))

        # The continued fraction from the side of the mean x lies on: I_x(a, b) below it
        # (lam = a - (a + b) x > 0), 1 - I_y(b, a) above, each with its relative accuracy.
        # lam comes from x below 1/2 and from y above, where each carries its digits.
        clam = torch.where(x <= 0.5, ca - cab * x, cab * y - cb)
        flip = clam < 0
        fl = flip[..., None]
        k, l_, e = (torch.where(fl, w, v) for v, w in zip(cf_ab[:3], cf_ba[:3], strict=True))
        cf_c1 = torch.where(flip, cf_ba[3], cf_ab[3])
        fx, fy = torch.where(flip, y, x), torch.where(flip, x, y)
        v = torch.exp(log_pref) * _bfrac_value(k, l_, e, cf_c1, fx, fy, clam.abs())
        frac = torch.where(flip, 1 - v, v)

        # I_x(a, b) = P(F(2a, 2b) <= b x / (a y)), with the cube-root normal approximation.
        # Near the mean the log of the ratio comes from t = b x / (a y) - 1 = -lam / (a y),
        # lam = a - (a + b) x formed from x below 1/2 and from y above, where each carries
        # its digits: the four logs round by |log b| eps each, which z multiplies by
        # sqrt(9h), 1.6e-4 in float32 at a = 1e7, b = 8e4. Beyond |t| = 1/2, |z| > 19.
        # near is decided without a division: a y underflows for small shapes, and its
        # zero would pass 0 * inf to the gradient. Where |t| < 1/2, a y is close to b x.
        lam = torch.where(x <= 0.5, a - ab * x, ab * y - b)
        den = a * y
        near = big & (lam.abs() < 0.5 * den)
        t = -lam / torch.where(near, den, torch.ones_like(den))
        direct = log_ba + torch.log(x) - torch.log(y)
        centred = log1p(torch.where(near, t, torch.zeros_like(t)))
        lf3 = (torch.where(near, centred, direct) / 3).clamp(-30.0, 30.0)
        f3 = torch.exp(lf3)
        z = ((1 - c2) * expm1(lf3) + (c1 - c2)) / torch.sqrt(c2 * f3 * f3 + c1)
        out = torch.where(big, normal_cdf(z), frac)
        if use_series:
            series = _series(x, y, log_pref)
            if use_bgrat:
                series = torch.where(use, w, series)
            out = torch.where(small, series, out)
        return torch.where(at_zero, torch.zeros_like(out), torch.where(at_one, 1.0, out))

    return evaluate


def log_betainc_lower(a: Tensor, b: Tensor, x: Tensor, y: Tensor) -> Tensor:
    """Return ``log I_x(a, b)`` for ``x <= 1/2``; ``y`` is ``1 - x``.

    The positive series that :func:`betainc` sums where ``min(a, b) < 1``, here without
    the symmetry and with 512 terms in blocks of 128, summed in log space, so values far
    below the smallest float keep their relative accuracy. At ``x <= 1/2`` the
    ratio of consecutive terms stays below ``1/2`` and the series converges well within
    its terms; larger ``x`` is outside the contract.
    """
    s = a + b
    log_pref = log_beta_prefactor(a, b, x, y, _stirling_rem_lanczos) - torch.log(a)

    def log_step(n: Tensor) -> Tensor:
        return torch.log(x[..., None] * ((s[..., None] + n) / (a[..., None] + 1 + n)))

    log_sum, _ = log_sum_exp_series_blocks(x, log_step, BETAINC_TERMS - 1, BETAINC_BLOCK)
    return log_pref + log_sum


def betainc(
    a: Tensor,
    b: Tensor,
    x: Tensor,
    y: Tensor,
    series_only: bool = False,
    *,
    a_at_least_one: bool = False,
    b_at_least_one: bool = False,
) -> Tensor:
    """Return the regularised incomplete beta function ``I_x(a, b)``; ``y`` is ``1 - x``.

    Passing ``1 - x`` separately keeps it exact when the caller knows it. Three methods
    share the centred prefactor ``x^a y^b / B(a, b)`` (design 0039):

    - ``min(a, b) >= 1`` and ``h = ab / (a + b)`` up to a switch (1000 in float32, 3e4 in
      float64): the continued fraction of TOMS 708's ``bfrac`` (DiDonato and Morris),
      from the side of the mean where ``x`` lies, ``I_x(a, b)`` below it and
      ``1 - I_{1-x}(b, a)`` above, so a tail keeps its relative accuracy instead of
      rounding to 0 in ``1 - I``. Its ``lam = a - (a + b) x`` comes from ``x`` below 1/2
      and from ``y`` above. 64 steps in float32 and 256 in float64, multiplied as 2x2
      matrices in a pairwise tree.
    - ``min(a, b) < 1``: the positive series ``2F1(a + b, 1; a + 1; x)`` after the
      symmetry ``I_x(a, b) = 1 - I_{1-x}(b, a)`` at ``x > 1/2``, 64 terms in float32 and
      128 in float64, plus the terms left out as a geometric series in the ratio of the
      next one, as in :func:`gammainc`. Except, for ``b < 1`` and ``a`` from 3 (float32)
      or 8 (float64), at ``x > 1/2``: TOMS 708's ``bgrat``, the expansion in the limit
      where ``(a + (b - 1)/2)(-log x)`` follows a gamma distribution (design 0040), so the
      lower tail of a large ``a`` beyond 1/2 keeps its relative accuracy instead of being
      ``1 - I``.
    - Above the switch: Paulson's normal approximation, centred with ``expm1``; near the
      mean its log ratio ``log(bx / (ay))`` is ``log1p(t)``, ``t = -lam / (a y)``.

    Absolute error in float64 <= 2e-7, from Paulson's approximation just above the
    switch; the continued fraction and the series stay below 2e-12 on the grids of design
    0039. In float32, for
    ``min(a, b) < 1e5``, <= 1.3e-5 within 9 standard deviations of the mean, again from
    Paulson's approximation, and <= 1.2e-5 for any ``x``. Below the switch a result
    below 1/2 keeps its relative accuracy (where a shape is below 1, 2e-13 in float64 and
    1.3e-5 in float32, shapes down to 1e-30; design 0040), except for ``b < 1`` beyond
    ``x = 1/2`` with ``a`` below the least ``a`` of ``bgrat`` (3 in float32, 8 in
    float64): there it is ``1 - I``, accurate in float64 to 2.1e-14 absolute, so a lower
    tail below that is lost. ``series_only`` (see :func:`betainc_at`) builds the
    series alone; ``a_at_least_one`` and ``b_at_least_one`` leave out the methods that such
    shapes never select.
    """
    a, b, x, y = torch.broadcast_tensors(a, b, x, y)  # type: ignore[no-untyped-call]
    return betainc_at(
        a, b, series_only, a_at_least_one=a_at_least_one, b_at_least_one=b_at_least_one
    )(x, y)
