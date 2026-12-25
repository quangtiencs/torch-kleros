"""Beta distribution head for proportions."""

import math
from collections.abc import Sequence
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor

from kleros import _math
from kleros._typing import Noise, Params
from kleros.layers.heads._base import DistributionHead, ParamSpec
from kleros.layers.heads.gamma import gamma_quantile_start, log_inverse_beta_half
from kleros.layers.heads.weibull import _lgamma1p

__all__ = ["IndependentBeta"]


# Safeguarded Halley steps of the quantiles: from the start of design 0038, four reach the
# accuracy of the cdf in float64 on every grid of that design, plus one, as in design 0009,
# D3 (seven from the start of invbetai, D8).
QUANTILE_STEPS = 5


def _log1mexp(x: Tensor) -> Tensor:
    """Return ``log(1 - exp(x))`` for ``x < 0``, ONNX-safe."""
    return torch.log(-_math.expm1(x))


def _log_beta_norm(a: Tensor, b: Tensor) -> Tensor:
    """Return ``log(sqrt(ab / (a + b)) / (sqrt(2 pi) B(a, b))) - a log(a/s) - b log(b/s)``.

    The terms of ``log B(a, b)`` in the centred density (``log_beta_prefactor``), with the
    remainders of the Stirling series (design 0024, Q4): ``log B(a, b)`` is
    ``a log(a / s) + b log(b / s)`` minus this, ``s = a + b``.
    """
    rem = _math._stirling_rem_lanczos
    s = a + b
    return (
        0.5 * (torch.log(a) + torch.log(b) - torch.log(s))
        - _math.LOG_SQRT_2PI
        - (rem(a) + rem(b) - rem(s))
    )


def beta_quantile_start(
    a: Tensor,
    b: Tensor,
    q: Tensor,
    z: Tensor | None = None,
    log_beta: Tensor | None = None,
) -> Tensor:
    """Return a start in ``logit y`` for the quantile at level ``q`` of ``Beta(a, b)``.

    The start of Numerical Recipes' ``invbetai`` (design 0009, D2): for ``a, b >= 1``,
    Abramowitz and Stegun 26.5.22 with the normal quantile; otherwise the tail power laws
    ``y ~ (a w q)^(1/a)`` and ``1 - y ~ (b w (1 - q))^(1/b)``, ``w = t + u``,
    ``t = (a / (a + b))^a / a``, ``u = (b / (a + b))^b / b``, on the side of ``t / w`` where
    the level falls. Every branch in logs, so starts far in a tail keep their digits.

    Two corrections where that start lies units of ``logit y`` from the root (design 0038):

    - ``a >= 1 > b``, where the upper power law applies or the start lies above 1/2: the
      lower of the start and the gamma limit of the beta distribution, ``n (-log y)``
      distributed as ``Gamma(b, 1)`` with ``n = a + (b - 1)/2``, which matches the mean of
      ``-log y`` to second order in ``1/a``. Its quantile at the upper tail ``q`` comes
      from :func:`~kleros.layers.heads.gamma.gamma_quantile_start`.
    - ``a, b >= 1``: at least the root of ``q = y^a / (a B(a, b))``, a lower bound of the
      quantile because ``F(y) <= y^a / (a B(a, b))`` for ``b >= 1``. Abramowitz and Stegun's
      normal start misses deep levels by hundreds of units there.

    ``z``, the upper-tail normal quantile of ``q`` (A&S's), is computed unless given;
    ``log_beta``, ``log B(a, b)``, likewise.
    """
    if z is None:
        z = -_math.ndtri(q, 1 - q)
    if log_beta is None:
        s = a + b
        log_beta = a * torch.log(a / s) + b * torch.log(b / s) - _log_beta_norm(a, b)
    big = (a >= 1) & (b >= 1)
    two = torch.full_like(a, 2.0)
    ab, bb = torch.where(big, a, two), torch.where(big, b, two)  # 2a - 1, 2b - 1 > 0
    inv_a, inv_b = 1 / (2 * ab - 1), 1 / (2 * bb - 1)
    lam = (z * z - 3) / 6
    h = 2 / (inv_a + inv_b)
    w = z * torch.sqrt(h + lam) / h - (inv_b - inv_a) * (lam + 5 / 6 - 2 / (3 * h))
    normal = torch.log(ab) - torch.log(bb) - 2 * w  # y = a / (a + b e^{2w})
    log_s = torch.log(a + b)
    log_t = a * (torch.log(a) - log_s) - torch.log(a)
    log_u = b * (torch.log(b) - log_s) - torch.log(b)
    m = torch.maximum(log_t, log_u)
    log_w = m + _math.log1p(torch.exp(-torch.abs(log_t - log_u)))
    lower = torch.log(q) < log_t - log_w
    eps = torch.finfo(a.dtype).eps
    log_y = ((torch.log(a) + log_w + torch.log(q)) / a).clamp(max=-eps)  # lower tail
    log_ym = ((torch.log(b) + log_w + _math.log1p(-q)) / b).clamp(max=-eps)  # upper tail
    tails = torch.where(lower, log_y - _log1mexp(log_y), _log1mexp(log_ym) - log_ym)
    start = torch.where(big, normal, tails)
    # The gamma limit: n (-log y) ~ Gamma(b), so -log y = x / n with Q_Gamma(b, x) = q.
    limit = (a >= 1) & (b < 1) & (~lower | (start > 0))
    one = torch.ones_like(a)
    k = torch.where(limit, b, one)
    log_x = gamma_quantile_start(k, 1 - q, z, upper=q)
    u_lim = torch.exp(log_x) / torch.where(limit, a + (b - 1) / 2, one)  # -log y
    start = torch.where(limit, torch.minimum(start, -u_lim - _log1mexp(-u_lim)), start)
    # The lower power law with B(a, b), a lower bound of the root where b >= 1.
    log_yb = ((torch.log(a) + log_beta + torch.log(q)) / a).clamp(max=-eps)
    return torch.where(big, torch.maximum(start, log_yb - _log1mexp(log_yb)), start)


def beta_quantile(
    a: Tensor, b: Tensor, q: Tensor, z: Tensor | None = None
) -> tuple[Tensor, Tensor]:
    """Return the beta quantile ``y`` at levels ``q`` and its complement ``1 - y``.

    Solves the cdf in ``logit y`` by safeguarded Halley from :func:`beta_quantile_start`;
    ``a``, ``b`` and ``q`` have the same shape. ``z``, the normal quantiles of ``q`` for the
    start (broadcasting against ``q``), is computed in the graph unless given. Both outputs
    keep their relative accuracy, also where ``y`` rounds to 0 or 1.

    The steps work on the smaller tail, ``log F - log q`` for ``q <= 1/2`` and, through
    ``Q(a, b, q) = 1 - Q(b, a, 1 - q)``, the same for ``1 - q`` above: in ``logit y`` the log
    of a tail is concave and linear far out, where ``F`` grows like ``y^a``, so the steps
    converge from any start and reach a quantile below the smallest float, whose nearest
    representable value is the bracket's end. On ``F - q`` there, each step would move
    ``logit y`` by only ``1 / a``. Both derivatives of ``g = log F - log q`` come without
    another special function: ``g' = p / F`` with the density ``p = y^a (1 - y)^b / B(a, b)``
    in ``logit y``, and ``g'' = g' (a (1 - y) - b y - g')`` (design 0009, D8).
    """
    mirror = q > 0.5
    aa, bb = torch.where(mirror, b, a), torch.where(mirror, a, b)
    tail = torch.where(mirror, 1 - q, q)  # exact for q >= 1/2
    betainc = _math.betainc_at(aa, bb)  # hoisted out of the loop
    log_tail = torch.log(tail)
    # The terms of log B(a, b) in the centred density, computed once (log_beta_prefactor),
    # with the remainder of the series (design 0024, Q4); the start needs log B itself.
    s = aa + bb
    ra, rb = aa / s, bb / s
    log_norm = _log_beta_norm(aa, bb)
    log_beta = aa * torch.log(ra) + bb * torch.log(rb) - log_norm

    def cdf(t: Tensor) -> Tensor:
        return betainc(torch.exp(-F.softplus(-t)), torch.exp(-F.softplus(t)))

    def fn(t: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        # d log F / d logit y = y (1 - y) f(y) / F, from the centred prefactor of the series.
        y, ym = torch.exp(-F.softplus(-t)), torch.exp(-F.softplus(t))
        log_f = torch.log(betainc(y, ym))
        log_p = log_norm - (aa * _math.phi_ratio(y, ra) + bb * _math.phi_ratio(ym, rb))
        slope = torch.exp(log_p - log_f)
        return log_f - log_tail, slope, slope * (aa * ym - bb * y - slope)

    # Bracket in logit(y) from the least subnormal of the dtype to its mirror; the cdf
    # receives y and 1 - y separately, so it stays exact where y itself rounds to 1. At the
    # ends g is finite: below them y would round to 0 and g to -inf, which tells the steps
    # nothing. A quantile below every float becomes the least subnormal, the positive float
    # whose cdf is nearest the level, rather than 0, whose log density is -inf.
    info = torch.finfo(a.dtype)
    lo = torch.full_like(a, math.log(info.tiny * info.eps))
    # The upper-tail normal quantile of the smaller tail is |Phi^-1(q)|.
    z_tail = None if z is None else torch.abs(z).expand_as(tail)
    start = beta_quantile_start(aa, bb, tail, z_tail, log_beta)
    t = _math.halley_root(fn, cdf, lo, -lo, tail, start, QUANTILE_STEPS)
    t = torch.where(mirror, -t, t)  # back from the mirrored problem
    # 1 - exp(-softplus(t)) rounds correctly near 1, where sigmoid can be one ulp off and
    # one float32 ulp can move the cdf of a concentrated beta by more than 1e-3.
    upper, lower = torch.exp(-F.softplus(t)), torch.exp(-F.softplus(-t))
    y = torch.where(t > 0, 1 - upper, lower)
    return y, torch.where(t > 0, upper, 1 - lower)


# ---------------------------------------------------------------------- CRPS (design 0026)

# The expected excess uses the same series up to ratios of 3/4 (y <= 3/4 and
# y phi <= 3/4 (b + 1)): the ratio m_(n+1) / m_n moves monotonically from its first value
# to y, and n 0.75^n falls below the dtype's epsilon by these counts.
_EXCESS_RATIO = 0.75
_EXCESS_TERMS = {torch.float32: 80, torch.float64: 150}
# Terms of the series of E(y - X)_+ near a bound, by dtype: its term ratios stay below 1/2
# where it is used and its factor (1 + n (1 - mu)) grows linearly.
_PARTIAL_TERMS = {torch.float32: 40, torch.float64: 64}
# lgamma(1/2 + x) - lgamma(1/2) = sum_k c_k x^k, c_1 = digamma(1/2) = -gamma - 2 log 2,
# c_k = (-1)^k (2^k - 1) zeta(k) / k: radius 1/2, used below x = 1/4 (40 terms, 1e-12).
_HALF_SERIES = (-_math.EULER_GAMMA - 2 * math.log(2.0),) + tuple(
    (-1) ** k * (2**k - 1) * _math._zeta(k) / k for k in range(2, 41)
)
_PSI_SERIES_UPTO = 0.25
# From this b on, psi(phi) - psi(b) is formed from the Bregman divergence of lgamma.
_B_BREGMAN = 1.0


def dirichlet_entropy(alpha: Tensor, total: Tensor) -> Tensor:
    """Return the entropy of ``Dirichlet(alpha)`` for ``alpha`` of shape ``[..., K]``.

    The beta distribution is ``K = 2``.

    ``total`` is ``alpha.sum(-1)``, passed so that the beta head uses its concentration.
    Stirling's formula for ``lgamma`` and ``digamma`` in
    ``log B(alpha) + (total - K) digamma(total) - sum (alpha_i - 1) digamma(alpha_i)``
    cancels the terms of size ``alpha log alpha`` by hand, leaving
    ``sum log(alpha_i) / 2 + (1/2 - K) log(total)``, terms in ``1/alpha`` and the
    Stirling remainders (design 0027). ONNX-safe (served).
    """
    k = alpha.shape[-1]
    rem, drem = _math.stirling_rem, _math.stirling_rem_derivative_safe
    return (
        0.5 * torch.log(alpha).sum(-1)
        + (0.5 - k) * torch.log(total)
        + (k - 1) * _math.LOG_SQRT_2PI
        + (k - 1) / 2
        + k / (2 * total)
        - (0.5 / alpha).sum(-1)
        + rem(alpha).sum(-1)
        - rem(total)
        + (total - k) * drem(total)
        - ((alpha - 1) * drem(alpha)).sum(-1)
    )


class _BetaCrpsParts(NamedTuple):
    """The pieces of the beta score that the zero-one-inflated head shares."""

    inside: Tensor  # 0 < y < 1
    ys: Tensor  # y inside, mu elsewhere
    cdf: Tensor  # I_ys(a, b)
    g: Tensor  # ys^a (1 - ys)^b / B(a, b)
    h: Tensor  # B(1/2, phi) / (B(1/2, a) B(1/2, b)); half the mean difference is h / phi
    lower: Tensor  # near 0: the positive series of E(y - X)_+ converges
    upper: Tensor  # near 1: the same for E(X - y)_+
    below: Tensor  # E(y - X)_+ where lower
    above: Tensor  # E(X - y)_+ where upper
    at0: Tensor  # the score at y = 0, E min(X, X')
    at1: Tensor  # the score at y = 1, E[1 - max(X, X')]


def _psi(x: Tensor) -> Tensor:
    """Return ``log(x B(1/2, x))``, which tends to 0 with ``x`` and keeps its digits there.

    ``lgamma(1 + x) - (lgamma(x + 1/2) - lgamma(1/2))``: both differences from their
    Maclaurin series below 1/4, from torch's ``lgamma`` up to 1; above,
    ``log x - log(1 / B(1/2, x))``.
    """
    tiny = x < _PSI_SERIES_UPTO
    xt = torch.where(tiny, x, torch.full_like(x, _PSI_SERIES_UPTO))
    poly = torch.zeros_like(xt)
    for c in reversed(_HALF_SERIES):
        poly = (poly + c) * xt
    series = _lgamma1p(xt) - poly
    small = x < 1
    xs = torch.where(small, x, torch.ones_like(x))
    direct = _lgamma1p(xs) - (torch.lgamma(xs + 0.5) - 0.5 * math.log(math.pi))
    xb = torch.where(small, torch.ones_like(x), x)
    large = torch.log(xb) - log_inverse_beta_half(xb)
    return torch.where(tiny, series, torch.where(small, direct, large))


def _log_h_over_a_small(a: Tensor, b: Tensor) -> Tensor:
    """Return ``log(h / a)`` for ``a < 1 <= b`` (safe arguments elsewhere).

    ``-psi(a) + a (digamma(b) - digamma(b + 1/2)) + D(a + b, b) - D(a + b + 1/2, b + 1/2)``
    with ``D`` the Bregman divergence of ``lgamma``: ``psi(a + b) - psi(b)`` without the
    cancellation of two terms of the order of ``log b``.
    """
    ok = (a < 1) & (b >= _B_BREGMAN)
    a = torch.where(ok, a, torch.full_like(a, 0.5))
    b = torch.where(ok, b, torch.full_like(b, 2.0))
    c = a + b
    return (
        -_psi(a)
        + a * (torch.digamma(b) - torch.digamma(b + 0.5))
        + _math.lgamma_bregman(c, b)
        - _math.lgamma_bregman(c + 0.5, b + 0.5)
    )


def _bound_scores(mu: Tensor, phi: Tensor) -> tuple[Tensor, Tensor]:
    """Return the scores at 0 and at 1, ``mu - h/phi`` and ``1 - mu - h/phi``.

    ``-mu expm1(log(h / a))`` with ``log(h / a) = log(1 - mu) - psi(a) - psi(b) + psi(phi)``
    (the logarithms of ``a``, ``b`` and ``phi`` cancel exactly), so they keep their relative
    accuracy where ``mu - h/phi`` cancels: the score at 0 tends to ``mu^2`` as ``phi``
    tends to 0.
    """
    a, b = mu * phi, (1 - mu) * phi
    psi_a, psi_b, psi_phi = _psi(a), _psi(b), _psi(phi)
    lam0 = torch.log1p(-mu) - psi_a - psi_b + psi_phi
    lam1 = torch.log(mu) - psi_a - psi_b + psi_phi
    lam0 = torch.where((a < 1) & (b >= _B_BREGMAN), _log_h_over_a_small(a, b), lam0)
    lam1 = torch.where((b < 1) & (a >= _B_BREGMAN), _log_h_over_a_small(b, a), lam1)
    return -mu * torch.expm1(lam0), -(1 - mu) * torch.expm1(lam1)


def _partial_below(
    a: Tensor, phi: Tensor, mu1: Tensor, y: Tensor, log_g: Tensor, terms: int | None = None
) -> Tensor:
    """Return ``E(y - X)_+ = (g y / a) sum_n m_n (1 + n mu1) / (a + 1 + n)``.

    ``m_0 = 1``, ``m_(n+1) = m_n y (phi + n) / (a + 1 + n)``, the terms of the series of
    ``I_y(a, b)``, and ``mu1 = 1 - mu``: positive terms whose ratios are at most 1/2 where
    ``y <= 1/2`` and ``y phi <= (a + 1) / 2``. With ``b``, ``mu`` and ``1 - y`` in place
    of ``a``, ``1 - mu`` and ``y``, it is ``E(X - y)_+``. ``terms`` defaults to
    ``_PARTIAL_TERMS``.
    """
    m = torch.ones_like(y)
    total = torch.zeros_like(y)
    for n in range(terms or _PARTIAL_TERMS.get(y.dtype, 64)):
        total = total + m * (1 + n * mu1) / (a + 1 + n)
        m = m * y * (phi + n) / (a + 1 + n)
    return torch.exp(log_g) * y / a * total


def _floor_subnormal(y: Tensor) -> Tensor:
    """Raise a positive subnormal ``y`` to the smallest normal float, the head's floor.

    ``d log y / dy`` overflows below it in float32. The value moves by less than ``tiny``;
    the gradient in ``y`` is kept, so the derivative of the score is taken at ``tiny``.
    """
    tiny = torch.finfo(y.dtype).tiny
    low = (y > 0) & (y < tiny)
    lifted = y + (torch.full_like(y, tiny) - y).detach()
    return torch.where(low, lifted, y)


def _beta_crps_parts(mu: Tensor, phi: Tensor, y: Tensor) -> _BetaCrpsParts:
    """Return the pieces of the beta score at ``y`` (``y`` already floored)."""
    a, b = mu * phi, (1 - mu) * phi
    inside = (y > 0) & (y < 1)
    ys = torch.where(inside, y, mu)
    y1 = 1 - ys
    cdf = _math.betainc(a, b, ys, y1)
    g = torch.exp(_math.log_beta_prefactor(a, b, ys, y1))
    h = torch.exp(log_inverse_beta_half(a) + log_inverse_beta_half(b) - log_inverse_beta_half(phi))
    at0, at1 = _bound_scores(mu, phi)
    # Near a bound: y <= 1/2 and y phi <= (a + 1) / 2, and the mirror near 1.
    yc = 1 - y
    lower = inside & (y <= 0.5) & (y * phi <= 0.5 * (a + 1))
    upper = inside & (yc <= 0.5) & (yc * phi <= 0.5 * (b + 1))
    safe_lo = 0.25 * torch.minimum(torch.full_like(a, 0.5), 0.5 * (a + 1) / phi)
    safe_hi = 0.25 * torch.minimum(torch.full_like(b, 0.5), 0.5 * (b + 1) / phi)
    yl = torch.where(lower, y, safe_lo)
    yu = torch.where(upper, yc, safe_hi)
    below = _partial_below(a, phi, 1 - mu, yl, _math.log_beta_prefactor(a, b, yl, 1 - yl))
    above = _partial_below(b, phi, mu, yu, _math.log_beta_prefactor(b, a, yu, 1 - yu))
    return _BetaCrpsParts(inside, ys, cdf, g, h, lower, upper, below, above, at0, at1)


def _beta_crps_inside(mu: Tensor, phi: Tensor, parts: _BetaCrpsParts) -> Tensor:
    """Return the beta score at ``parts.ys``, centred; meaningful where ``parts.inside``.

    ``(y - mu)(2F - 1) + (2g - h) / phi``; near 0 the score at 0 minus ``y`` plus
    ``2 E(y - X)_+`` from its positive series, near 1 its mirror.
    """
    ys, f = parts.ys, parts.cdf
    inner = ((ys - mu) * (2 * f - 1) + (2 * parts.g - parts.h) / phi).clamp(min=0)
    inner = torch.where(parts.lower, (parts.at0 - ys + 2 * parts.below).clamp(min=0), inner)
    return torch.where(parts.upper, (parts.at1 - (1 - ys) + 2 * parts.above).clamp(min=0), inner)


def _beta_crps(mu: Tensor, phi: Tensor, y: Tensor) -> Tensor:
    """Return the CRPS of the beta distribution at ``y``, centred, for any ``y``.

    Inside ``(0, 1)`` :func:`_beta_crps_inside`; at or below 0 the score at 0 plus the
    distance to it, at or above 1 the score at 1 plus the distance.
    """
    y = _floor_subnormal(y)
    parts = _beta_crps_parts(mu, phi, y)
    inner = _beta_crps_inside(mu, phi, parts)
    below = parts.at0.clamp(min=0) - y
    above = parts.at1.clamp(min=0) + (y - 1)
    return torch.where(parts.inside, inner, torch.where(y <= 0, below, above))


def beta_excess(a: Tensor, b: Tensor, k: Tensor, kc: Tensor | None = None) -> Tensor:
    """Return ``E[(X - k)+]`` of ``X ~ Beta(a, b)``, for any ``k`` (served).

    With ``phi = a + b`` and ``mu = a / phi``: ``(mu - k) S + g / phi``, ``S = P(X > k)``
    and ``g = k^a (1 - k)^b / B(a, b)``, positive terms up to the mean; above it the same
    difference, whose terms are equal far in the tail, so there, where ``1 - k <= 3/4``
    and ``(1 - k) phi <= 3/4 (b + 1)``, the positive series of :func:`_partial_below`.
    ``mu - k`` below 0 and 0 above 1. ``kc``, ``1 - k`` when the caller has it exactly,
    keeps ``k`` next to 1; the deficit is ``beta_excess(b, a, 1 - k, k)``.
    """
    phi = a + b
    mu, mu_c = a / phi, b / phi
    kc = 1 - k if kc is None else kc
    inside = (k > 0) & (kc > 0)
    ks = torch.where(inside, k, mu)
    yc = torch.where(inside, kc, mu_c)
    survival = _math.betainc(b, a, yc, ks)
    g = torch.exp(_math.log_beta_prefactor(a, b, ks, yc))
    general = ((mu - ks) * survival + g / phi).clamp(min=0.0)
    r = _EXCESS_RATIO
    near = inside & (yc <= r) & (yc * phi <= r * (b + 1)) & (ks > mu)
    safe = 0.5 * torch.minimum(torch.full_like(b, r), r * (b + 1) / phi)
    yu = torch.where(near, yc, safe)
    log_g = _math.log_beta_prefactor(b, a, yu, 1 - yu)
    series = _partial_below(b, phi, mu, yu, log_g, _EXCESS_TERMS.get(k.dtype, 150))
    inner = torch.where(near, series, general)
    return torch.where(inside, inner, torch.where(k <= 0, mu - k, torch.zeros_like(k)))


def beta_lower_tail_means(a: Tensor, b: Tensor, levels: list[float], z: Tensor) -> Tensor:
    """Return the lower tail means of ``Beta(a, b)`` at ``levels``, the last axis of ``a``.

    Rockafellar and Uryasev, ``y - E[(y - X)+] / level`` at the quantile ``y``, subtract
    a value of the size of ``y`` when the tail is far smaller than its quantile (a small
    ``a``). Where ``y <= 1/2`` the incomplete beta function is its own series, accurate in
    relative terms, and the same value is written ``mu I_y(a + 1, b) / level - y
    expm1(log I_y(a, b) - log level)``, ``E[X 1{X <= y}] = mu I_y(a + 1, b)``: a positive
    term and a correction of the order of the error of ``y``. ``z`` are the normal
    quantiles of the levels, for the start of the quantile.
    """
    lv = torch.tensor(levels, dtype=a.dtype, device=a.device)
    y, yc = beta_quantile(a, b, lv + torch.zeros_like(a), z)
    inv = torch.tensor([1 / v for v in levels], dtype=a.dtype, device=a.device)
    rockafellar = y - beta_excess(b, a, yc, y) * inv
    low = y <= 0.5
    ys = torch.where(low, y, torch.full_like(y, 0.25))
    ysc = 1 - ys
    log_lv = torch.tensor([math.log(v) for v in levels], dtype=a.dtype, device=a.device)
    part = _math.betainc(a + 1, b, ys, ysc)
    # The mass below 1/4 underflows for a concentrated beta, whose quantile lies above
    # 1/2: 1 there keeps log 0 out of the gradient of the branch taken.
    tail = torch.where(low, _math.betainc(a, b, ys, ysc), torch.ones_like(ys))
    direct = a / (a + b) * part * inv - ys * torch.expm1(torch.log(tail) - log_lv)
    out = torch.where(low, direct, rockafellar)
    return torch.minimum(out, y).clamp(min=0.0)  # between 0 and the quantile


class IndependentBeta(DistributionHead):
    r"""Beta distribution head for proportions in ``(0, 1)``.

    Maps the network output to the mean proportion and the concentration of an independent
    beta distribution for every element of the target: beta regression. It suits rates,
    shares and fractions, whose spread shrinks near 0 and 1.

    Read more in the :ref:`User Guide <heads-beta>`.

    Parameters
    ----------
    event_shape : int or tuple of int, default=()
        Shape of one target. ``()`` means one scalar target per sample.
    min_positive : float, default=1e-6
        Distance of ``proportion`` from 0 and 1, and floor of ``concentration``.

    Attributes
    ----------
    input_size : int
        Number of raw features the head expects, ``2 * prod(event_shape)``.

    Raises
    ------
    TypeError
        If ``target_loc`` or ``target_scale`` is passed: proportions are not standardised.
    ValueError
        If an argument is invalid.

    See Also
    --------
    IndependentBernoulli : For outcomes that are exactly 0 or 1.

    Notes
    -----
    The support is :math:`0 < y < 1`. With :math:`\mu` = ``proportion`` (``"unit_interval"``,
    no role) and :math:`\phi` = ``concentration`` (``"positive_exp"``, no role), the shape
    values are :math:`\alpha = \mu \phi` and :math:`\beta = (1 - \mu) \phi`
    (mean-precision beta regression [1]_), and the density is

    .. math::

        p(y) = \frac{y^{\alpha - 1} (1 - y)^{\beta - 1}}{B(\alpha, \beta)}.

    The mean is ``proportion`` and the standard deviation
    :math:`\sqrt{\mu (1 - \mu) / (1 + \phi)}`. ``log_prob`` uses a centred form of
    :math:`\log(y^\alpha (1 - y)^\beta / B(\alpha, \beta))`, so it keeps its precision for
    large concentrations where ``lgamma`` differences cancel. A log link for
    ``concentration`` trains better than softplus when it spans orders of magnitude
    (design 0001, Q1). ``y`` equal to 0 or 1 has ``log_prob = -inf``; squeeze such data,
    e.g. ``(y * (n - 1) + 0.5) / n``.

    The cdf is the ONNX-safe regularised incomplete beta function, given ``y`` and
    ``1 - y`` separately. Quantiles solve :math:`F(y) = q` in ``logit(y)`` by five
    steps of safeguarded Halley from the start of Numerical Recipes' ``invbetai`` [2]_,
    corrected where one shape is below 1 by the limit in which
    :math:`(a + (b - 1)/2)(-\log y)` follows a gamma distribution, and at deep levels by a
    power-law lower bound of the quantile (design 0038), inside a bracket down to the
    smallest subnormal of the dtype; each step costs one evaluation of the cdf, and the
    gradients follow the implicit function theorem. They meet
    :math:`|F(Q(q)) - q| \le 10^{-4}` (the "special" tier) wherever the quantile is
    representable. Float32 cannot resolve ``y`` within ``6e-8`` of 1, and tiny shape values
    put low quantiles below the dtype's range, so quantiles there are rounding-limited.
    ``sample`` and ``rsample`` build the draw from two log-space gamma draws,
    :math:`\operatorname{sigmoid}(\log G_\alpha - \log G_\beta)`, which neither underflows
    for small concentrations nor loses gradients; ``transform_noise`` is the ONNX-safe
    inverse cdf of ``U(0, 1)`` noise and agrees with them in distribution.

    :meth:`~kleros.layers.DistributionHead.kl_divergence` has a closed form between two
    parameter sets of this head, centred so that it stays accurate when they are close.

    :meth:`~kleros.layers.DistributionHead.entropy` is
    :math:`\log B(\alpha, \beta) - (\alpha - 1)\psi(\alpha) - (\beta - 1)\psi(\beta)
    + (\phi - 2)\psi(\phi)`, written with Stirling's formula so that the terms of size
    :math:`\phi \log \phi` cancel by hand: an error of 4e-7 of :math:`\max(1, |h|)` in
    float32 and 1e-12 in float64 for shape values from 1e-6 to 1e9. The direct form
    of ``torch.distributions.Beta`` is off by a nat in float32 at
    :math:`\phi = 3 \cdot 10^6`.

    :meth:`~kleros.layers.DistributionHead.crps` has the closed form [3]_

    .. math::

        \mathrm{CRPS} = (y - \mu)(2F(y) - 1) + \frac{2 g(y) - h}{\phi},
            \qquad g(y) = \frac{y^\alpha (1 - y)^\beta}{B(\alpha, \beta)}, \;
            h = \frac{B(\tfrac12, \phi)}{B(\tfrac12, \alpha) B(\tfrac12, \beta)}

    with :math:`\alpha = \mu\phi` and :math:`\beta = (1 - \mu)\phi`, both
    :math:`g` and :math:`h` computed in log space. Near a bound, where this
    difference would cancel, the score is the score at 0 minus ``y`` plus twice
    :math:`\mathbb{E}(y - X)_+` from a series of positive terms (the mirror near
    1), and the score at 0, :math:`\mu - h/\phi`, is formed without cancellation.
    A target outside ``[0, 1]`` adds its distance to the bound. In float32 the error
    is below 2e-5 of the score up to ``concentration = 100`` and below 7e-6 for
    targets at or near a bound; above, it is that of the cdf, the regularised
    incomplete beta function, whose float32 absolute error reaches 1e-5 at
    ``concentration = 1e6`` (4e-4 of the score there; the published form of [3]_ is
    wrong by 4.5e-3 at ``concentration = 1e3`` and by orders of magnitude at 1e6).
    The gradients in the distribution parameters carry the same floor. The score
    costs about 25 times the NLL. Its derivative in ``y`` is taken at the smallest
    normal float for subnormal targets.

    :meth:`~kleros.layers.DistributionHead.expected_excess` is
    :math:`(\mu - k) S + g / \phi`, :math:`S = P(Y > k)` and
    :math:`g = k^a (1 - k)^b / B(a, b)`: positive terms up to the mean, and next to 1
    the positive series of the CRPS; the deficit is its mirror. ``upper_cvar`` is the
    quantile plus the excess over the tail mass (Rockafellar and Uryasev); ``lower_cvar``
    is the mirror where the quantile :math:`y > 1/2`, and
    :math:`\mu I_y(a + 1, b) / \alpha - y\,\mathrm{expm1}(\log I_y(a, b) - \log \alpha)`
    below, so that a tail far below its quantile (a small :math:`a`) keeps its relative
    accuracy. Against mpmath, for levels from 0.01 to 0.99, ``proportion`` from 0.02 to
    0.999 and ``concentration`` from 0.3 to 500: the tail means within 1e-4 in float32
    and 1e-9 in float64; the excess at those quantiles within 1e-9 in float64, and in
    float32 within the error of the incomplete beta function, which a threshold far
    beyond the mean of a concentrated beta amplifies (1.3e-3 at ``concentration = 500``,
    level 0.99).

    References
    ----------
    .. [1] Ferrari, S. and Cribari-Neto, F. (2004). Beta regression for modelling rates
       and proportions. *Journal of Applied Statistics* 31(7), 799-815.
       :doi:`10.1080/0266476042000214501`
    .. [2] Press, W. H., Teukolsky, S. A., Vetterling, W. T. and Flannery, B. P. (2007).
       *Numerical Recipes: The Art of Scientific Computing*, 3rd ed., section 6.4.
       Cambridge University Press. ISBN 978-0-521-88068-8.
    .. [3] Jordan, A., Krüger, F. and Lerch, S. (2019). Evaluating probabilistic
       forecasts with scoringRules. *Journal of Statistical Software* 90(12).
       :doi:`10.18637/jss.v090.i12`

    Examples
    --------
    >>> import torch
    >>> import kleros
    >>> head = kleros.layers.IndependentBeta(event_shape=1)
    >>> proj = torch.nn.Linear(4, head.input_size)
    >>> head.init_bias_(proj, zero_weight=True, proportion=0.3, concentration=20.0)
    >>> # raw is unconstrained; the head keeps proportion in (0, 1) and concentration > 0
    >>> params = head(proj(torch.randn(2, 4)))
    >>> head.mean(params).detach()
    tensor([[0.3000],
            [0.3000]])
    """

    has_kl = True
    has_entropy = True
    has_cvar = True

    has_rsample = True
    has_crps = True

    def __init__(
        self,
        *,
        event_shape: int | Sequence[int] = (),
        min_positive: float = 1e-6,
    ) -> None:
        super().__init__(event_shape=event_shape, min_positive=min_positive)

    def param_specs(self) -> dict[str, ParamSpec]:
        """Declare ``proportion`` and ``concentration``, both of shape ``event_shape``.

        Neither has a role, so the head owns no standardisation buffers: proportions
        already lie in ``(0, 1)``.

        Returns
        -------
        dict of str to ParamSpec
            The two distribution parameters, in raw-layout order.

        See Also
        --------
        DistributionHead.param_specs : The contract of this method.

        Examples
        --------
        >>> import kleros
        >>> kleros.layers.IndependentBeta().param_specs()["proportion"]
        ParamSpec(shape=(), constraint='unit_interval', role=None)
        """
        e = self.event_shape
        return {
            "proportion": ParamSpec(e, "unit_interval"),
            "concentration": ParamSpec(e, "positive_exp"),
        }

    @staticmethod
    def _shapes(p: Params) -> tuple[Tensor, Tensor]:
        mu, phi = p["proportion"], p["concentration"]
        return mu * phi, (1 - mu) * phi

    def _in_support(self, y: Tensor) -> Tensor:
        return (y > 0) & (y < 1)

    def _log_prob(self, p: Params, y: Tensor) -> Tensor:
        a, b = self._shapes(p)
        inside = self._in_support(y)
        y_safe = torch.where(inside, y, p["proportion"])
        y1 = 1 - y_safe
        lp = _math.log_beta_prefactor(a, b, y_safe, y1) - torch.log(y_safe) - torch.log(y1)
        return torch.where(inside, lp, torch.full_like(lp, -torch.inf))

    def _cdf(self, p: Params, y: Tensor) -> Tensor:
        a, b = self._shapes(p)
        x = y.clamp(0.0, 1.0)
        return _math.betainc(a, b, x, 1 - x)

    def _entropy(self, p: Params) -> Tensor:
        a, b = self._shapes(p)
        return dirichlet_entropy(torch.stack([a, b], -1), p["concentration"])

    def _crps(self, p: Params, y: Tensor) -> Tensor:
        return _beta_crps(p["proportion"], p["concentration"], y)

    def _mean(self, p: Params) -> Tensor:
        return p["proportion"]

    def _stddev(self, p: Params) -> Tensor:
        mu = p["proportion"]
        # Two square roots: mu (1 - mu) / (1 + phi) underflows float32 into subnormals for
        # large concentrations, which onnxruntime turns into NaN.
        return torch.sqrt(mu * (1 - mu)) * torch.rsqrt(1 + p["concentration"])

    def _expected_excess(self, p: Params, k: Tensor) -> Tensor:
        return beta_excess(*self._shapes(p), k)

    def _expected_deficit(self, p: Params, k: Tensor) -> Tensor:
        a, b = self._shapes(p)
        return beta_excess(b, a, 1 - k, k)

    def _tail_means(self, p: Params, levels: list[float], upper: bool) -> Tensor:
        # The upper mean adds positive terms (the default); the lower one may not.
        if upper:
            return super()._tail_means(p, levels, upper)
        mu = p["proportion"]
        lv = torch.zeros(len(levels), dtype=mu.dtype, device=mu.device)
        a, b = (t[..., None] + lv for t in self._shapes(p))
        return beta_lower_tail_means(a, b, levels, _math.normal_quantiles(levels, mu))

    def _quantile_at(self, p: Params, q: Tensor, z: Tensor | None = None) -> Tensor:
        """Solve the cdf in ``logit y`` at levels ``q`` that broadcast against ``p[..., None]``."""
        zero = torch.zeros_like(q)
        a, b = (t[..., None] + zero for t in self._shapes(p))  # the shape of the levels
        return beta_quantile(a, b, q + torch.zeros_like(a), z)[0]

    def _quantiles(self, p: Params, levels: list[float]) -> Tensor:
        ref = p["proportion"]
        q = torch.tensor(levels, dtype=ref.dtype, device=ref.device)
        return self._quantile_at(p, q, _math.normal_quantiles(levels, ref))

    def _safe_value(self, p: Params) -> Tensor:
        return p["proportion"]

    def _draw_noise(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        device: torch.device,
        generator: torch.Generator | None,
    ) -> Noise:
        return _math.open_uniform(shape, dtype, device, generator)

    def _transform_noise(self, p: Params, noise: Noise) -> Tensor:
        assert isinstance(noise, Tensor)
        return _math.levels_last(self._quantile_at, p, p["proportion"], noise)

    @staticmethod
    def _log_gamma(
        conc: Tensor, sample_shape: Sequence[int], generator: torch.Generator | None
    ) -> Tensor:
        """Draw ``log G(conc)`` as ``log G(conc + 1) + log(U) / conc`` (no underflow)."""
        shape = torch.Size(sample_shape)
        g = torch.distributions.Gamma(conc + 1, torch.ones_like(conc)).rsample(
            shape, generator=generator
        )
        u = _math.open_uniform(tuple(shape) + tuple(conc.shape), conc.dtype, conc.device, generator)
        return torch.log(g) + torch.log(u) / conc

    def _sample_direct(
        self, p: Params, sample_shape: Sequence[int], generator: torch.Generator | None
    ) -> Tensor | None:
        p, _ = self._check_params(p)
        a, b = self._shapes(p)
        diff = self._log_gamma(a, sample_shape, generator) - self._log_gamma(
            b, sample_shape, generator
        )
        return torch.sigmoid(diff)

    def _to_support(self, y: Tensor) -> Tensor:
        # (0, 1): draws that round to 0 or 1 stay inside.
        return _math.clamp_open_unit(y)

    def _to_torch(self, p: Params) -> torch.distributions.Distribution:
        a, b = self._shapes(p)
        return torch.distributions.Beta(a, b)

    def _kl(self, p: Params, q: Params) -> Tensor:
        # The Dirichlet divergence of (a, b): sum_i B(b_i, a_i) - B(b_0, a_0), with B the
        # centred Bregman divergence of lgamma.
        a1, b1 = self._shapes(p)
        a2, b2 = self._shapes(q)
        return (
            _math.lgamma_bregman(a2, a1)
            + _math.lgamma_bregman(b2, b1)
            - _math.lgamma_bregman(q["concentration"], p["concentration"])
        )
