"""Draft design 0026: centred closed-form CRPS of the Laplace and log-normal mixtures.

Research prototype, not library code. The forms take the distribution parameters of
``IndependentMixtureLaplace`` / ``IndependentMixtureLogNormal`` (``logits``, ``loc``,
``scale``, each of shape ``(..., K)``) and ``y`` of shape ``(...)``.

    CRPS = sum_i w_i E|X_i - y| - 1/2 sum_ij w_i w_j E|X_i - X_j|,   w = softmax(logits)

as ``IndependentMixtureNormal._crps``. Run:

    python proto.py [R] [P] [G] [C] [K1]

Without arguments every part runs (about 5 minutes on an idle machine); the output of
the run quoted in NOTES.md is in ``output.txt``.

Two forms per family. A ("centred"): the sum above, each expectation centred. B
("grouped (option B)"): ``1/2 sum_ij w_i w_j B_ij`` with every pair term non-negative and
formed without terms of the size of the locations, plus a form for targets far outside
the mixture. "naive": the uncentred expressions, for comparison.
"""

import math
import statistics
import sys
import time
import warnings

import mpmath as mp
import torch
from torch import Tensor

import kleros
from kleros import _math
from kleros.layers.heads import _bounds

F64, F32 = torch.float64, torch.float32
SQRT_2 = math.sqrt(2.0)

# ====================================================================== centred forms

_PSI_TERMS = 12  # psi(u) = sum_k (-u)^k / (k + 1)!, truncation below 0.1^13 / 14! = 1e-24
_PSI_SWITCH = 0.1


def one_minus_exp(x: Tensor) -> Tensor:
    """``1 - exp(-x)`` for ``x >= 0`` with an exact gradient ``exp(-x)`` everywhere.

    ``-expm1(-x)`` below 1. Above, ``1 - exp(-x)``: torch differentiates ``expm1`` as
    ``expm1(x) + 1``, which is 0 once ``expm1(-x)`` rounds to -1 (``x > 37`` in float64).
    """
    small = x < 1
    xs = torch.where(small, x, torch.zeros_like(x))
    xl = torch.where(small, torch.ones_like(x), x)
    return torch.where(small, -torch.expm1(-xs), 1 - torch.exp(-xl))


def psi(u: Tensor) -> Tensor:
    """Return ``(1 - exp(-u)) / u`` for ``u >= 0``: 1 at 0, decreasing, ``~1/u`` at infinity.

    The series below ``u = 0.1``, where the quotient's gradient cancels; ``-expm1(-u) / u``
    above. Each branch gets a harmless argument in the other's region.
    """
    small = u < _PSI_SWITCH
    us = torch.where(small, u, torch.zeros_like(u))
    ul = torch.where(small, torch.ones_like(u), u)
    # 1 - u/2 (1 - u/3 (1 - u/4 (...))): Horner in the ratio of successive coefficients.
    series = torch.ones_like(u)
    for k in range(_PSI_TERMS, 0, -1):
        series = 1 - us / (k + 1) * series
    return torch.where(small, series, one_minus_exp(ul) / ul)


def laplace_abs(y: Tensor, loc: Tensor, scale: Tensor) -> Tensor:
    """``E|X - y|`` for ``X ~ Laplace(loc, scale)``: ``d + scale exp(-d / scale)``, ``d = |y - loc|``.

    Both terms are non-negative.
    """
    d = (y - loc).abs()
    return d + scale * torch.exp(-d / scale)


def laplace_pair_excess(a: Tensor, bi: Tensor, bj: Tensor) -> Tensor:
    """``E|X_i - X_j| - a`` for independent Laplace components, ``a = |loc_i - loc_j|``.

    With ``b1 = max``, ``b2 = min`` of the scales, ``r = b2 / b1``, ``u = a (b1 - b2) / (b1 b2)``:

        exp(-a / b1) * (b1 (1 + r + r^2) / (1 + r) + a r^2 psi(u) / (1 + r))

    a sum of non-negative terms; at ``b1 = b2`` it is ``exp(-a/b) (3b/2 + a/2)`` without a
    division by ``b1 - b2``.
    """
    b1 = torch.maximum(bi, bj)
    b2 = torch.minimum(bi, bj)
    r = b2 / b1
    u = (a / b2) * ((b1 - b2) / b1)
    return torch.exp(-a / b1) * (b1 * (1 + r + r * r) + a * r * r * psi(u)) / (1 + r)


def laplace_mixture_crps(logits: Tensor, loc: Tensor, scale: Tensor, y: Tensor) -> Tensor:
    """Centred CRPS of a Laplace mixture: the model of ``IndependentMixtureNormal``."""
    w = torch.softmax(logits, -1)
    first = (w * laplace_abs(y[..., None], loc, scale)).sum(-1)
    a = (loc[..., :, None] - loc[..., None, :]).abs()
    pair = a + laplace_pair_excess(a, scale[..., :, None], scale[..., None, :])
    pairs = (w[..., :, None] * w[..., None, :] * pair).sum((-2, -1))
    return (first - 0.5 * pairs).clamp(min=0)


def laplace_mixture_crps_grouped(
    logits: Tensor, loc: Tensor, scale: Tensor, y: Tensor
) -> Tensor:
    """Option B: the same score as a sum of non-negative pair terms (see NOTES.md).

    ``CRPS = 1/2 sum_ij w_i w_j B_ij`` with ``B_ij = E|X_i - y| + E|X_j - y| - E|X_i - X_j|``,
    which is ``2 E[(min(X_i, X_j) - y)_+ + (y - max(X_i, X_j))_+] >= 0``. With ``1`` the
    component of the larger scale and ``2`` the other, ``g_k = b_k exp(-d_k / b_k)``:

        B_ij = 2 max(0, min(loc) - y, y - max(loc))                    (exact, differences)
             + g_2 + b_1 (exp(-d_1/b_1) - exp(-a/b_1))                 (expm1 when close,
                                                    a - d_1 = sign(l_1 - l_2)(y - l_2) if exact)
             - exp(-a/b_1) r^2 (b_1 + a psi(u)) / (1 + r)

    No term of the size of the locations or of the distance between components remains.
    """
    w = torch.softmax(logits, -1)
    li, lj = loc[..., :, None], loc[..., None, :]
    bi, bj = scale[..., :, None], scale[..., None, :]
    yy = y[..., None, None]
    # Kinks (y at a location, equal locations): every piece takes the mean of its one-sided
    # derivatives (abs, and maximum, which splits ties evenly; not clamp), so that their
    # sum is the derivative of the smooth B_ij.
    inner = torch.maximum(torch.minimum(li, lj) - yy, yy - torch.maximum(li, lj))
    outside = torch.maximum(inner, torch.zeros_like(inner))
    d = (y[..., None] - loc).abs()
    di, dj = d[..., :, None], d[..., None, :]
    first = bi >= bj
    b1, b2 = torch.where(first, bi, bj), torch.where(first, bj, bi)
    d1, d2 = torch.where(first, di, dj), torch.where(first, dj, di)
    l1, l2 = torch.where(first, li, lj), torch.where(first, lj, li)
    a = (li - lj).abs()
    r = b2 / b1
    u = (a / b2) * ((b1 - b2) / b1)
    # a - d1 = |l1 - l2| - |y - l1|, in [-d2, d2] by the triangle inequality. With y and l2
    # on the same side of l1 it is sign(l1 - l2) (y - l2): one rounding, no difference of
    # two distances of the size of a.
    # Strict: at y = l1 or l1 = l2 the general branch, whose abs takes the mean derivative.
    same = (l1 - l2) * (l1 - yy) > 0
    a_minus_d1 = torch.where(same, torch.sign(l1 - l2) * (yy - l2), a - d1)
    t = a_minus_d1 / b1
    close = t.abs() < 1
    tc = torch.where(close, t, torch.zeros_like(t))
    gap1 = torch.where(
        close, torch.exp(-a / b1) * torch.expm1(tc), torch.exp(-d1 / b1) - torch.exp(-a / b1)
    )
    rest = (
        b2 * torch.exp(-d2 / b2)
        + b1 * gap1
        - torch.exp(-a / b1) * r * r * (b1 + a * psi(u)) / (1 + r)
    )
    b = 2 * outside + rest
    grouped = 0.5 * (w[..., :, None] * w[..., None, :] * b).sum((-2, -1))
    gini = (w[..., :, None] * w[..., None, :] * (a + laplace_pair_excess(a, bi, bj))).sum((-2, -1))
    g = scale * torch.exp(-d / scale)
    # 2 E(X - y)_+ = E|X - y| - (y - loc) and its mirror; abs, not relu, at y = loc (the mean
    # of the one-sided derivatives, as everywhere else).
    plus2 = d + g - (y[..., None] - loc)
    minus2 = d + g + (y[..., None] - loc)
    out = _far_target(y, (w * loc).sum(-1), gini, (w * plus2).sum(-1), (w * minus2).sum(-1), grouped)
    return out.clamp(min=0)


def _far_target(y: Tensor, mean: Tensor, gini: Tensor, plus2: Tensor, minus2: Tensor,
                grouped: Tensor) -> Tensor:
    """The score of a target beyond the mixture, with ``y`` outside the weighted sums.

    ``E|X - y| = (y - E X) + 2 E(X - y)_+``, so ``CRPS = (y - mean) - gini/2 + 2 E(X - y)_+``
    (and its mirror below), with ``y`` outside the weighted sums. In the pair sum the
    derivative in the logits is a difference of terms of the size of ``|y - loc|``, which
    loses the digits of that gradient for far targets (relative ``eps |y - loc| / spread``).
    Taken where ``|y - mean| > gini`` (= ``E|X - X'|``: the score is then above
    ``|y - mean| / 2``) and ``|y - mean| > (|y| + |mean|) / 8`` (the rounding of
    ``y - mean`` is then below ``16 eps`` of the score); elsewhere the pair sum.
    """
    above = (y - mean) - 0.5 * gini + plus2
    below = (mean - y) - 0.5 * gini + minus2
    gap = torch.maximum(gini, (y.abs() + mean.abs()) / 8)
    return torch.where(y - mean > gap, above, torch.where(mean - y > gap, below, grouped))


# Normal masses over a width below QUAD_WIDTH: 5-point Gauss-Legendre in GL_PIECES pieces,
# a Python choice on the dtype. Measured (mass_float32.py), centre in [-3, 0], width 0.5 to 2:
# 5 pieces 4.9e-14 in float64, 3 pieces 5.0e-7 in float32, where _bounds.mass (ndtr) has
# 1.8e-6 in float32. One piece over a half-width of 0.25 has up to 3e-9 at 6 standard
# deviations (gl_accuracy.py).
GL_PIECES = {torch.float64: 5, torch.float32: 3}
QUAD_WIDTH = 2.0


def _around(f, mid: Tensor, half: Tensor) -> Tensor:
    """Integral of ``f`` over ``[mid - half, mid + half]`` in ``GL_PIECES`` pieces."""
    pieces = GL_PIECES.get(mid.dtype, 5)
    total = torch.zeros_like(mid)
    for k in range(pieces):
        offset = (2 * k + 1 - pieces) / pieces
        total = total + _bounds.integrate_around(f, mid + half * offset, half / pieces)
    return total


def lognormal_pair_abs(lm_i: Tensor, lm_j: Tensor, diff: Tensor, tau: Tensor) -> Tensor:
    """``E|X - Y|`` for independent ``X = exp(N(.))``, ``Y = exp(N(.))``, from log-means.

    ``lm_i, lm_j``: the logs of the two means (``loc + scale^2 / 2``); ``diff``:
    ``lm_i - lm_j``, formed by the caller from differences; ``tau``: the standard deviation
    of ``log X - log Y`` (``hypot`` of the two scales; the scale alone when ``Y = y`` is a
    point). With ``D = |diff|``, ``M_a = exp(max lm)``, ``M_b = exp(min lm)``:

        E|X - Y| = 2 M_b P(|Z + D/tau| < tau/2) + M_a (1 - exp(-D)) erf((tau/2 + D/tau)/sqrt 2)

    Both terms are non-negative. The probability is the normal mass over an interval of
    known width ``tau``: Gauss-Legendre around its midpoint below ``tau = 2``
    (``_around``, 5 pieces in float64, 3 in float32; relative accuracy for tiny widths),
    ``_bounds.mass``
    (``ndtr`` with a relative-accuracy lower tail) above.
    """
    d = diff.abs()
    lm_b = torch.minimum(lm_i, lm_j)
    lm_a = torch.maximum(lm_i, lm_j)
    c = -d / tau
    h = 0.5 * tau
    narrow = tau < QUAD_WIDTH
    hn = torch.where(narrow, h, torch.zeros_like(h))
    hw = torch.where(narrow, torch.ones_like(h), h)
    prob = torch.where(
        narrow,
        _around(_bounds.pdf, c, hn),
        _bounds.mass(c - hw, c + hw),
    )
    # erf((tau/2 + D/tau) / sqrt 2) >= erf(tau / (2 sqrt 2)) > 0; torch.erf's absolute error
    # is harmless here: the term is at most D (tau/2 + D/tau) M_a, much below the first
    # term ~ tau M_b whenever erf is small.
    return 2 * torch.exp(lm_b) * prob + torch.exp(lm_a) * one_minus_exp(d) * torch.erf(
        (h + d / tau) / SQRT_2
    )


def lognormal_abs(y: Tensor, loc: Tensor, scale: Tensor) -> Tensor:
    """``E|X - y|`` for ``X ~ LogNormal(loc, scale)``; ``M - y`` for ``y <= 0``."""
    positive = y > 0
    log_y = torch.log(torch.where(positive, y, torch.ones_like(y)))
    lm = loc + 0.5 * scale * scale
    inside = lognormal_pair_abs(lm, log_y, (loc - log_y) + 0.5 * scale * scale, scale)
    return torch.where(positive, inside, torch.exp(lm) - y)


def lognormal_mixture_crps(logits: Tensor, loc: Tensor, scale: Tensor, y: Tensor) -> Tensor:
    """Centred CRPS of a log-normal mixture, the model of ``IndependentMixtureNormal``."""
    w = torch.softmax(logits, -1)
    first = (w * lognormal_abs(y[..., None], loc, scale)).sum(-1)
    li, lj = loc[..., :, None], loc[..., None, :]
    si, sj = scale[..., :, None], scale[..., None, :]
    lm = loc + 0.5 * scale * scale
    diff = (li - lj) + 0.5 * (si - sj) * (si + sj)
    pair = lognormal_pair_abs(lm[..., :, None], lm[..., None, :], diff, torch.hypot(si, sj))
    pairs = (w[..., :, None] * w[..., None, :] * pair).sum((-2, -1))
    return (first - 0.5 * pairs).clamp(min=0)


# Components with a scale below it are "narrow" (the switch of IndependentLogNormal._crps).
LN_NARROW = 1.0
# A mixed pair (narrow i, wide j) takes the mixed form while log M_i - log y is below it,
# the min form above.
LN_MIX_SWITCH = 0.5


def _signed_mass(a: Tensor, delta: Tensor) -> Tensor:
    """``Phi(a + delta) - Phi(a)`` for an interval of known signed width ``delta``.

    Gauss-Legendre around the midpoint below ``|delta| = 2`` (relative accuracy for
    tiny widths); otherwise the difference of ``ndtr`` on the side of the lower tail.
    """
    narrow = delta.abs() < QUAD_WIDTH
    dn = torch.where(narrow, delta, torch.zeros_like(delta))
    quad = _around(_bounds.pdf, a + dn / 2, dn / 2)
    b = a + delta
    upper = torch.minimum(a, b) > 0
    wide = torch.where(
        upper, _math.ndtr(-a) - _math.ndtr(-b), _math.ndtr(b) - _math.ndtr(a)
    )
    return torch.where(narrow, quad, wide)


def _tilted_mass(log_m: Tensor, a: Tensor, delta: Tensor) -> Tensor:
    """``exp(log_m) (Phi(a + delta) - Phi(a))`` in log space (no overflow of ``exp(log_m)``)."""
    narrow = delta.abs() < QUAD_WIDTH
    dn = torch.where(narrow, delta, torch.zeros_like(delta))
    quad = _around(lambda x: torch.exp(log_m + _math.normal_log_pdf(x)), a + dn / 2, dn / 2)
    dw = torch.where(narrow, torch.ones_like(delta), delta)
    lo, hi = torch.minimum(a, a + dw), torch.maximum(a, a + dw)
    wide = torch.sign(dw) * torch.exp(log_m + _bounds.log_mass(lo, hi))
    return torch.where(narrow, quad, wide)


def _log_min_pair(lm_i: Tensor, lm_j: Tensor, diff: Tensor, tau: Tensor) -> Tensor:
    """``E min(X_i, X_j) = M_i Phi(-v_i) + M_j Phi(-v_j)``, ``v = +-diff/tau + tau/2``."""
    v_i = diff / tau + tau / 2
    v_j = -diff / tau + tau / 2
    return torch.exp(lm_i + _math.log_ndtr(-v_i)) + torch.exp(lm_j + _math.log_ndtr(-v_j))


def lognormal_mixture_crps_grouped(
    logits: Tensor, loc: Tensor, scale: Tensor, y: Tensor
) -> Tensor:
    """Option B: ``1/2 sum_ij w_i w_j B_ij``, each pair in the form centred for its scales.

    ``B_ij = E|X_i - y| + E|X_j - y| - E|X_i - X_j|`` (>= 0). Narrow pair (both scales
    below 1): that sum, each term centred. Wide pair: ``2 (y - m_i - m_j + m_ij)`` with
    ``m_i = E min(X_i, y)``, ``m_ij = E min(X_i, X_j)``, products in log space (the
    generalisation of the wide form of ``IndependentLogNormal``). Mixed pair (``i``
    narrow, ``j`` wide):

        B_ij = E|X_i - y| + (y - M_i) erf(w_j / sqrt 2) + 2 M_i (Phi(w_j) - Phi(v_i))
               + 2 M_j (Phi(v_i - tau) - Phi(w_j - s_j))

    with both differences of cdfs over widths formed from differences of parameters,
    while ``log M_i - log y < 0.5``; above, the min form. ``y <= 0``: ``B_ij = 2 (m_ij - y)``.
    """
    w = torch.softmax(logits, -1)
    positive = y > 0
    log_y = torch.log(torch.where(positive, y, torch.ones_like(y)))[..., None, None]
    yy = y[..., None, None]
    lm = loc + 0.5 * scale * scale
    li, lj = loc[..., :, None], loc[..., None, :]
    si, sj = scale[..., :, None], scale[..., None, :]
    lmi, lmj = lm[..., :, None], lm[..., None, :]
    tau = torch.hypot(si, sj)
    diff = (li - lj) + 0.5 * (si - sj) * (si + sj)
    e_y = lognormal_abs(y[..., None], loc, scale)  # [..., K]
    e_pair = lognormal_pair_abs(lmi, lmj, diff, tau)
    b_abs = e_y[..., :, None] + e_y[..., None, :] - e_pair
    # Wide: E min(X, y) = y Phi(-w) + M Phi(w - s).
    wz = (log_y[..., 0] - loc) / scale  # [..., K]
    ys = torch.where(positive, y, torch.ones_like(y))[..., None]
    m_y = torch.exp(torch.log(ys) + _math.log_ndtr(-wz)) + torch.exp(lm + _math.log_ndtr(wz - scale))
    m_pair = _log_min_pair(lmi, lmj, diff, tau)
    b_min = 2 * (yy - m_y[..., :, None] - m_y[..., None, :] + m_pair)
    # Mixed, i narrow and j wide.
    wj = (log_y - lj) / sj
    vi = diff / tau + tau / 2
    lyi = log_y - li  # log y - mu_i
    delta1 = lyi / sj + si * si * ((li - lj) / (tau + sj) - sj) / (sj * tau)
    delta2 = -delta1 - si * si / (tau + sj)
    t = lmi - log_y
    close = t.abs() < 1
    y_minus_m = torch.where(
        close, -yy * torch.expm1(torch.where(close, t, torch.zeros_like(t))), yy - torch.exp(lmi)
    )
    b_mix = (
        e_y[..., :, None]
        + y_minus_m * torch.erf(wj / SQRT_2)
        + 2 * torch.exp(lmi) * _signed_mass(vi, delta1)
        + 2 * _tilted_mass(lmj, wj - sj, delta2)
    )
    # The mixed form has terms of the size of M_i: centred while the narrow component is
    # not far above y. Beyond, the min form is (its terms are of the size of y and M_j).
    b_mix = torch.where(t < LN_MIX_SWITCH, b_mix, b_min)
    ni, nj = si < LN_NARROW, sj < LN_NARROW
    b = torch.where(
        ni & nj,
        b_abs,
        torch.where(
            ~ni & ~nj,
            b_min,
            torch.where(ni, b_mix, b_mix.transpose(-1, -2)),
        ),
    )
    b = torch.where(positive[..., None, None], b, 2 * (m_pair - yy))
    grouped = 0.5 * (w[..., :, None] * w[..., None, :] * b).sum((-2, -1))
    gini = (w[..., :, None] * w[..., None, :] * e_pair).sum((-2, -1))
    pos = positive[..., None]
    ly = torch.log(ys)
    # 2 E(X - y)_+ = 2 (M Phi(s - w) - y Phi(-w)); 2 E(y - X)_+ = 2 (y Phi(w) - M Phi(w - s)),
    # 0 for y <= 0. Both cancel in the far tails, where they are negligible.
    plus2 = 2 * (torch.exp(lm + _math.log_ndtr(scale - wz)) - torch.exp(ly + _math.log_ndtr(-wz)))
    plus2 = torch.where(pos, plus2, 2 * (torch.exp(lm) - y[..., None]))
    minus2 = 2 * (torch.exp(ly + _math.log_ndtr(wz)) - torch.exp(lm + _math.log_ndtr(wz - scale)))
    minus2 = torch.where(pos, minus2, torch.zeros_like(minus2))
    out = _far_target(
        y, (w * torch.exp(lm)).sum(-1), gini, (w * plus2).sum(-1), (w * minus2).sum(-1), grouped
    )
    return out.clamp(min=0)


# ====================================================================== naive forms


def laplace_mixture_naive(logits: Tensor, loc: Tensor, scale: Tensor, y: Tensor) -> Tensor:
    """The pair term as the divided difference it is derived from (no centring).

    ``E|X_i - X_j| = a + (b_i^3 e^{-a/b_i} - b_j^3 e^{-a/b_j}) / (b_i^2 - b_j^2)``, with the
    equal-scale limit ``a + e^{-a/b} (3b/2 + a/2)`` where the scales are equal as floats.
    """
    w = torch.softmax(logits, -1)
    first = (w * laplace_abs(y[..., None], loc, scale)).sum(-1)
    a = (loc[..., :, None] - loc[..., None, :]).abs()
    bi, bj = scale[..., :, None], scale[..., None, :]
    equal = bi == bj
    den = torch.where(equal, torch.ones_like(bi), bi * bi - bj * bj)
    dd = (bi**3 * torch.exp(-a / bi) - bj**3 * torch.exp(-a / bj)) / den
    lim = torch.exp(-a / bi) * (1.5 * bi + 0.5 * a)
    pair = a + torch.where(equal, lim, dd)
    pairs = (w[..., :, None] * w[..., None, :] * pair).sum((-2, -1))
    return first - 0.5 * pairs


def lognormal_mixture_naive(logits: Tensor, loc: Tensor, scale: Tensor, y: Tensor) -> Tensor:
    """Uncentred: ``E|X - y| = y erf(w/sqrt 2) + M erf((s - w)/sqrt 2)`` (the published
    single-component form plus ``M erf(s/2)``) and
    ``E|X_i - X_j| = M_i erf(w_i/sqrt 2) + M_j erf(w_j/sqrt 2)``,
    ``w_i = (loc_i - loc_j + s_i^2) / tau``.
    """
    w = torch.softmax(logits, -1)
    lm = loc + 0.5 * scale * scale
    m = torch.exp(lm)
    yy = y[..., None]
    z = (torch.log(yy) - loc) / scale
    first = (w * (yy * torch.erf(z / SQRT_2) + m * torch.erf((scale - z) / SQRT_2))).sum(-1)
    li, lj = loc[..., :, None], loc[..., None, :]
    si, sj = scale[..., :, None], scale[..., None, :]
    tau = torch.hypot(si, sj)
    wi = (li - lj + si * si) / tau
    wj = (lj - li + sj * sj) / tau
    pair = m[..., :, None] * torch.erf(wi / SQRT_2) + m[..., None, :] * torch.erf(wj / SQRT_2)
    pairs = (w[..., :, None] * w[..., None, :] * pair).sum((-2, -1))
    return first - 0.5 * pairs


FORMS = {
    "laplace": {
        "centred": laplace_mixture_crps,
        "grouped (option B)": laplace_mixture_crps_grouped,
        "naive": laplace_mixture_naive,
    },
    "lognormal": {
        "centred": lognormal_mixture_crps,
        "grouped (option B)": lognormal_mixture_crps_grouped,
        "naive": lognormal_mixture_naive,
    },
}
HEAD = {"laplace": "IndependentMixtureLaplace", "lognormal": "IndependentMixtureLogNormal"}

# ====================================================================== mpmath reference

mp.mp.dps = 30


def _weights(logits: list[float]) -> list[mp.mpf]:
    e = [mp.e ** mp.mpf(v) for v in logits]
    s = sum(e)
    return [v / s for v in e]


def mp_crps(family: str, logits, loc, scale, y: float) -> mp.mpf:
    """Quadrature of ``int (F(x) - 1{x >= y})^2 dx``, the cdf and survival function in mpmath."""
    w = _weights(logits)
    loc = [mp.mpf(v) for v in loc]
    scale = [mp.mpf(v) for v in scale]
    y = mp.mpf(y)
    offsets = [0, 0.3, 1, 3, 10, 30, 100]
    if family == "laplace":

        def cdf(x):
            return sum(
                wk * (mp.e ** ((x - m) / b) / 2 if x < m else 1 - mp.e ** (-(x - m) / b) / 2)
                for wk, m, b in zip(w, loc, scale)
            )

        def sf(x):
            return sum(
                wk * (1 - mp.e ** ((x - m) / b) / 2 if x < m else mp.e ** (-(x - m) / b) / 2)
                for wk, m, b in zip(w, loc, scale)
            )

        pts = {y}
        for m, b in zip(loc, scale):
            pts |= {m + sgn * o * b for o in offsets for sgn in (-1, 1)}
        pts = sorted(pts)
        below = [p for p in pts if p <= y]
        above = [p for p in pts if p >= y]
        lo = mp.quad(lambda x: cdf(x) ** 2, [-mp.inf] + below)
        hi = mp.quad(lambda x: sf(x) ** 2, above + [mp.inf])
        return lo + hi
    # log-normal: integrate in t = log x, dx = e^t dt

    def cdf(t):
        return sum(wk * mp.ncdf((t - m) / s) for wk, m, s in zip(w, loc, scale))

    def sf(t):
        return sum(wk * mp.ncdf(-(t - m) / s) for wk, m, s in zip(w, loc, scale))

    pts = set()
    for m, s in zip(loc, scale):
        pts |= {m + sgn * o * s for o in offsets + [8, 40] for sgn in (-1, 1)}
    if y > 0:
        ty = mp.log(y)
        pts.add(ty)
        pts = sorted(pts)
        below = [p for p in pts if p <= ty]
        above = [p for p in pts if p >= ty]
        lo = mp.quad(lambda t: cdf(t) ** 2 * mp.e**t, [-mp.inf] + below)
        hi = mp.quad(lambda t: sf(t) ** 2 * mp.e**t, above + [mp.inf])
        return lo + hi
    pts = sorted(pts)
    return -y + mp.quad(lambda t: sf(t) ** 2 * mp.e**t, [-mp.inf] + pts + [mp.inf])


# ====================================================================== regimes

N = 20000
K = 3


def _gen(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def _targets_at(loc, scale, g, kinds=("mode", "body", "10", "-10", "1000", "-1000")):
    """A target per row at a random component, at its mode, in its body, or t spreads away."""
    n = loc.shape[0]
    k = torch.randint(0, loc.shape[-1], (n,), generator=g)
    m = loc.gather(-1, k[:, None])[:, 0]
    s = scale.gather(-1, k[:, None])[:, 0]
    kind = torch.randint(0, len(kinds), (n,), generator=g)
    t = torch.zeros(n, dtype=F64)
    for i, name in enumerate(kinds):
        sel = kind == i
        if name == "mode":
            continue
        if name == "body":
            t[sel] = torch.randn(int(sel.sum()), dtype=F64, generator=g)
        else:
            t[sel] = float(name) * (1 + 0.1 * torch.rand(int(sel.sum()), dtype=F64, generator=g))
    return m, s, t


def head_regime(family: str, spread: float, seed: int):
    """Raw values of scale ``spread`` through the head, targets drawn from it (0011 A2)."""
    head = getattr(kleros.layers, HEAD[family])(num_components=K).double()
    g = _gen(seed)
    raw = spread * torch.randn(N, head.input_size, dtype=F64, generator=g)
    p = head(raw)
    y = head.sample(p, generator=g)
    return p["logits"], p["loc"], p["scale"], y


def laplace_regimes():
    """Laplace mixtures that stress the pair term and the outer sum. Location units."""
    out = {}
    for s in (1, 10, 30):
        out[f"head, raw scale {s}"] = head_regime("laplace", float(s), 10 + s)
    g = _gen(1)
    c = 10 * torch.randn(N, 1, dtype=F64, generator=g)
    b = 10 ** (4 * torch.rand(N, 1, dtype=F64, generator=g) - 3)
    logits = torch.randn(N, K, dtype=F64, generator=g)
    # Nearly coinciding components: locations 1e-3 scale apart, scales 1e-3 apart.
    loc = c + 1e-3 * b * torch.randn(N, K, dtype=F64, generator=g)
    scale = b * (1 + 1e-3 * torch.randn(N, K, dtype=F64, generator=g))
    m, s, t = _targets_at(loc, scale, g)
    out["coinciding (1e-3)"] = (logits, loc, scale, m + s * t)
    loc = c + 1e-6 * b * torch.randn(N, K, dtype=F64, generator=g)
    scale = b * (1 + 1e-6 * torch.randn(N, K, dtype=F64, generator=g))
    m, s, t = _targets_at(loc, scale, g)
    out["coinciding (1e-6)"] = (logits, loc, scale, m + s * t)
    # Identical components, as at initialisation (raw = 0): ties in max/min.
    loc = c.expand(N, K).clone()
    scale = b.expand(N, K).clone()
    m, s, t = _targets_at(loc, scale, g)
    out["identical components"] = (torch.zeros_like(logits), loc, scale, m + s * t)
    # Far apart: 1e3 scales between neighbours.
    loc = c + 1e3 * b * torch.arange(K, dtype=F64)
    scale = b * (0.5 + torch.rand(N, K, dtype=F64, generator=g))
    m, s, t = _targets_at(loc, scale, g)
    out["far apart (1e3 scales)"] = (logits, loc, scale, m + s * t)
    # Scales 1e-3, 1, 1e3 times b (ratio 1e6), locations within the smallest scale.
    scale = b * torch.tensor([1e-3, 1.0, 1e3], dtype=F64)
    loc = c + 1e-3 * b * torch.randn(N, K, dtype=F64, generator=g)
    m, s, t = _targets_at(loc, scale, g)
    out["scales 1e-3:1:1e3, together"] = (logits, loc, scale, m + s * t)
    # The same scales, locations a few of the middle scale apart.
    loc = c + b * torch.randn(N, K, dtype=F64, generator=g)
    m, s, t = _targets_at(loc, scale, g)
    out["scales 1e-3:1:1e3, apart"] = (logits, loc, scale, m + s * t)
    # A large location (0011 A4): 250000 with scales 0.5.
    loc = 250000 + 0.5 * torch.randn(N, K, dtype=F64, generator=g)
    scale = 0.5 * torch.exp(0.5 * torch.randn(N, K, dtype=F64, generator=g))
    m, s, t = _targets_at(loc, scale, g)
    out["location 250000, scale 0.5"] = (logits, loc, scale, m + s * t)
    # A component of small weight (e^-6 / sum) 1e3 scales away: the outer cancellation.
    loc = c + b * torch.tensor([0.0, 0.5, 1000.0], dtype=F64)
    scale = b.expand(N, K).clone()
    lg = torch.tensor([0.0, 0.0, -6.0], dtype=F64).expand(N, K).clone()
    m, s, t = _targets_at(loc[:, :2], scale[:, :2], g, kinds=("mode", "body"))
    out["weight 1e-3 at 1e3 scales"] = (lg, loc, scale, m + s * t)
    return out


def _exp_target(log_y: Tensor) -> Tensor:
    """``exp`` of a log target, kept inside float32 (|log y| <= 80)."""
    return torch.exp(log_y.clamp(-80, 80))


def lognormal_regimes():
    """Log-normal mixtures. loc near 0 for the narrow cases, so that log y is as accurate
    as y and the error is the formula's (0011 A3); one case with loc ~ N(0, 3^2) shows
    the conditioning floor that log_prob shares."""
    out = {}
    for s in (1, 10, 30):
        out[f"head, raw scale {s}"] = head_regime("lognormal", float(s), 20 + s)
    g = _gen(2)
    logits = torch.randn(N, K, dtype=F64, generator=g)
    for width in (1e-2, 1e-4, 1e-6):
        scale = width * (0.5 + torch.rand(N, K, dtype=F64, generator=g))
        loc = width * torch.randn(N, K, dtype=F64, generator=g)
        m, s, t = _targets_at(loc, scale, g)
        out[f"narrow {width:g}, loc ~ spread"] = (logits, loc, scale, _exp_target(m + s * t))
    width = 1e-4
    c = 3 * torch.randn(N, 1, dtype=F64, generator=g)
    scale = width * (0.5 + torch.rand(N, K, dtype=F64, generator=g))
    loc = c + width * torch.randn(N, K, dtype=F64, generator=g)
    m, s, t = _targets_at(loc, scale, g)
    out["narrow 1e-4, loc ~ N(0, 9)"] = (logits, loc, scale, _exp_target(m + s * t))
    # Coinciding components (1e-3 of the spread apart), spread 1e-2 and 1.
    for width in (1e-2, 1.0):
        sb = width * (0.5 + torch.rand(N, 1, dtype=F64, generator=g))
        scale = sb * (1 + 1e-3 * torch.randn(N, K, dtype=F64, generator=g))
        loc = 1e-3 * sb * torch.randn(N, K, dtype=F64, generator=g)
        m, s, t = _targets_at(loc, scale, g)
        out[f"coinciding, spread {width:g}"] = (logits, loc, scale, _exp_target(m + s * t))
    # Identical components (ties), spread 0.1.
    sb = 0.1 * (0.5 + torch.rand(N, 1, dtype=F64, generator=g))
    scale = sb.expand(N, K).clone()
    loc = torch.zeros(N, K, dtype=F64)
    m, s, t = _targets_at(loc, scale, g)
    out["identical components"] = (torch.zeros_like(logits), loc, scale, _exp_target(m + s * t))
    # Far apart: 1e3 spreads (spread 1e-3, log-locations 0, 1, 2) and wide (spread 0.5, 0/5/10).
    scale = 1e-3 * (0.5 + torch.rand(N, K, dtype=F64, generator=g))
    loc = torch.tensor([0.0, 1.0, 2.0], dtype=F64).expand(N, K).clone()
    m, s, t = _targets_at(loc, scale, g)
    out["far apart, 1e3 spreads"] = (logits, loc, scale, _exp_target(m + s * t))
    scale = 0.5 * (0.5 + torch.rand(N, K, dtype=F64, generator=g))
    loc = torch.tensor([0.0, 5.0, 10.0], dtype=F64).expand(N, K).clone()
    m, s, t = _targets_at(loc, scale, g, kinds=("mode", "body", "10", "-10"))
    out["far apart, spread 0.5, means e^0..e^10"] = (logits, loc, scale, _exp_target(m + s * t))
    # Scales 1e-6, 1e-3, 1 (ratio 1e6), locations within the smallest.
    scale = torch.tensor([1e-6, 1e-3, 1.0], dtype=F64).expand(N, K).clone()
    loc = 1e-6 * torch.randn(N, K, dtype=F64, generator=g)
    m, s, t = _targets_at(loc, scale, g)
    out["scales 1e-6:1e-3:1, together"] = (logits, loc, scale, _exp_target(m + s * t))
    loc = 0.3 * torch.randn(N, K, dtype=F64, generator=g)
    m, s, t = _targets_at(loc, scale, g, kinds=("mode", "body", "10", "-10"))
    out["scales 1e-6:1e-3:1, apart"] = (logits, loc, scale, _exp_target(m + s * t))
    # Wide components (spread 3), far targets.
    scale = 3 * (0.5 + torch.rand(N, K, dtype=F64, generator=g))
    loc = torch.randn(N, K, dtype=F64, generator=g)
    m, s, t = _targets_at(loc, scale, g, kinds=("mode", "body", "10", "-10"))
    out["wide (spread 3)"] = (logits, loc, scale, _exp_target(m + s * t))
    # Targets at and below 0 (outside the support), and tiny ones.
    scale = 0.5 * (0.5 + torch.rand(N, K, dtype=F64, generator=g))
    loc = torch.randn(N, K, dtype=F64, generator=g)
    y = torch.where(
        torch.rand(N, generator=g) < 0.5,
        -torch.rand(N, dtype=F64, generator=g) * 3 * (torch.rand(N, generator=g) < 0.8),
        torch.exp(-80 * torch.rand(N, dtype=F64, generator=g)),
    )
    out["y <= 0 and y in (1e-35, 1)"] = (logits, loc, scale, y)
    # A component of small weight far away (e^5 times the mean of the others).
    scale = torch.full((N, K), 0.05, dtype=F64)
    loc = torch.tensor([0.0, 0.05, 5.0], dtype=F64).expand(N, K).clone()
    lg = torch.tensor([0.0, 0.0, -6.0], dtype=F64).expand(N, K).clone()
    m, s, t = _targets_at(loc[:, :2], scale[:, :2], g, kinds=("mode", "body"))
    out["weight 1e-3 at 150 times the mean"] = (lg, loc, scale, _exp_target(m + s * t))
    return out


REGIMES = {"laplace": laplace_regimes, "lognormal": lognormal_regimes}


def spread_of(family: str, loc: Tensor, scale: Tensor) -> Tensor:
    """The smallest component spread in units of y: the floor of the relative error."""
    if family == "laplace":
        return scale.amin(-1)
    return (torch.exp(loc + 0.5 * scale * scale) * scale).amin(-1)


def rel_err(got: Tensor, ref: Tensor, floor: Tensor) -> Tensor:
    return (got.double() - ref).abs() / torch.maximum(ref.abs(), floor)


# ====================================================================== R: reference


def stress_rows(family: str, rows_per: int = 8):
    """A few rows from every regime, for the quadrature reference."""
    out = []
    g = _gen(99)
    for name, (lg, loc, sc, y) in REGIMES[family]().items():
        idx = torch.randperm(N, generator=g)[:rows_per]
        out += [(name, lg[i], loc[i], sc[i], y[i]) for i in idx]
    return out


def part_r() -> None:
    print("\n## R: float64 against mpmath quadrature of the definition")
    print("8 rows from each regime of P; error relative to max(score, 1e-3 * smallest spread)")
    for family in ("laplace", "lognormal"):
        rows = stress_rows(family)
        forms = [f for f in FORMS[family] if f != "naive"]
        worst: dict[str, list[float]] = {}
        for name, lg, loc, sc, y in rows:
            ref = mp_crps(family, lg.tolist(), loc.tolist(), sc.tolist(), float(y))
            spread = float(spread_of(family, loc, sc))
            errs = []
            for form in forms:
                got = FORMS[family][form](lg, loc, sc, y)
                errs.append(float(abs(mp.mpf(float(got)) - ref) / max(ref, mp.mpf(1e-3 * spread))))
            old = worst.get(name, [0.0] * len(forms))
            worst[name] = [max(o, e) for o, e in zip(old, errs)]
        print(f"{family}: {len(rows)} rows; largest error " + ", ".join(
            f"{form} {max(v[k] for v in worst.values()):.1e}" for k, form in enumerate(forms)))
        for name, v in worst.items():
            print(f"   {name:42s} " + "  ".join(f"{e:.1e}" for e in v))
    # The pair functions alone, at their stress points, against mpmath closed forms of high
    # precision that quickcheck.py verifies against quadrature.
    print("pair term E|X_i - X_j|, float64 against the mpmath closed form (40 digits):")
    mp.mp.dps = 40
    lap, logn = 0.0, 0.0
    g = _gen(7)
    for _ in range(2000):
        bi = 10 ** (12 * torch.rand(1, generator=g).item() - 6)
        rel = 10 ** (-12 * torch.rand(1, generator=g).item())
        bj = bi * (1 + rel * (2 * torch.rand(1, generator=g).item() - 1))
        if torch.rand(1, generator=g).item() < 0.5:
            bj = 10 ** (12 * torch.rand(1, generator=g).item() - 6)
        a = max(bi, bj) * 10 ** (8 * torch.rand(1, generator=g).item() - 6)
        got = float(a + laplace_pair_excess(*(torch.tensor(v, dtype=F64) for v in (a, bi, bj))))
        b1, b2 = mp.mpf(max(bi, bj)), mp.mpf(min(bi, bj))
        am = mp.mpf(a)
        if b1 == b2:
            ref = am + mp.e ** (-am / b1) * (3 * b1 / 2 + am / 2)
        else:
            ref = am + (b1**3 * mp.e ** (-am / b1) - b2**3 * mp.e ** (-am / b2)) / (b1**2 - b2**2)
        lap = max(lap, float(abs(got - ref) / ref))
        mi, mj = (6 * torch.rand(2, generator=g) - 3).tolist()
        si = 10 ** (6 * torch.rand(1, generator=g).item() - 6)
        sj = si * (1 + rel) if torch.rand(1, generator=g).item() < 0.5 else 10 ** (
            6 * torch.rand(1, generator=g).item() - 6
        )
        if torch.rand(1, generator=g).item() < 0.5:
            mj = mi + max(si, sj) * 10 ** (6 * torch.rand(1, generator=g).item() - 6)
        t = {k: torch.tensor(v, dtype=F64) for k, v in dict(mi=mi, mj=mj, si=si, sj=sj).items()}
        lmi, lmj = t["mi"] + t["si"] ** 2 / 2, t["mj"] + t["sj"] ** 2 / 2
        diff = (t["mi"] - t["mj"]) + 0.5 * (t["si"] - t["sj"]) * (t["si"] + t["sj"])
        got = float(lognormal_pair_abs(lmi, lmj, diff, torch.hypot(t["si"], t["sj"])))
        Mi, Mj, Si, Sj = mp.mpf(mi), mp.mpf(mj), mp.mpf(si), mp.mpf(sj)
        tau = mp.sqrt(Si**2 + Sj**2)
        wi, wj = (Mi - Mj + Si**2) / tau, (Mj - Mi + Sj**2) / tau
        ref = mp.e ** (Mi + Si**2 / 2) * mp.erf(wi / mp.sqrt(2)) + mp.e ** (
            Mj + Sj**2 / 2
        ) * mp.erf(wj / mp.sqrt(2))
        logn = max(logn, float(abs(got - ref) / ref))
    mp.mp.dps = 30
    print(f"   Laplace pair, 2000 points (scales 1e-6..1e6, equal to 1e-12, a 1e-6..1e2 b): {lap:.1e}")
    print(f"   log-normal pair, 2000 points (scales 1e-6..1, equal to 1e-12, close means): {logn:.1e}")


# ====================================================================== K = 1


def _mp_single(family: str, mu: float, s: float, y: float) -> mp.mpf:
    """The published single-component score in 50-digit arithmetic, at the given inputs."""
    with mp.workdps(50):
        mu, s, y = mp.mpf(mu), mp.mpf(s), mp.mpf(y)
        if family == "laplace":
            d = abs(y - mu)
            return d + s * mp.e ** (-d / s) - 3 * s / 4
        M = mp.e ** (mu + s * s / 2)
        if y <= 0:
            return 2 * M * mp.ncdf(-s / mp.sqrt(2)) - y
        w = (mp.log(y) - mu) / s
        return y * (2 * mp.ncdf(w) - 1) - 2 * M * (mp.ncdf(w - s) + mp.ncdf(s / mp.sqrt(2)) - 1)


def part_k1() -> None:
    print("\n## K = 1 against the single-component heads, float64 (relative to the score)")
    print("rows: raw values of scale 1 and 3 through the head, and relative spreads 1e-3 and")
    print("1e-6 at loc = 0 (log y as accurate as y, as 0011 A3) and at loc ~ N(0, 1); targets at")
    print("the median, 1, 10 and 1000 spreads away; log-normal: 5 % of targets <= 0.")
    print("Where a form differs from the library by more than 1e-13, both are compared with")
    print("the published form in 50-digit arithmetic at the same float64 inputs (200 rows).")
    g = _gen(5)
    n = 20000
    for family, single in (("laplace", "IndependentLaplace"), ("lognormal", "IndependentLogNormal")):
        head = getattr(kleros.layers, single)().double()
        for label, spread, width, centre in (
            ("raw scale 1", 1.0, None, None),
            ("raw scale 3", 3.0, None, None),
            ("spread 1e-3, loc = 0", None, 1e-3, 0.0),
            ("spread 1e-6, loc = 0", None, 1e-6, 0.0),
            ("spread 1e-3, loc ~ N(0,1)", None, 1e-3, 1.0),
            ("spread 1e-6, loc ~ N(0,1)", None, 1e-6, 1.0),
        ):
            if width is None:
                p = head(spread * torch.randn(n, head.input_size, dtype=F64, generator=g))
            else:
                p = {"loc": centre * torch.randn(n, dtype=F64, generator=g),
                     "scale": width * (0.5 + torch.rand(n, dtype=F64, generator=g))}
            loc, scale = p["loc"], p["scale"]
            t = torch.randn(n, dtype=F64, generator=g) * torch.tensor(
                [0.0, 1, 10, 1000], dtype=F64)[torch.randint(0, 4, (n,), generator=g)]
            y = loc + scale * t if family == "laplace" else torch.exp(loc + scale * t)
            if family == "lognormal":
                y = torch.where(torch.rand(n, generator=g) < 0.05,
                                -torch.rand(n, dtype=F64, generator=g), y)
            lib = head.crps({"loc": loc, "scale": scale}, y)
            ok = torch.isfinite(lib) & (lib < 1e30)
            cells = []
            for form, fn in FORMS[family].items():
                if form == "naive":
                    continue
                mine = fn(torch.zeros(n, 1, dtype=F64), loc[:, None], scale[:, None], y)
                e = ((mine - lib).abs() / lib).masked_fill(~ok, 0)
                cell = f"{form}: {float(e.max()):.1e}"
                bad = torch.nonzero(e > 1e-13)[:, 0][:200]
                if len(bad):
                    e_lib = e_mine = 0.0
                    for i in bad.tolist():
                        r = _mp_single(family, loc[i].item(), scale[i].item(), y[i].item())
                        e_lib = max(e_lib, float(abs(lib[i].item() - r) / r))
                        e_mine = max(e_mine, float(abs(mine[i].item() - r) / r))
                    cell += (f" ({int((e > 1e-13).sum())} rows > 1e-13; against 50 digits: "
                             f"library {e_lib:.1e}, this form {e_mine:.1e})")
                cells.append(cell)
            print(f"{family:9s} {label:27s} " + "; ".join(cells))


# ====================================================================== P: float32


def conditioning(family: str, loc: Tensor, scale: Tensor, y: Tensor) -> Tensor:
    """Relative perturbation of the score from rounding the inputs to float32, roughly:
    ``2^-24 max(|t|, max|loc|) / min scale`` with ``t = y`` or ``log y``."""
    if family == "laplace":
        t = y.abs()
    else:
        t = torch.log(torch.where(y > 0, y, torch.ones_like(y))).abs()
    return 2.0**-24 * torch.maximum(t, loc.abs().amax(-1)) / scale.amin(-1)


def part_p() -> None:
    print("\n## P: float32 against float64 on the same float32-rounded inputs")
    print("error relative to max(score, 1e-3 * smallest component spread); 20000 rows, K = 3.")
    print("Reference: option B in float64 (checked against mpmath in R). 'resolved': the")
    print("rows whose inputs float32 resolves, conditioning(...) < 1e-6 (rows kept / error).")
    print("bad: non-finite or negative values of the centred and option-B forms.")
    for family in ("laplace", "lognormal"):
        head = getattr(kleros.layers, HEAD[family])(num_components=K)
        print(f"\n### {family}")
        names = list(FORMS[family])
        print(f"| regime | {' | '.join(names)} | B, resolved rows | naive < 0 | bad | log_prob |")
        print("|---" * (len(names) + 5) + "|")
        for name, (lg, loc, sc, y) in REGIMES[family]().items():
            args32 = [v.to(F32) for v in (lg, loc, sc, y)]
            args = [v.double() for v in args32]
            ref = FORMS[family]["grouped (option B)"](*args)
            spread = spread_of(family, args[1], args[2])
            floor = 1e-3 * spread
            fin = torch.isfinite(ref) & (ref < 1e30)
            if family == "lognormal":
                # A component mean beyond float32: the score is infinite there (as 0011 A2).
                fin &= (args[1] + 0.5 * args[2] ** 2).amax(-1) < 88.0
            cells = []
            neg = 0.0
            bad_count = 0
            resolved = ""
            for form in names:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    got = FORMS[family][form](*args32)
                bad = ~torch.isfinite(got[fin])
                if form != "naive":
                    bad_count += int(bad.sum()) + int((got[fin] < 0).sum())
                else:
                    neg = float((got[fin] < 0).double().mean())
                e = rel_err(got[fin][~bad], ref[fin][~bad], floor[fin][~bad])
                cell = f"{float(e.max()):.1e}"
                if bool(bad.any()):
                    cell += f" ({int(bad.sum())} non-finite)"
                cells.append(cell)
                if form == "grouped (option B)":
                    cond = conditioning(family, args[1], args[2], args[3])[fin][~bad]
                    keep = cond < 1e-6
                    resolved = (f"{int(keep.sum())} / {float(e[keep].max()):.1e}"
                                if bool(keep.any()) else "0 / -")
            p32 = {"logits": args32[0], "loc": args32[1], "scale": args32[2]}
            p64 = {k: v.double() for k, v in p32.items()}
            lp_ref = head.double().log_prob(p64, args[3])
            lp = head.float().log_prob(p32, args32[3]).double()
            ok = torch.isfinite(lp_ref) & fin
            lp_err = (float(((lp - lp_ref).abs() / (1 + lp_ref.abs()))[ok].max())
                      if bool(ok.any()) else float("nan"))
            over = int((~fin).sum())
            extra = f" ({over} rows: a mean beyond float32, left out)" if over else ""
            print(f"| {name}{extra} | {' | '.join(cells)} | {resolved} | {neg:.2%} | "
                  f"{bad_count} | {lp_err:.1e} |")


# ====================================================================== G: gradients


def _cdf(family: str, lg, loc, sc, y):
    w = torch.softmax(lg, -1)
    if family == "laplace":
        z = (y[..., None] - loc) / sc
        c = 0.5 - 0.5 * torch.sign(z) * torch.expm1(-z.abs())
    else:
        pos = y > 0
        ly = torch.log(torch.where(pos, y, torch.ones_like(y)))
        c = torch.special.ndtr((ly[..., None] - loc) / sc) * pos[..., None]
    return (w * c).sum(-1)


def _grads(family: str, form: str, args64, dtype):
    args = [v.to(dtype).clone().requires_grad_() for v in args64]
    out = FORMS[family][form](*args)
    fin = torch.isfinite(out.detach()) & (out.detach() < 1e30)
    if family == "lognormal":
        fin &= (args[1] + 0.5 * args[2] ** 2).detach().amax(-1) < 88.0
    out[fin].sum().backward()
    g = torch.cat([a.grad.reshape(N, -1) for a in args[:3]], -1).double()
    return g, args[3].grad.double(), fin, args


def part_g() -> None:
    print("\n## G: gradients of option B")
    print("non-finite: rows with a non-finite gradient in (logits, loc, scale, y), f32 / f64;")
    print("f32 vs f64: per row max|g32 - g64| / (1 + max|g64|) over loc and scale, and over the")
    print("logits; largest over all rows / rows with conditioning < 1e-6; A vs B: per element")
    print("|gA - gB| / (1 + |gA|) between")
    print("the float64 gradients of the centred form (A) and option B in (loc, scale);")
    print("dy: largest |d CRPS/dy - (2F(y) - 1)|, float64 and float32")
    for family in ("laplace", "lognormal"):
        print(f"\n### {family}")
        print("| regime | non-finite | loc, scale: f32 vs f64 | logits: f32 vs f64 | "
              "logits, without the far-target form | A vs B (f64) | dy f64 | dy f32 |")
        print("|---|---|---|---|---|---|---|---|")
        for name, (lg, loc, sc, y) in REGIMES[family]().items():
            args64 = [v.to(F32).double() for v in (lg, loc, sc, y)]
            g32, gy32, f32, a32 = _grads(family, "grouped (option B)", args64, F32)
            g64, gy64, f64, a64 = _grads(family, "grouped (option B)", args64, F64)
            gA, _, fA, _ = _grads(family, "centred", args64, F64)
            nonfin = [int((~torch.isfinite(torch.cat([g, gy[:, None]], -1))).any(-1)[f].sum())
                      for g, gy, f in ((g32, gy32, f32), (g64, gy64, f64))]
            keep = f32 & f64 & torch.isfinite(g32).all(-1) & torch.isfinite(g64).all(-1)
            res = keep & (conditioning(family, *args64[1:]) < 1e-6)
            cells = []
            for part in (slice(K, 3 * K), slice(0, K)):
                # Per row: the largest error over the part, over 1 + its largest gradient.
                r = ((g32[:, part] - g64[:, part]).abs().max(-1).values
                     / (1 + g64[:, part].abs().max(-1).values))
                cell = f"{float(r[keep].max()):.1e} / "
                cell += f"{float(r[res].max()):.1e}" if bool(res.any()) else "-"
                cells.append(cell)
            # The logits gradient of option B without its far-target form (the pair sum).
            global _far_target
            saved = _far_target
            _far_target = lambda y, m, g, p, q, grouped: grouped  # noqa: E731
            try:
                n32, _, _, _ = _grads(family, "grouped (option B)", args64, F32)
                n64, _, _, _ = _grads(family, "grouped (option B)", args64, F64)
            finally:
                _far_target = saved
            r = ((n32[:, :K] - n64[:, :K]).abs().max(-1).values
                 / (1 + n64[:, :K].abs().max(-1).values))
            cell = f"{float(r[keep].max()):.1e} / "
            cell += f"{float(r[res].max()):.1e}" if bool(res.any()) else "-"
            cells.append(cell)
            ab = ((gA - g64).abs() / (1 + gA.abs()))[:, K:].max(-1).values
            ab = ab[keep & fA & torch.isfinite(ab)]
            with torch.no_grad():
                dy = []
                for gy, f, a in ((gy64, f64, a64), (gy32, f32, a32)):
                    ref = 2 * _cdf(family, *[v.detach().double() for v in a]) - 1
                    dy.append(float((gy - ref)[f].abs().max()))
            print(f"| {name} | {nonfin[0]} / {nonfin[1]} | {cells[0]} | {cells[1]} | {cells[2]} | "
                  f"{float(ab.max()):.1e} | {dy[0]:.1e} | {dy[1]:.1e} |")


# ====================================================================== C: cost


def part_c() -> None:
    print("\n## C: cost of the score and its backward pass through the head")
    print("4000 elements, K = 3, float32, one thread, median of 200 steps (ms)")
    torch.set_num_threads(1)
    rows = 4000
    for family in ("normal", "laplace", "lognormal"):
        name = {"normal": "IndependentMixtureNormal"}.get(family, HEAD.get(family))
        head = getattr(kleros.layers, name)(num_components=K)
        torch.manual_seed(0)
        raw = torch.randn(rows, head.input_size, requires_grad=True)
        with torch.no_grad():
            y = head.sample(head(raw))
        fns = {"nll": lambda p: head.nll(p, y).sum()}
        if family == "normal":
            fns["crps (library)"] = lambda p: head.crps(p, y).sum()
        else:
            for form in FORMS[family]:
                if form != "naive":
                    fns[f"crps {form}"] = lambda p, f=FORMS[family][form]: f(
                        p["logits"], p["loc"], p["scale"], y).sum()
        res = {}
        for key, fn in fns.items():
            times = []
            for _ in range(203):
                start = time.perf_counter()
                torch.autograd.grad(fn(head(raw)), raw)
                times.append(time.perf_counter() - start)
            res[key] = 1000 * statistics.median(times[3:])
        print(f"{name}: " + ", ".join(f"{k} {v:.2f}" for k, v in res.items()))


def part_l() -> None:
    print("\n## L: the cross term tends to the diagonal (one component, E|X - X'|)")
    print("component j = component i perturbed by eps (locations by eps * scale, scales by")
    print("a factor 1 + eps); relative difference of E|X_i - X_j| to the diagonal value")
    for dtype in (F64, F32):
        cells_l, cells_n = [], []
        for eps in (1e-1, 1e-3, 1e-5, 1e-7, 1e-9, 1e-12, 0.0):
            b = torch.tensor([0.3, 2.0, 1e-4], dtype=dtype)
            mu = torch.tensor([1.0, -3.0, 0.5], dtype=dtype)
            diag = 1.5 * b
            a = (eps * b).abs()
            lap = a + laplace_pair_excess(a, b, b * (1 + eps))
            cells_l.append(f"{float(((lap - diag) / diag).abs().max()):.1e}")
            s = torch.tensor([0.3, 2.0, 1e-4], dtype=dtype)
            si, sj = s, s * (1 + eps)
            li, lj = mu, mu + eps * s
            lmi, lmj = li + si * si / 2, lj + sj * sj / 2
            diff = (li - lj) + 0.5 * (si - sj) * (si + sj)
            pair = lognormal_pair_abs(lmi, lmj, diff, torch.hypot(si, sj))
            ref = 2 * torch.exp(lmi.double()) * torch.erf(s.double() / 2)
            cells_n.append(f"{float(((pair.double() - ref) / ref).abs().max()):.1e}")
        print(f"{str(dtype):14s} eps = 1e-1, 1e-3, 1e-5, 1e-7, 1e-9, 1e-12, 0")
        print(f"   Laplace:    {', '.join(cells_l)}")
        print(f"   log-normal: {', '.join(cells_n)} (against 2 M erf(s/2) in float64)")


PARTS = {"L": part_l, "R": part_r, "K1": part_k1, "P": part_p, "G": part_g, "C": part_c}

if __name__ == "__main__":
    for key in sys.argv[1:] or list(PARTS):
        PARTS[key]()
