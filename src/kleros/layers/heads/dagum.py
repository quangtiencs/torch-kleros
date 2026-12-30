"""Dagum distribution head."""

import math
from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor

from kleros import _math
from kleros._typing import Noise, Params
from kleros.layers.heads._base import DistributionHead, ParamSpec
from kleros.layers.heads.weibull import IndependentWeibull, _scaled_exp

__all__ = ["IndependentDagum"]

_EULER_GAMMA = 0.5772156649015329


def _log_gamma_ratio(p: Tensor, c: Tensor) -> Tensor:
    """Return ``lgamma(p + c) - lgamma(p)`` for ``p > 0``, ``0 < c < 1``, centred.

    With Stirling's formula, ``(p - 1/2) log1p(c/p) + c log(p + c) - c`` plus the
    difference of the remainders: no ``lgamma`` of size ``p log p`` is formed, so the
    value keeps its accuracy however large ``p`` is.
    """
    return (
        (p - 0.5) * _math.log1p(c / p)
        + c * torch.log(p + c)
        - c
        + _math.stirling_rem(p + c)
        - _math.stirling_rem(p)
    )


# ---------------------------------------------------------------- standard deviation

# The second difference of lgamma, sum_k -log1p(-u_k^2) with u_k = c / (x + c + k): its
# first _SD_DIRECT terms directly, the rest as sum_j c^(2j) zeta(2j, x + c + N) / j, with
# the Hurwitz zeta function from Euler-Maclaurin. With c <= 1/2 and N = 10, (c / N)^2 <=
# 1/400: _SD_POWERS powers reach 1e-31 of the first, and _SD_BERNOULLI corrections leave
# 1e-16 of the tail.
_SD_DIRECT = 10
_SD_POWERS = 6
_SD_BERNOULLI = 7
# B_2m / (2m)!, from zeta(2m) = (-1)^(m+1) B_2m (2 pi)^2m / (2 (2m)!).
_BERNOULLI_OVER_FACTORIAL = tuple(
    (-1) ** (m + 1) * 2 * _math._zeta(2 * m) / (2 * math.pi) ** (2 * m)
    for m in range(1, _SD_BERNOULLI + 1)
)


def _hurwitz_zeta(s: int, x: Tensor) -> Tensor:
    """Return the Hurwitz ``zeta(s, x) = sum_k (x + k)^-s``, ``s >= 2``, ``x >= 10``."""
    inv = 1 / x
    out = inv ** (s - 1) / (s - 1) + 0.5 * inv**s
    rising = float(s)  # s (s + 1) ... (s + 2m - 2)
    for m, coeff in enumerate(_BERNOULLI_OVER_FACTORIAL, start=1):
        out = out + coeff * rising * inv ** (s + 2 * m - 1)
        rising *= (s + 2 * m - 1) * (s + 2 * m)
    return out


def _lgamma_second_difference(x: Tensor, c: Tensor) -> Tensor:
    """Return ``lgamma(x + 2c) - 2 lgamma(x + c) + lgamma(x)``, ``x > 0``, ``c <= 1/2``.

    A sum of positive terms (``lgamma`` is convex), so the value keeps its relative
    accuracy as ``c`` vanishes, where the three ``lgamma`` would cancel. The first term,
    ``2 log(x + c) - log x - log(x + 2c)``, grows as ``x`` vanishes and is taken in that
    form where ``u_0 > 1/2``.
    """
    total = torch.zeros_like(x)
    for k in range(_SD_DIRECT):
        xk = x + k
        u = c / (xk + c)
        if k == 0:
            near = u > 0.5
            xs = torch.where(near, xk, torch.ones_like(xk))
            exact = 2 * torch.log(xs + c) - torch.log(xs) - torch.log(xs + 2 * c)
            u = torch.where(near, torch.zeros_like(u), u)
            total = total + torch.where(near, exact, -_math.log1p(-u * u))
        else:
            total = total - _math.log1p(-u * u)
    tail_at = x + c + _SD_DIRECT
    c2 = c * c
    power = torch.ones_like(c)
    for j in range(1, _SD_POWERS + 1):
        power = power * c2
        total = total + power * _hurwitz_zeta(2 * j, tail_at) / j
    return total


# ---------------------------------------------------------------- tails

# Below shape _GAMMA_FROM the incomplete beta series; from it, the expansion in 1/p.
_GAMMA_FROM = 10.0
# The expansion is a series in L/p, which converges only for L/p < 2 pi (the poles of
# psi at 2 pi i): at L/p = 3 it lost 4e-7, at 6, 20 %. Up to L/p = 1, that is
# log v >= _GAMMA_LOG_V_MIN, it keeps 1e-14; beyond, v <= 1/e and the beta series
# converges in a few dozen terms however large p is (design 0031, D4).
_GAMMA_LOG_V_MIN = -1.0
# Terms of _gamma_expansion: for the Dagum head, from p = 10 and up to L = p they shrink
# by about (2k / (2 pi p))^2, so 11 of them reach 1e-13 of the value (design 0031, D4).
_GAMMA_TERMS = 11
# psi(z) = log(expm1(z) / z) - z / 2 = sum_k d_k z^2k, d_k = B_2k / (2k (2k)!).
_PSI_COEFFS = tuple(
    (-1) ** (m + 1) * 2 * _math._zeta(2 * m) / (2 * math.pi) ** (2 * m) / (2 * m)
    for m in range(1, _GAMMA_TERMS)
)
# Below log x = -60 the incomplete beta function is the first term of its series: the
# next is x (a + b) / (a + 1) times it, below 1e-24 for a shape below 10.
_LOG_X_TINY = -60.0
_BETA_TERMS = 512
_BETA_BLOCK = 128


def _log_betainc_series(
    a: Tensor, b: Tensor, log_beta: Tensor, log_x: Tensor, log_y: Tensor
) -> Tensor:
    """Return ``log I_x(a, b)`` by its positive series, ``x <= (a + 1)/(a + b + 2)``.

    ``x^a y^b / (a B(a, b))`` times the sum over ``n`` of the products over ``j < n`` of
    ``x (a + b + j) / (a + 1 + j)``, in log space
    and in blocks, with the terms left out as a geometric series in the ratio of the
    next one, as in :func:`kleros._math.betainc`. Below ``x = e^-60`` the first term,
    from ``log x``, so that ``x`` may underflow.
    """
    tiny = log_x < _LOG_X_TINY
    x = torch.exp(torch.where(tiny, torch.full_like(log_x, -1.0), log_x))
    s = a + b
    log_pref = a * log_x + b * log_y - torch.log(a) - log_beta

    def log_step(n: Tensor) -> Tensor:
        return torch.log(x[..., None] * ((s[..., None] + n) / (a[..., None] + 1 + n)))

    log_sum, last = _math.log_sum_exp_series_blocks(x, log_step, _BETA_TERMS - 1, _BETA_BLOCK)
    nxt = float(_BETA_TERMS - 1)
    r = x * ((s + nxt) / (a + 1 + nxt))
    # Below 1 on the side the caller picks; the clamp only guards the stand-ins.
    r = r.clamp(max=1 - torch.finfo(r.dtype).eps)
    log_tail = last + torch.log(r) - _math.log1p(-r)
    log_sum = log_sum + _math.log1p(torch.exp(log_tail - log_sum))
    return torch.where(tiny, log_pref, log_pref + log_sum)


def _beta_tails(
    big_a: Tensor, big_b: Tensor, log_beta: Tensor, log_v: Tensor, log_w: Tensor
) -> tuple[Tensor, Tensor]:
    """Return ``log I_v(A, B)`` and ``log I_w(B, A)``, ``w = 1 - v``, both relative.

    The series runs on the side where it converges, ``v <= (A + 1)/(A + B + 2)`` or its
    mirror; the other value is ``log1mexp`` of it, then above 1/2 or so.
    """
    v = torch.exp(log_v)
    direct = v <= (big_a + 1) / (big_a + big_b + 2)
    half = torch.full_like(log_v, -math.log(2.0))
    d = _log_betainc_series(
        big_a, big_b, log_beta, torch.where(direct, log_v, half), torch.where(direct, log_w, half)
    )
    m = _log_betainc_series(
        big_b, big_a, log_beta, torch.where(direct, half, log_w), torch.where(direct, half, log_v)
    )
    lower = torch.where(direct, d, _math.log1mexp(torch.where(direct, half, m)))
    upper = torch.where(direct, _math.log1mexp(torch.where(direct, d, half)), m)
    return lower, upper


# Below |x| = 1e-4, expm1(x)/x is its Taylor series to x^3: the next term is below 1e-18.
_EXPREL_SERIES_UPTO = 1e-4
# Terms of the binomial series of (1 - u)^(A - 1) in _heavy_lower_log: u (A - 1) <= 1 and
# u <= 1/2, so the terms shrink at least as fast as 1/n! and 2^-n; 60 reach 1e-18.
_BINOMIAL_TERMS = 60
# Up to this shape the series of _heavy_lower_log keeps 1e-13 of the value in float64;
# beyond, its terms past the 512 of _log_betainc_series lose digits (design 0033).
_HEAVY_SHAPE_MAX = 20.0


def _exprel(x: Tensor) -> Tensor:
    """Return ``expm1(x) / x``, 1 at ``x = 0``, with ``_math.expm1``."""
    small = x.abs() < _EXPREL_SERIES_UPTO
    xs = torch.where(small, torch.ones_like(x), x)
    series = 1 + x * (1 / 2 + x * (1 / 6 + x / 24))
    return torch.where(small, series, _math.expm1(xs) / xs)


def _heavy_lower_log(p: Tensor, c: Tensor, log_v: Tensor, log_w: Tensor) -> Tensor:
    """Return ``log(p int_0^v w^(A-1) (1-w)^(B-1) dw)``, ``A = p + c``, ``B = 1 - c``.

    The integral of the quantile function below the level ``v^p``, over the scale, for
    ``c >= 1``, where the mean does not exist and ``B(A, B)`` is infinite
    (design 0033). ``log w = log(1 - v)``. With ``u* = min(1/2, 1/(A - 1))``:

    * up to ``w = 1 - u*``, the unnormalised incomplete beta function by the positive
      series of :func:`_log_betainc_series` with ``log B = 0``, whose term ratios
      ``w (p + 1 + j)/(A + 1 + j)`` stay below ``1 - u*``;
    * beyond, that value at ``1 - u*`` plus, in ``u = 1 - w``, the integral of
      ``u^(B-1) (1-u)^(A-1)`` from ``1 - v`` to ``u*`` by the binomial series of
      ``(1-u)^(A-1)``, ``d_0 = 1``, ``d_n = d_(n-1) (n - 1 - (A - 1))/n``: each term
      ``d_n (u*^e - lo^e)/e``, ``e = n + B``, and below ``|e span| = 1``,
      ``span = log(u*/lo)``, ``d_n lo^e span exprel(e span)``, finite as ``e`` vanishes
      (at ``c = n + 1``), where the difference would cancel. The terms sum to at most
      ``(1 + u*)^(A-1) <= e`` times the value. ``d_n`` is carried as ``d_n u*^n`` and
      each term scaled by ``lo^B`` where ``B < 0``, its largest factor, so that no
      factor overflows float32 for a large ``A`` when the value does not.
    """
    big_a, big_b = p + c, 1 - c
    am1 = big_a - 1
    u_s = torch.where(am1 > 2, 1 / am1.clamp(min=2.0), torch.full_like(p, 0.5))
    log_us = torch.log(u_s)
    direct = log_w >= log_us
    lv = torch.where(direct, log_v, _math.log1p(-u_s))
    lw = torch.where(direct, log_w, log_us)
    log_j = _log_betainc_series(big_a, big_b, torch.zeros_like(p), lv, lw)
    # Stand-ins on the direct side: a piece of span 1 that the result does not take.
    log_lo = torch.where(direct, log_us - 1, log_w)
    span = log_us - log_lo
    # d_n u*^n, at most 1/n! as u* (A - 1) <= 1, and each term over u*^n, with the
    # exponents scaled by lo^B where B < 0: no factor overflows float32 for a large A.
    shift = torch.where(big_b < 0, big_b * log_lo, torch.zeros_like(p))
    d = torch.ones_like(p)
    piece = torch.zeros_like(p)
    for n in range(_BINOMIAL_TERMS):
        if n:
            d = d * ((n - 1 - am1) / n) * u_s
        e = n + big_b
        x = e * span
        # (hi^e - lo^e)/e: from exprel where the two ends cancel, else the difference
        # itself, whose exp(e log lo) expm1(x) would be 0 * inf far out.
        near = x.abs() < 1
        es = torch.where(near, torch.ones_like(e), e)
        log_low = e * log_lo - n * log_us - shift
        far = (torch.exp(big_b * log_us - shift) - torch.exp(log_low)) / es
        # exprel of a stand-in where the term is far: it overflows there, and the
        # branch not taken would give a NaN gradient.
        near_x = torch.where(near, x, torch.zeros_like(x))
        piece = piece + d * torch.where(near, torch.exp(log_low) * span * _exprel(near_x), far)
    piece = torch.where(direct, torch.ones_like(piece), piece)
    beyond = shift + torch.log(torch.exp(log_j - shift) + piece)
    return torch.log(p) + torch.where(direct, log_j, beyond)


def _heavy_lower_tails(
    scale: Tensor, a: Tensor, shape: Tensor, exists: Tensor, levels: list[float]
) -> Tensor:
    """Return the lower tail means where the mean does not exist, ``[..., S]``.

    Served for ``a <= 1`` and ``shape <= 20`` (:func:`_heavy_lower_log`), ``inf`` where
    the value exceeds the dtype, NaN elsewhere, the elements with a mean included: the
    caller takes those from its own formula. Stand-ins ``a = 3/4`` and ``shape = 1`` keep
    the branch not taken finite.
    """
    heavy = ~exists & (shape <= _HEAVY_SHAPE_MAX)
    c = 1 / torch.where(heavy, a, torch.full_like(a, 0.75))
    s = torch.where(heavy, shape, torch.ones_like(shape))
    # A small concentration takes the value beyond the dtype: inf there, through a
    # stand-in exponent, so that the gradient of the other elements stays finite.
    log_max = math.log(torch.finfo(scale.dtype).max)
    out = []
    for level in levels:
        log_v = math.log(level) / s
        log_t = _heavy_lower_log(s, c, log_v, _math.log1mexp(log_v)) - math.log(level)
        over = log_t + torch.log(scale) >= log_max
        value = scale * torch.exp(torch.where(over, torch.zeros_like(log_t), log_t))
        out.append(torch.where(over, torch.full_like(value, torch.inf), value))
    tails = torch.stack(out, -1)
    return torch.where(heavy[..., None], tails, torch.full_like(tails, torch.nan))


def _gamma_expansion(p: Tensor, sigma: Tensor, tau: Tensor, big_l: Tensor) -> tuple[Tensor, Tensor]:
    """Return the logs of ``int_L^inf`` and ``int_0^L`` of ``g(w/p) e^(-w (1 + tau/p))``.

    ``g(z) = (expm1(z) e^(-z/2))^sigma = z^sigma exp(sigma psi(z))``, with
    ``psi(z) = log(expm1(z)/z) - z/2`` even. With ``exp(sigma psi(z)) = sum_k e_k z^2k``,
    each integral is ``p^-sigma sum_k e_k p^-2k lam^-s_k Gamma(s_k) {Q, P}(s_k, lam L)``,
    ``s_k = sigma + 2k + 1 > 0``, ``lam = 1 + tau/p``: one call of
    :func:`kleros._math.log_gammainc_pair` on the stacked orders, every term relative to
    the first. The terms shrink as ``(s_k / (2 pi p))^2``, so ``p`` must be large
    against ``sigma`` (design 0031, D4 and D5).
    """
    # e_n of exp(sigma sum_k d_k z^2k), by the recurrence of the exponential of a series.
    e = [torch.ones_like(sigma)]
    for n in range(1, _GAMMA_TERMS):
        acc = torch.zeros_like(sigma)
        for j in range(1, n + 1):
            acc = acc + j * _PSI_COEFFS[j - 1] * e[n - j]
        e.append(sigma * acc / n)
    coeff = torch.stack(e, -1)
    k = torch.arange(_GAMMA_TERMS, dtype=p.dtype, device=p.device)
    order = sigma[..., None] + 2 * k + 1
    log_lam = _math.log1p(tau / p)
    tiny = torch.finfo(p.dtype).tiny
    x = (torch.exp(log_lam) * big_l.clamp(min=tiny, max=1e6))[..., None].expand_as(order)
    log_p_inc, log_q_inc = _math.log_gammainc_pair(order, x)
    log_base = (
        -(sigma[..., None] + 2 * k) * torch.log(p)[..., None]
        - order * log_lam[..., None]
        + _math.lgamma(order)
    )

    def combine(log_inc: Tensor) -> Tensor:
        log_terms = log_base + log_inc
        first = log_terms[..., 0]
        rel = (coeff[..., 1:] * torch.exp(log_terms[..., 1:] - first[..., None])).sum(-1)
        return first + _math.log1p(rel)

    return combine(log_q_inc), combine(log_p_inc)


class IndependentDagum(DistributionHead):
    r"""Dagum distribution head for positive targets.

    Maps the network output to the scale and two shapes of an independent Dagum
    distribution for every element of the target. Its cdf is the log-logistic cdf to
    a power, so a second shape sets the lower tail apart from the upper one, whose
    power decay :math:`P(Y > y) \sim (y / b)^{-a}` it keeps. It models incomes,
    wealth and other sizes, the field it was made for.

    Read more in the :ref:`User Guide <heads-dagum>`.

    Parameters
    ----------
    event_shape : int or tuple of int, default=()
        Shape of one target. ``()`` means one scalar target per sample.
    target_scale : float or Tensor of shape event_shape, default=None
        Scale-only standardisation statistic. ``None`` means 1. See
        :meth:`~kleros.layers.DistributionHead.estimate_target_stats_`, which sets it to the
        geometric mean of ``y``, which exists for every ``concentration``.
    min_positive : float, default=1e-6
        Floor of ``scale`` (relative to ``target_scale``), ``concentration`` and ``shape``.

    Attributes
    ----------
    input_size : int
        Number of raw features the head expects, ``3 * prod(event_shape)``.

    Raises
    ------
    TypeError
        If ``target_loc`` is passed: the head is scale-only.
    ValueError
        If ``event_shape``, ``min_positive`` or ``target_scale`` is invalid.

    See Also
    --------
    IndependentLogLogistic : The case ``shape = 1``; one shape for both tails.
    IndependentWeibull : Lighter, stretched-exponential upper tail.
    IndependentLogNormal : ``log y`` normal; lighter upper tail.

    Notes
    -----
    The support is :math:`y > 0`. The cdf and density of one element are

    .. math::

        F(y) = \left(1 + z^{-a}\right)^{-p}, \qquad
        p(y) = \frac{a p}{y} \frac{z^{a p}}{(1 + z^a)^{p + 1}}, \qquad
        z = \frac{y}{b},

    with :math:`b` = ``scale`` (``"positive"``, role ``"scale"``), :math:`a` =
    ``concentration`` (``"positive_exp"``), the index of the upper tail, and :math:`p`
    = ``shape`` (``"positive_exp"``): the lower tail decays as :math:`z^{a p}`. With
    ``shape = 1`` it is :class:`IndependentLogLogistic`; scipy calls it ``burr``
    (Burr type III). With :math:`t = a \log z`, the cdf is
    :math:`\mathrm{sigmoid}(t)^p` and the log density
    :math:`\log(a p / y) + p \log \mathrm{sigmoid}(t) + \log \mathrm{sigmoid}(-t)`.
    Standardisation is scale-only, with the geometric mean of ``y`` as statistic, which
    exists whatever the tail. Quantiles are closed form, :math:`b \exp(t_q / a)` with
    :math:`t_q = \log s - \log(1 - s)`, :math:`\log s = \log(q) / p`; samples are the
    quantiles of uniform draws, so ``rsample`` is available.

    With :math:`c = 1/a`, the mean
    :math:`b \, \Gamma(p + c) \Gamma(1 - c) / \Gamma(p)` exists for :math:`a > 1`, with
    :math:`\log \Gamma(p + c) - \log \Gamma(p)` from Stirling's formula so that it does
    not cancel for large :math:`p`. The standard deviation exists for :math:`a > 2`:
    :math:`\mathrm{mean} \sqrt{\mathrm{expm1}(D)}` with :math:`D` the sum of the second
    differences of :math:`\log \Gamma` with step :math:`c` at :math:`p` and at
    :math:`1 - 2c`, each a series of positive terms, so that :math:`D` keeps its
    accuracy as :math:`c` vanishes. Since :math:`a` comes from the network, both are
    ``inf`` where they do not exist, element by element (design 0031, D2); the default
    summaries are none, and the quantiles ``p50`` and ``p90`` are served by default.

    :meth:`~kleros.layers.DistributionHead.entropy` is
    :math:`\log(b / (a p)) + 1 + (1 + c)(\psi(p + 1) + \gamma) - c / p`.

    The tail means at level :math:`\ell` are, with :math:`v = \ell^{1/p}`,

    .. math::

        \mathrm{mean} \, \frac{I_{1 - v}(1 - c, p + c)}{1 - \ell}, \qquad
        \mathrm{mean} \, \frac{I_v(p + c, 1 - c)}{\ell},

    with :math:`I` the regularised incomplete beta function, computed by its positive
    series in log space on the side where it converges, for :math:`p < 10`. From
    :math:`p = 10` the series would need about :math:`p` terms; there the integrals of
    the quantile function, in :math:`w = -\log u`, are the expansion
    :math:`b \, p^c \sum_k e_k p^{-2k} \lambda^{c - 1 - 2k}
    \Gamma(2k + 1 - c, \lambda L)`, :math:`\lambda = 1 + c / (2p)`,
    :math:`L = -\log \ell`, with eleven terms (design 0031, D4). It is a series in
    :math:`L / p`, which converges only below :math:`2\pi`, so it serves where
    :math:`L \le p`; beyond, :math:`v \le 1/e` and the beta series converges in a few
    dozen terms, down to levels of 1e-200.
    :meth:`~kleros.layers.DistributionHead.expected_excess` over :math:`k > 0` is the
    integral of the quantile function above :math:`F(k)` minus
    :math:`k (1 - F(k))` (Rockafellar and Uryasev), whose two terms cancel by a factor
    of about :math:`a` far above the median: its relative error grows with
    ``concentration``. Where the mean does not exist the excess and the upper tail mean
    are ``inf``. The lower tail mean stays finite,
    :math:`b \, p \, B_v(p + c, 1 - c) / \ell` with the integral :math:`B_v` itself, and
    is served for ``shape`` up to 20: the positive series up to :math:`w = 1 - u^*`,
    :math:`u^* = \min(1/2, 1/(p + c - 1))`, then the binomial series of
    :math:`(1 - u)^{p + c - 1}` over :math:`u = 1 - w`, within 1e-13 (float64) and
    1e-5 (float32) of mpmath for :math:`1/2 < a \le 1`, and 3e-13 and 2e-5 for
    :math:`0.01 \le a \le 1/2`, where the value is within the float range; ``inf``
    beyond it, NaN for a larger ``shape`` (designs 0033, 0045).

    Against mpmath, for ``concentration`` from 1.01 to 100, ``shape`` from 1e-4 to 1e6
    with ``shape + 1/concentration >= 0.01``, and levels from 1e-6 to
    :math:`1 - 10^{-6}`, the mean and the standard deviation are within 1e-12 (float64)
    and 2e-6 (float32) of the value, the entropy within 2e-15 and 1e-6 (relative to
    :math:`\max(1, |H|)`), the tail means within 2e-10 and 1e-4, and the excess at the
    quantiles within 1e-10 and 2e-4. Outside that range the incomplete beta function
    is near 1 and its complement loses digits: the lower tail mean beyond the median as
    :math:`1 / (a - 1)` (float32: 1e-2 at ``concentration`` 1.0001), and every tail as
    :math:`1 / (p + c)` where both are small; the excess also as :math:`a`.

    The evaluation (:ref:`evaluation`) rates the head stable to raw outputs of scale 10.
    At scale 30, one loss in a hundred exceeds the range of float32, where ``shape`` or
    ``concentration`` reaches 1e26 to 1e34 and :math:`p \log \sigma(t)` is beyond
    3e38; and one gradient in a thousand is not finite, where ``concentration`` reaches
    1e34 next to a ``scale`` of 1e-6, so that the gradient with respect to ``scale``,
    about :math:`a / b`, is beyond float32 too.

    The head has no closed-form KL divergence. Its CRPS has a closed form, but the
    forms found lose their accuracy as ``concentration`` nears 1 (0.16 in float32 at
    1.001), so it is not implemented, by decision (``SPEC.md`` §9.5), and ``crps``
    raises ``NotImplementedError``.

    References
    ----------
    .. [1] Dagum, C. (1977). A new model of personal income distribution: specification
       and estimation. *Economie Appliquée* 30(3), 413–437.
    .. [2] Kleiber, C. (2008). A guide to the Dagum distributions. In *Modeling Income
       Distributions and Lorenz Curves*, 97–117. Springer.
       :doi:`10.1007/978-0-387-72796-7_6`

    Examples
    --------
    >>> import torch
    >>> import kleros
    >>> y = torch.tensor([[1.0], [2.0], [4.0]])
    >>> head = kleros.layers.IndependentDagum(event_shape=1).estimate_target_stats_(y)
    >>> head.target_scale  # the geometric mean of y
    tensor([2.])
    >>> # raw is unconstrained; the head applies each constraint, e.g. scale > 0
    >>> params = head(torch.zeros(3, head.input_size))
    >>> head.quantiles(params, (0.5, 0.9)).shape
    torch.Size([3, 1, 2])
    >>> one = torch.ones(2, 1)
    >>> p = {"scale": one, "concentration": torch.tensor([[0.5], [2.0]]), "shape": one}
    >>> head.mean(p)  # no mean where concentration <= 1
    tensor([[   inf],
            [1.5708]])
    """

    has_entropy = True
    has_cvar = True
    has_rsample = True
    _scale_statistic = "the geometric mean of y"

    def __init__(
        self,
        *,
        event_shape: int | Sequence[int] = (),
        target_scale: float | Tensor | None = None,
        min_positive: float = 1e-6,
    ) -> None:
        super().__init__(
            event_shape=event_shape, target_scale=target_scale, min_positive=min_positive
        )

    def param_specs(self) -> dict[str, ParamSpec]:
        """Declare ``scale``, ``concentration`` and ``shape``, each of shape ``event_shape``.

        ``scale`` has role ``"scale"``, so standardisation is scale-only;
        ``concentration`` and ``shape`` are unitless and use the log link
        ``"positive_exp"``, so raw 0 gives the log-logistic distribution of
        concentration 1.

        Returns
        -------
        dict of str to ParamSpec
            The three distribution parameters, in raw-layout order.

        See Also
        --------
        DistributionHead.param_specs : The contract of this method.

        Examples
        --------
        >>> import kleros
        >>> list(kleros.layers.IndependentDagum().param_specs())
        ['scale', 'concentration', 'shape']
        """
        e = self.event_shape
        return {
            "scale": ParamSpec(e, "positive", role="scale"),
            "concentration": ParamSpec(e, "positive_exp"),
            "shape": ParamSpec(e, "positive_exp"),
        }

    def default_summaries(self) -> tuple[str, ...]:
        """Return no summaries: the mean is ``inf`` wherever ``concentration <= 1``.

        ``export_onnx`` still serves the quantiles of :meth:`default_quantiles`,
        ``p50`` and ``p90``; ``mean`` and ``stddev`` remain supported on request.

        Returns
        -------
        tuple of str
            The empty tuple.

        See Also
        --------
        DistributionHead.default_summaries : The contract of this method.

        Examples
        --------
        >>> import kleros
        >>> kleros.layers.IndependentDagum().default_summaries()
        ()
        """
        return ()

    def _target_moments(self, y64: Tensor, observed: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        # The geometric mean in place of the mean, which may not exist (concentration
        # <= 1); it always does. Only the centre is read (scale-only).
        observed = observed & self._stats_mask(y64)
        dims = tuple(range(y64.ndim - len(self.event_shape)))
        n = observed.sum(dims)
        logs = torch.where(observed, torch.log(y64), torch.zeros_like(y64)).sum(dims)
        geometric = torch.exp(logs / n)
        return n, geometric, geometric

    def _in_support(self, y: Tensor) -> Tensor:
        return torch.isfinite(y) & (y > 0)

    def _t(self, p: Params, y: Tensor) -> tuple[Tensor, Tensor]:
        """Return ``t = concentration * log(y / scale)``, finite for every ``y``, and ``y > 0``."""
        scale = p["scale"]
        positive = y > 0
        log_z = IndependentWeibull._log_ratio(torch.where(positive, y, scale), scale)
        return p["concentration"] * log_z, positive

    def _log_prob(self, p: Params, y: Tensor) -> Tensor:
        t, positive = self._t(p, y)
        ys = torch.where(positive, y, p["scale"])
        lp = (
            torch.log(p["concentration"])
            + torch.log(p["shape"])
            - torch.log(ys)
            + p["shape"] * F.logsigmoid(t)
            + F.logsigmoid(-t)
        )
        return torch.where(positive, lp, torch.full_like(lp, -torch.inf))

    def _cdf(self, p: Params, y: Tensor) -> Tensor:
        t, positive = self._t(p, y)
        c = torch.exp(p["shape"] * F.logsigmoid(t))
        return torch.where(positive, c, torch.zeros_like(c))

    def _entropy(self, p: Params) -> Tensor:
        a, s = p["concentration"], p["shape"]
        c = 1 / a
        harmonic = _math.digamma(s + 1) + _EULER_GAMMA
        return torch.log(p["scale"]) - torch.log(a) - torch.log(s) + 1 + (1 + c) * harmonic - c / s

    def _shape(self, p: Params, above: float) -> tuple[Tensor, Tensor, Tensor]:
        """Return ``concentration > above``, ``c = 1/concentration`` and ``1 - c``.

        ``1 - c = (concentration - 1) / concentration``, exact where it is small. Where the
        moment does not exist a stand-in ``concentration = 2 above`` keeps every branch
        finite, so that the gradient of the elements whose value is ``inf`` is 0, not NaN.
        """
        a = p["concentration"]
        exists = a > above
        safe = torch.where(exists, a, torch.full_like(a, 2.0 * above))
        return exists, 1 / safe, (safe - 1) / safe

    def _log_mean_ratio(self, p: Params, c: Tensor, cc: Tensor) -> Tensor:
        """Return ``log(mean / scale) = lgamma(p + c) - lgamma(p) + lgamma(1 - c)``."""
        return _log_gamma_ratio(p["shape"], c) + _math.lgamma(cc)

    def _mean(self, p: Params) -> Tensor:
        exists, c, cc = self._shape(p, 1.0)
        mean = p["scale"] * torch.exp(self._log_mean_ratio(p, c, cc))
        return torch.where(exists, mean, torch.full_like(mean, torch.inf))

    def _stddev(self, p: Params) -> Tensor:
        exists, c, cc = self._shape(p, 2.0)
        a = 1 / c
        # Var / mean^2 = expm1(D), D the second differences of lgamma with step c at
        # the shape and at 1 - 2c = (a - 2)/a: positive series, no cancellation.
        x = torch.stack([p["shape"], (a - 2) / a])
        d = _lgamma_second_difference(x, c.expand_as(x)).sum(0)
        mean = p["scale"] * torch.exp(self._log_mean_ratio(p, c, cc))
        sd = mean * torch.sqrt(_math.expm1(d))
        return torch.where(exists, sd, torch.full_like(sd, torch.inf))

    def _log_integrals(
        self, p: Params, c: Tensor, cc: Tensor, log_v: Tensor, log_w: Tensor, big_l: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Return the logs of the integrals of the quantile function below and above a level.

        Over the scale: ``int_0^l Q / b`` and ``int_l^1 Q / b`` for ``l = v^p``, from
        ``log v``, ``log w = log(1 - v)`` and ``L = -log l``.
        """
        s = p["shape"]
        big = (s >= _GAMMA_FROM) & (log_v >= _GAMMA_LOG_V_MIN)
        # Each branch gets a shape on its own side, so that neither can reach a gradient.
        s_beta = torch.where(big, torch.ones_like(s), s)
        s_gamma = torch.where(big, s, torch.full_like(s, _GAMMA_FROM))
        log_ratio = _log_gamma_ratio(s_beta, c) + _math.lgamma(cc)
        log_beta = log_ratio - torch.log(s_beta)  # log B(p + c, 1 - c)
        half = torch.full_like(log_v, -math.log(2.0))
        lv, lw = torch.where(big, half, log_v), torch.where(big, half, log_w)
        lower_i, upper_i = _beta_tails(s_beta + c, cc, log_beta, lv, lw)
        # expm1(w/p)^-c e^-w = g(w/p) e^(-w (1 + c/(2p))) with sigma = -c.
        lower_g, upper_g = _gamma_expansion(
            s_gamma, -c, c / 2, torch.where(big, big_l, torch.ones_like(s))
        )
        lower = torch.where(big, lower_g, log_ratio + lower_i)
        upper = torch.where(big, upper_g, log_ratio + upper_i)
        return lower, upper

    def _expected_excess(self, p: Params, k: Tensor) -> Tensor:
        # The integral of the quantile function above F(k), minus k (1 - F(k))
        # (Rockafellar and Uryasev; design 0031, D4). F(k) = s^p with s = sigmoid(t),
        # so v = s itself. k <= 0: mean - k.
        exists, c, cc = self._shape(p, 1.0)
        t, positive = self._t(p, k)
        log_v, log_w = F.logsigmoid(t), F.logsigmoid(-t)
        big_l = -p["shape"] * log_v
        _, log_upper = self._log_integrals(p, c, cc, log_v, log_w, big_l)
        survival = -_math.expm1(-big_l)
        above = p["scale"] * torch.exp(log_upper) - k * survival
        mean = p["scale"] * torch.exp(self._log_mean_ratio(p, c, cc))
        out = torch.where(positive, above.clamp(min=0.0), mean - k)
        return torch.where(exists, out, torch.full_like(out, torch.inf))

    def _tail_means(self, p: Params, levels: list[float], upper: bool) -> Tensor:
        exists, c, cc = self._shape(p, 1.0)
        s = p["shape"]
        out = []
        for level in levels:
            log_l = math.log(level)
            log_v = log_l / s
            log_w = _math.log1mexp(log_v)
            big_l = torch.full_like(s, -log_l)
            lower_int, upper_int = self._log_integrals(p, c, cc, log_v, log_w, big_l)
            if upper:
                out.append(p["scale"] * torch.exp(upper_int - math.log1p(-level)))
            else:
                out.append(p["scale"] * torch.exp(lower_int - log_l))
        tails = torch.stack(out, -1)
        missing = torch.full_like(tails, torch.inf if upper else torch.nan)
        if not upper:
            missing = _heavy_lower_tails(p["scale"], p["concentration"], s, exists, levels)
        return torch.where(exists[..., None], tails, missing)

    def _quantile_from_log_level(self, p: Params, log_q: Tensor) -> Tensor:
        """Return ``b exp(t_q / a)``, ``t_q = log s - log(1 - s)``, ``log s = log(q) / p``."""
        log_s = log_q / p["shape"]
        t_q = log_s - _math.log1mexp(log_s)
        return _scaled_exp(p["scale"], t_q / p["concentration"])

    def _quantiles(self, p: Params, levels: list[float]) -> Tensor:
        like = p["scale"]
        log_q = torch.tensor([math.log(q) for q in levels], dtype=like.dtype, device=like.device)
        return self._quantile_from_log_level({k: v[..., None] for k, v in p.items()}, log_q)

    def _safe_value(self, p: Params) -> Tensor:
        return p["scale"]

    def _draw_noise(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        device: torch.device,
        generator: torch.Generator | None,
    ) -> Noise:
        # log u for a uniform u: the log of the level, which the quantile takes.
        return torch.log(_math.open_uniform(shape, dtype, device, generator))

    def _transform_noise(self, p: Params, noise: Noise) -> Tensor:
        assert isinstance(noise, Tensor)
        return self._quantile_from_log_level(p, noise)

    def _to_support(self, y: Tensor) -> Tensor:
        # A positive support: draws that round to 0 or overflow stay inside.
        return _math.clamp_positive(y)

    def _to_torch(self, p: Params) -> torch.distributions.Distribution:
        scale, a, s = p["scale"], p["concentration"], p["shape"]
        base = torch.distributions.Uniform(
            torch.zeros_like(scale), torch.ones_like(scale), validate_args=False
        )
        transforms = [
            torch.distributions.PowerTransform(1 / s),
            torch.distributions.SigmoidTransform().inv,
            torch.distributions.AffineTransform(torch.log(scale), 1 / a),
            torch.distributions.ExpTransform(),
        ]
        return torch.distributions.TransformedDistribution(base, transforms, validate_args=False)
