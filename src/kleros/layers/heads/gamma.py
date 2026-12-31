"""Gamma distribution head."""

import math
from collections.abc import Sequence

import torch
from torch import Tensor

from kleros import _math
from kleros._typing import Noise, Params
from kleros.layers.heads._base import DistributionHead, ParamSpec

__all__ = ["IndependentGamma"]


SCORE_STEPS = 8
# Safeguarded Newton steps of the quantiles: five reach the accuracy of the cdf from the
# start, in float64 too, plus one (design 0009, D3; design 0024, Q3).
QUANTILE_STEPS = 6
# Newton steps on the log of the tail mass before the tail means (design 0027).
TAIL_MEAN_STEPS = 2
# Fixed-point steps of the right-tail start: from L, each gains about log(L) / L.
_TAIL_START_STEPS = 4


def gamma_quantile_start(
    k: Tensor, q: Tensor, z: Tensor | None = None, upper: Tensor | None = None
) -> Tensor:
    """Return a start in ``log x`` for the quantile at level ``q`` of ``Gamma(k, 1)``.

    Wilson-Hilferty, ``k (1 - 1/(9k) + z / (3 sqrt k))^3`` with the normal quantile ``z``
    of ``q``, and the left-tail asymptote ``(q Gamma(k + 1))^(1/k)`` where the cube is not
    positive (design 0009, D2). ``z`` is computed from ``q`` unless given. ``upper``, the
    upper tail ``1 - q``, is taken from ``q`` unless given: a caller that holds it more
    precisely than ``q`` keeps its digits below the float epsilon (design 0038).

    Above the median, far in the right tail, Wilson-Hilferty misses the root by units of
    ``x``: below it for a shape under 1, above it beyond about ``1 - 1e-6`` for any shape,
    and Newton on the cdf then crawls about one unit of ``x`` per step or overshoots.
    There the start is the root of the asymptotic series
    ``Q(k, x) ~ x^(k - 1) e^(-x) (1 + (k - 1)/x + (k - 1)(k - 2)/x^2) / Gamma(k)``, by
    fixed-point steps, where it lies beyond ``2 (k + 1)``; below a shape of 1, also where
    it lies beyond Wilson-Hilferty (design 0024, Q3).
    """
    if z is None:
        z = _math.ndtri(q, 1 - q)
    cube = 1 - 1 / (9 * k) + z / (3 * torch.sqrt(k))
    positive = cube > 0
    wh = torch.log(k) + 3 * torch.log(torch.where(positive, cube, torch.ones_like(cube)))
    wh = torch.where(positive, wh, (torch.log(q) + _math.lgamma(k + 1)) / k)
    # x = L + (k - 1) log x + log(1 + (k - 1)/x + (k - 1)(k - 2)/x^2),
    # L = -log((1 - q) Gamma(k)), by fixed-point steps from L.
    log_upper = torch.log1p(-q) if upper is None else torch.log(upper)
    big_l = -(log_upper + _math.lgamma(k))
    x = big_l.clamp(min=1.0)
    for _ in range(_TAIL_START_STEPS):
        series = 1 + (k - 1) / x * (1 + (k - 2) / x)
        x = (big_l + (k - 1) * torch.log(x) + torch.log(series.clamp(min=0.1))).clamp(min=1.0)
    log_tail = torch.log(x)
    right = (q > 0.5) & (big_l > 1)
    tail = right & ((x > 2 * (k + 1)) | ((k < 1) & (log_tail > wh)))
    return torch.where(tail, log_tail, wh)


def gamma_quantile_at(k: Tensor, scale: Tensor, q: Tensor, z: Tensor | None = None) -> Tensor:
    """Return the quantiles at levels ``q`` of ``Gamma(k, scale)``; all three broadcast.

    Six safeguarded Newton steps on the cdf in ``log y`` (design 0009, D3), with the
    gradient of the implicit function theorem. ``z``, the normal quantiles of ``q`` for
    the start, is computed in the graph unless given. The negative binomial quantiles
    start from it (design 0024, D3).
    """
    log_scale = torch.log(scale)
    log_lo = log_scale + (torch.log(q) + _math.lgamma(k + 1)) / k + math.log1p(-1e-6)
    spread = torch.sqrt(k) * torch.sqrt(q / (1 - q))
    log_hi = log_scale + torch.log(k + spread)
    log_lo = torch.minimum(log_lo, log_hi)  # both have the shape of the levels
    k = k.expand_as(log_hi)
    gammainc = _math.gammainc_at(k)  # hoisted out of the loop
    # d F / d log y = x f(x) with x = y / scale, centred as the prefactor of the series.
    log_norm = 0.5 * torch.log(k) - _math.LOG_SQRT_2PI - _math._stirling_rem_lanczos(k)

    def cdf(t: Tensor) -> Tensor:
        return gammainc(torch.exp(t - log_scale))

    def fn(t: Tensor) -> tuple[Tensor, Tensor]:
        x = torch.exp(t - log_scale)
        return gammainc(x) - q, torch.exp(log_norm - k * _math.phi_ratio(x, k))

    start = log_scale + gamma_quantile_start(k, q, z)
    log_y = _math.newton_root(fn, cdf, log_lo, log_hi, q, start, QUANTILE_STEPS)
    return torch.exp(log_y)


# k log1p(1 / (2 k)) - 1/2 = (-v / 2 + v^2 / 3 - ...) / 2 with v = 1 / (2 k) <= 0.05.
_HALF_STEP_TERMS = 10
_STIRLING_FROM = 10.0


def log_inverse_beta_half(k: Tensor) -> Tensor:
    """Return ``log(1 / B(1/2, k)) = lgamma(k + 1/2) - lgamma(k) - log(pi) / 2``.

    ``scale / B(1/2, k)`` is half the mean absolute difference of two draws, the constant
    of the CRPS. From ``k = 10`` the two ``lgamma`` terms are written with Stirling's
    formula, ``k log1p(1 / (2 k)) + log(k) / 2 - 1/2`` plus a difference of remainders, so
    that they never cancel; the first and the last term together are a series in
    ``1 / (2 k)``, whose gradient stays finite at any ``k``. Below 10, torch's ``lgamma``
    (training path).
    """
    # Not clamp: its gradient is 0 at the bound itself, here at k = 10 exactly.
    large = k >= _STIRLING_FROM
    big = torch.where(large, k, torch.full_like(k, _STIRLING_FROM))
    v = 0.5 / big
    series = torch.zeros_like(v)
    for m in range(_HALF_STEP_TERMS, 0, -1):  # sum_m (-1)^m v^m / (m + 1)
        series = ((-1) ** m / (m + 1) + series) * v
    stirling = (
        0.5 * series
        + 0.5 * torch.log(big)
        + (_math.stirling_rem(big + 0.5) - _math.stirling_rem(big))
    )
    small = torch.where(large, torch.full_like(k, _STIRLING_FROM), k)
    direct = torch.lgamma(small + 0.5) - torch.lgamma(small)
    return torch.where(large, stirling, direct) - 0.5 * math.log(math.pi)


# psi(u) = (u - log1p(u)) / u^2 from its series below this |u|: 1 - log1p(u) / u cancels
# to u / 2, which costs float32 a digit at 0.1 and two at 0.01.
_PSI_SERIES = 0.1
_PSI_TERMS = 18


def _scaled_phi(x: Tensor, k: Tensor) -> Tensor:
    """Return ``k phi(x / k)``, ``phi(r) = r - 1 - log r``, with gradients finite at any ``k``.

    The exponent of ``x f(x)``. ``k * phi_ratio(x, k)`` has the same value, but its
    gradient multiplies ``k`` by the incoming gradient before the tiny derivative of
    ``phi``, which overflows from about ``k = 1e25`` in float32. Here it is
    ``(x - k) u psi(u)`` with ``u = (x - k) / k`` and ``psi(u) = (u - log1p(u)) / u^2``,
    which is 1/2 at 0: every factor is of the order of the result.
    """
    d = x - k
    u = (d / k).clamp(max=1e30)  # x / k may overflow; d u psi(u) is d either way
    small = u.abs() < _PSI_SERIES
    us = torch.where(small, u, torch.zeros_like(u))
    series = torch.zeros_like(us)
    for m in range(_PSI_TERMS - 1, -1, -1):  # sum_m (-1)^m u^m / (m + 2)
        series = (-1) ** m / (m + 2) + us * series
    ub = torch.where(small, torch.ones_like(u), u)
    # log(x / k): from the two logs where x / k is far below 1, as phi_ratio does.
    low = ub < -0.5
    log_r = torch.where(
        low, torch.log(x) - torch.log(k), torch.log1p(torch.where(low, torch.zeros_like(ub), ub))
    )
    direct = (1 - log_r / ub) / ub
    return d * u * torch.where(small, series, direct)


# Above the split x > a + c sqrt(a) + 1 the excess is Q(a, x) (1 - delta) from Legendre's
# continued fraction; below it, x f(x) - (x - a) Q(a, x). c = 1, the split of
# log_gammainc_pair, below a = 300; from there the fraction behaves as the Mills ratio of
# the normal at c and needs c = 2.5 to converge in its steps (design 0027, "Gamma excess").
_EXCESS_SPLIT_LARGE_A = 2.5


def _excess_delta(a: Tensor, x: Tensor, steps: int) -> Tensor:
    """Return ``delta = (1 - a) / D_1`` of Legendre's continued fraction of ``Gamma(a, x)``.

    ``Gamma(a, x) = x^a e^-x / D_0`` with ``D_i = x + 2i + 1 - a - (i + 1)(i + 1 - a) /
    D_{i+1}``, evaluated from the bottom, ``steps`` levels deep. Then
    ``Gamma(a + 1, x) - x Gamma(a, x) = Gamma(a, x) (1 - delta)``: the excess of the
    standard gamma as ``Q(a, x)`` times a factor near 1.
    """
    d = x + 2 * steps + 1 - a
    for i in range(steps - 1, 0, -1):
        d = x + 2 * i + 1 - a - (i + 1) * (i + 1 - a) / d
    return (1 - a) / d


def _log_density_ratio(k: Tensor, x: Tensor) -> Tensor:
    """Return ``log(x f(x))`` of ``Gamma(k, 1)``, centred as in the CRPS."""
    log_norm = 0.5 * torch.log(k) - _math.LOG_SQRT_2PI - _math.stirling_rem(k)
    return log_norm - _scaled_phi(x, k)


def gamma_excess(k: Tensor, x: Tensor, log_q: Tensor | None = None) -> Tensor:
    """Return ``E[(X - x)+]`` of ``X ~ Gamma(k, 1)``, every term of the size of the result.

    ``x f(x) + (k - x) Q(k, x)``, two positive terms, at or below the mean; above it, the
    same with ``x - k`` subtracted, up to the split ``k + c sqrt(k) + 1``; beyond, where
    that cancels, ``Q(k, x) (1 - delta)`` from the continued fraction
    (:func:`_excess_delta`). ``x f(x)`` is centred as in the CRPS; ``log_q``, from
    :func:`~kleros._math.log_gammainc_pair`, is computed unless given.
    """
    density = torch.exp(_log_density_ratio(k, x))
    if log_q is None:
        log_q = _math.log_gammainc_pair(k, x)[1]
    q = torch.exp(log_q)
    c = torch.where(
        k < _math.GAMMAINC_SWITCH, torch.ones_like(k), torch.full_like(k, _EXCESS_SPLIT_LARGE_A)
    )
    split = k + c * torch.sqrt(k) + 1
    steps = _math.GAMMAINCC_CF_STEPS.get(x.dtype, 48)
    far = q * (1 - _excess_delta(k, torch.maximum(x, split), steps))
    near = density - (x - k) * q
    return torch.where(x <= split, near, far)


# Terms of the series of the gamma deficit below the mean, by dtype: it is used where its
# last term falls below the dtype's epsilon of the sum.
_DEFICIT_TERMS = {torch.float32: 80, torch.float64: 150}


def gamma_deficit(k: Tensor, x: Tensor) -> Tensor:
    """Return ``E[(x - X)+]`` of ``X ~ Gamma(k, 1)``, every term of the size of the result.

    ``(x - k) P(k, x) + x f(x)``, two positive terms, at or above the mean. Below it, the
    positive series ``sum_{i >= 1} i s_i`` with ``s_i = x^(k + i) e^-x / Gamma(k + i + 1)``
    (``s_0 = x f(x) / k``, ratios ``x / (k + i)``), where it converges within the terms
    of ``_DEFICIT_TERMS``; elsewhere, within a few standard deviations below the mean for a
    large ``k``, the two-term form, whose terms there are within a factor of about
    ``z^2`` of the result.
    """
    log_xf = _log_density_ratio(k, x)
    log_p = _math.log_gammainc_pair(k, x)[0]
    bulk = (x - k) * torch.exp(log_p) + torch.exp(log_xf)
    t = torch.ones_like(x)
    total = torch.zeros_like(x)
    terms = _DEFICIT_TERMS.get(x.dtype, 150)
    for i in range(1, terms + 1):
        t = t * x / (k + i)
        total = total + i * t
    converged = (terms * t) <= torch.finfo(x.dtype).eps * total
    series = torch.exp(log_xf) / k * total
    return torch.where((x < k) & converged, series, bulk.clamp(min=0.0))


class IndependentGamma(DistributionHead):
    r"""Gamma distribution head for positive targets.

    Maps the network output to the shape and scale of an independent gamma distribution
    for every element of the target. It suits positive, right-skewed quantities whose
    spread grows with their level, such as amounts, durations and rainfall, and it is the
    usual GLM family for them.

    Read more in the :ref:`User Guide <heads-gamma>`.

    Parameters
    ----------
    event_shape : int or tuple of int, default=()
        Shape of one target. ``()`` means one scalar target per sample.
    target_scale : float or Tensor of shape event_shape, default=None
        Scale-only standardisation statistic. ``None`` means 1. See
        :meth:`~kleros.layers.DistributionHead.estimate_target_stats_`, which sets it to the mean
        of ``y``.
    min_positive : float, default=1e-6
        Floor of ``scale`` (relative to ``target_scale``) and of ``concentration``.

    Attributes
    ----------
    input_size : int
        Number of raw features the head expects, ``2 * prod(event_shape)``.

    Raises
    ------
    TypeError
        If ``target_loc`` is passed: the head is scale-only.
    ValueError
        If an argument is invalid.

    See Also
    --------
    IndependentWeibull : Closed-form quantiles for positive targets.
    IndependentLogNormal : Heavier right tail.

    Notes
    -----
    The support is :math:`y > 0`. The density of one element is

    .. math::

        p(y) = \frac{y^{k - 1} e^{-y / \theta}}{\Gamma(k) \, \theta^k}

    with :math:`k` = ``concentration`` (``"positive_exp"``, no role) and :math:`\theta` =
    ``scale`` (``"positive"``, role ``"scale"``); ``to_torch`` passes ``rate = 1/scale``.
    Standardisation is scale-only. ``log_prob`` uses the centred form
    :math:`-\log y - k\,\varphi(z/k) + \tfrac12 \log(k / 2\pi) - r(k)` with
    :math:`z = y/\theta`, :math:`\varphi(r) = r - 1 - \log r` and the Stirling remainder
    :math:`r`, so no large terms cancel for large ``k``. The mean is :math:`k\theta` and
    the standard deviation :math:`\sqrt{k}\,\theta`.

    The cdf is the ONNX-safe regularised incomplete gamma function. Quantiles solve
    :math:`F(y) = q` in ``log y`` by six steps of safeguarded Newton from the
    Wilson-Hilferty approximation; above the median, from the root of the right-tail
    asymptote where it lies beyond :math:`2(k + 1)` and, when ``concentration < 1``, also
    where it lies beyond Wilson-Hilferty. The steps stay inside the bracket from
    :math:`\theta (q\,\Gamma(k + 1))^{1/k}` (from :math:`P(k, x) \le x^k / \Gamma(k + 1)`)
    to the Cantelli bound :math:`\theta (k + \sqrt{k}\sqrt{q / (1 - q)})`; each step costs
    one evaluation of the cdf. They reach the accuracy of the cdf, so they meet
    :math:`|F(Q(q)) - q| \le 10^{-4}` (the "special" accuracy tier), and their gradients
    follow the implicit function theorem. Levels below
    ``Q(1e-4)`` underflow float32 when ``concentration < 0.1``.

    ``rsample`` uses torch's implicit reparameterisation, so ``sample`` and ``rsample``
    draw directly; ``transform_noise`` is the ONNX-safe inverse cdf of ``U(0, 1)`` noise
    and agrees with them in distribution, not draw by draw.

    :meth:`~kleros.layers.DistributionHead.kl_divergence` has a closed form between two
    parameter sets of this head, centred so that it stays accurate when they are close.

    :meth:`~kleros.layers.DistributionHead.crps` has the closed form [1]_

    .. math::

        \mathrm{CRPS} = y \, (2 P(k, x) - 1) - k \theta \, (2 P(k + 1, x) - 1)
            - \frac{\theta}{B(\tfrac12, k)}, \qquad x = \frac{y}{\theta}

    with :math:`P` the regularised incomplete gamma function. The library writes it as
    :math:`\theta \, ((x - k)(2 P(k, x) - 1) + 2 x f(x) - 1 / B(\tfrac12, k))` with
    :math:`f` the standard density, which keeps its accuracy at large concentrations
    (6.8e-6 at a relative spread of 0.01 in float32, below the largest change that
    rounding ``y`` to float32 makes, where the formula above is wrong by 2e-2; design
    0011). Its accuracy ends where float32 no longer resolves the spread of ``y``, the same floor
    as ``log_prob``, and its derivative in ``y`` is unreliable for ``y`` below 1e-7 of
    the mean; the gradients in the distribution parameters are not affected.
    :class:`~kleros.losses.CRPSLoss` trains the head with it, as an alternative to the
    likelihood; the gradient of the score in ``y`` is bounded by 1.

    :meth:`~kleros.layers.DistributionHead.entropy` is
    :math:`k + \log \theta + \log \Gamma(k) + (1 - k) \psi(k)`, computed with Stirling's
    series so that the terms of size :math:`k \log k` cancel exactly: float32 keeps
    2e-7 of :math:`\max(1, |h|)` at every concentration.

    :meth:`~kleros.layers.DistributionHead.expected_excess` over a threshold
    :math:`t > 0`, with :math:`x = t / \theta` and :math:`f` the standard density, is

    .. math::

        \mathbb{E}[(Y - t)^+] = \theta \, \big(x f(x) + (k - x) \, Q(k, x)\big),

    two positive terms at or below the mean. Above it the two terms cancel, by a factor
    near :math:`x / k` far in the tail, so beyond :math:`k + c\sqrt{k} + 1` (:math:`c = 1`
    below :math:`k = 300`, 2.5 from there) the library writes it as
    :math:`\theta \, Q(k, x) (1 - \delta)`, with :math:`\delta` the tail of Legendre's
    continued fraction of :math:`\Gamma(k, x)`. The tail means follow Rockafellar and
    Uryasev at the quantile, which first takes two Newton steps on the log of the smaller
    tail mass, since the quantiles meet only :math:`|F(Q(q)) - q| \le 10^{-4}`; below
    :math:`k = 300` they are written as :math:`\theta k \, Q(k + 1, x) / (1 - \alpha)`
    (:math:`P` and :math:`\alpha` for the lower tail) plus a correction that vanishes at
    the exact quantile. Against mpmath, for concentrations from 1e-3 to 1e7: the excess
    to 3e-12 (float64) and 2e-4 (float32, reached at :math:`k = 10^5` from the error of
    :math:`\log Q`), the tail means at levels from 1e-6 to :math:`1 - 10^{-6}` to 3e-14
    and 8e-5. In float32 they lose their accuracy with the other methods where float32
    no longer resolves the spread, beyond a concentration of about 1e12.

    References
    ----------
    .. [1] Scheuerer, M. and Moeller, D. (2015). Probabilistic wind speed forecasting on
       a grid based on ensemble model output statistics. The Annals of Applied
       Statistics, 9(3), 1328-1349. :doi:`10.1214/15-AOAS843`

    Examples
    --------
    >>> import torch
    >>> import kleros
    >>> y = torch.tensor([[1.0], [2.0], [6.0]])
    >>> head = kleros.layers.IndependentGamma(event_shape=1).estimate_target_stats_(y)
    >>> head.target_scale
    tensor([3.])
    >>> # raw is unconstrained; the head applies each constraint, e.g. scale > 0
    >>> params = head(torch.zeros(3, head.input_size))
    >>> head.quantiles(params, (0.1, 0.9)).shape
    torch.Size([3, 1, 2])
    """

    has_kl = True
    has_crps = True
    has_entropy = True
    has_cvar = True

    has_rsample = True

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
        """Declare ``concentration`` and ``scale``, both of shape ``event_shape``.

        ``scale`` (not ``rate``) carries the role ``"scale"``, so standardisation is
        scale-only; ``concentration`` is unitless and uses the log link ``"positive_exp"``.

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
        >>> list(kleros.layers.IndependentGamma().param_specs())
        ['concentration', 'scale']
        """
        e = self.event_shape
        return {
            "concentration": ParamSpec(e, "positive_exp"),
            "scale": ParamSpec(e, "positive", role="scale"),
        }

    def _in_support(self, y: Tensor) -> Tensor:
        return torch.isfinite(y) & (y > 0)

    def _log_prob(self, p: Params, y: Tensor) -> Tensor:
        k, scale = p["concentration"], p["scale"]
        positive = y > 0
        y_safe = torch.where(positive, y, scale)
        # phi(y / (scale k)) from y and scale k directly: y / scale underflows to 0 for a
        # subnormal y, while log y - log(scale k) stays finite.
        lp = (
            -torch.log(y_safe)
            - k * _math.phi_ratio(y_safe, scale * k)
            + 0.5 * torch.log(k / (2 * math.pi))
            - _math.stirling_rem(k)
        )
        return torch.where(positive, lp, torch.full_like(lp, -torch.inf))

    def _cdf(self, p: Params, y: Tensor) -> Tensor:
        k, scale = p["concentration"], p["scale"]
        return _math.gammainc(k, y.clamp(min=0) / scale)

    def _crps(self, p: Params, y: Tensor) -> Tensor:
        # With x = y / scale: x (2 P(k, x) - 1) - k (2 P(k + 1, x) - 1) - 1 / B(1/2, k),
        # and P(k + 1, x) = P(k, x) - x f(x) / k:
        # (x - k) (2 P(k, x) - 1) + 2 x f(x) - 1 / B(1/2, k). Every term is of the order
        # of sqrt(k), as the score is, where the first form subtracts terms of the order
        # of k.
        k, scale = p["concentration"], p["scale"]
        positive = y > 0
        x = (torch.where(positive, y, scale * k) / scale).clamp(min=torch.finfo(y.dtype).tiny)
        odd = 2 * _math.gammainc(k, x) - 1
        log_norm = 0.5 * torch.log(k) - _math.LOG_SQRT_2PI - _math.stirling_rem(k)
        density = torch.exp(log_norm - _scaled_phi(x, k))  # x f(x)
        spread = torch.exp(log_inverse_beta_half(k))
        # Rounding may leave the score a few ulp of the mean below 0, where y is far
        # below a mean that the distribution almost never reaches (the smallest k).
        inside = (scale * ((x - k) * odd + 2 * density - spread)).clamp(min=0)
        # At or below 0 the score is the distance to 0 plus the score at 0.
        outside = (scale * (k - spread)).clamp(min=0) - y
        return torch.where(positive, inside, outside)

    def _normal_score(self, p: Params, y: Tensor) -> Tensor:
        k, scale = p["concentration"], p["scale"]
        positive = y > 0
        x = torch.where(positive, y, scale) / scale
        log_f, log_s = _math.log_gammainc_pair(k, x)
        z = _math.ndtri_log(log_f, log_s)
        return torch.where(positive, z, torch.full_like(z, -torch.inf))

    def _from_normal_score(self, p: Params, w: Tensor) -> Tensor:
        # Safeguarded Newton on u = log x, between P(x) <= x^k / Gamma(k + 1) below and the
        # sub-gamma bound Q(k + sqrt(2 k t) + t) <= exp(-t) above. g compares the smaller
        # tail of the target, log Phi(w) or log Phi(-w), so both tails keep their digits;
        # its slope is x f(x) / F(x) (or / (1 - F(x))), from the log density.
        k, scale = p["concentration"], p["scale"]
        log_q, log_r = _math.log_ndtr_safe(w), _math.log_ndtr_safe(-w)
        lower = w < 0
        tiny = math.log(torch.finfo(w.dtype).tiny)
        lgk = _math.lgamma(k)
        log_lo = ((log_q + lgk + torch.log(k)) / k).clamp(min=tiny)
        t = -log_r
        log_hi = torch.log(k + torch.sqrt(2 * k * t) + t)
        log_lo = torch.minimum(log_lo, log_hi)
        # Start: Wilson-Hilferty, or the lower bound where that is not positive.
        c = 1 - 1 / (9 * k) + w / (3 * torch.sqrt(k))
        start = torch.where(c > 0, torch.log(k) + 3 * torch.log(c.clamp(min=1e-30)), log_lo)

        def fn(u: Tensor) -> tuple[Tensor, Tensor]:
            x = torch.exp(u)
            log_f, log_s = _math.log_gammainc_pair(k, x)
            log_xf = k * u - x - lgk  # log(x f(x))
            g = torch.where(lower, log_f - log_q, log_r - log_s)
            slope = torch.exp(log_xf - torch.where(lower, log_f, log_s))
            return g, slope

        log_x = _math.newton_bisect(fn, log_lo, log_hi, start, SCORE_STEPS)
        return scale * torch.exp(log_x)

    def _entropy(self, p: Params) -> Tensor:
        # k + log scale + lgamma(k) + (1 - k) digamma(k), with Stirling's formula for both:
        # log scale + (1 + log(2 pi k)) / 2 + rem(k) - 1/(2k) + (1 - k) rem'(k), where
        # the terms of size k log k cancel exactly (design 0027).
        k = p["concentration"]
        return (
            torch.log(p["scale"])
            + 0.5 * (1 + torch.log(2 * math.pi * k))
            + _math.stirling_rem(k)
            - 0.5 / k
            + (1 - k) * _math.stirling_rem_derivative_safe(k)
        )

    def _expected_excess(self, p: Params, k: Tensor) -> Tensor:
        a, scale = p["concentration"], p["scale"]
        positive = k > 0
        info = torch.finfo(k.dtype)
        x = (torch.where(positive, k, scale * a) / scale).clamp(min=info.tiny, max=info.max / 4)
        inside = scale * gamma_excess(a, x)
        return torch.where(positive, inside, a * scale - k)

    def _expected_deficit(self, p: Params, k: Tensor) -> Tensor:
        # scale E[(x - X)+] of the standard gamma, x = k / scale: gamma_deficit.
        a, scale = p["concentration"], p["scale"]
        positive = k > 0
        info = torch.finfo(k.dtype)
        x = (torch.where(positive, k, scale * a) / scale).clamp(min=info.tiny, max=info.max / 4)
        return torch.where(positive, scale * gamma_deficit(a, x), torch.zeros_like(k))

    def _tail_means(self, p: Params, levels: list[float], upper: bool) -> Tensor:
        # Rockafellar-Uryasev at a point x near the quantile, whose error enters to second
        # order. The quantiles meet only |F(Q(q)) - q| <= 1e-4, so far in a tail x first
        # takes Newton steps on the log of the smaller tail mass, which log_gammainc_pair
        # gives with relative accuracy (design 0027). Below k = 300, as the integral of
        # y f(y) over the tail plus a correction that vanishes at the quantile:
        # scale k Q(k + 1, x) / (1 - level) - scale x (Q(k, x) / (1 - level) - 1) for the
        # upper tail, the same with P and level for the lower one; the first term is
        # positive. From k = 300, where float32 rounds k + 1 to k and loses the shift of
        # the tail, the plain form q + excess / (1 - level) and q - deficit / level.
        a, scale = p["concentration"][..., None], p["scale"][..., None]
        x = self._quantiles(p, levels) / scale
        mass = [math.log1p(-lv) if upper else math.log(lv) for lv in levels]
        log_mass = torch.tensor(mass, dtype=x.dtype, device=x.device)
        ak = a.expand_as(x)
        # The steps solve for the smaller tail, whose log keeps its digits near 0 and 1.
        right = [lv > 0.5 for lv in levels]
        small_mass = [
            math.log1p(-lv) if r else math.log(lv) for lv, r in zip(levels, right, strict=True)
        ]
        log_small = torch.tensor(small_mass, dtype=x.dtype, device=x.device)
        is_right = torch.tensor(right, device=x.device)
        # d log(tail) / d log x = -x f(x) / Q for the right tail, x f(x) / P for the left.
        sign = torch.where(is_right, -1.0, 1.0).to(x.dtype)
        # A step moves log x by at most 8 standard deviations of log X, about 1 / sqrt(k),
        # or by 1: where float32 cannot resolve the spread, x stays near the quantile.
        reach = (8 / torch.sqrt(ak)).clamp(max=1.0)
        tiny = torch.finfo(x.dtype).tiny
        for _ in range(TAIL_MEAN_STEPS):
            x = x.clamp(min=tiny)
            log_p, log_q = _math.log_gammainc_pair(ak, x)
            log_tail = torch.where(is_right, log_q, log_p)
            slope = sign * torch.exp(_log_density_ratio(ak, x) - log_tail)
            step = (log_small - log_tail) / slope
            x = x * torch.exp(torch.maximum(torch.minimum(step, reach), -reach))
        x = x.clamp(min=tiny)
        log_p, log_q = _math.log_gammainc_pair(ak, x)
        # Below k = 300. The correction from the smaller tail too: with
        # r = tail(x) / mass - 1 of that tail, it is -x r on the same side and x r s / m
        # on the other, s and m the masses of the smaller and of the requested tail
        # (P - level = (1 - level) - Q).
        log_k1 = _math.log_gammainc_pair(a + 1, x)[1 if upper else 0]
        r = _math.expm1(torch.where(is_right, log_q, log_p) - log_small)
        factor = [
            -1.0 if rt == upper else (1 - lv if rt else lv) / (1 - lv if upper else lv)
            for lv, rt in zip(levels, right, strict=True)
        ]
        f = torch.tensor(factor, dtype=x.dtype, device=x.device)
        integral = torch.exp(torch.log(a) + log_k1 - log_mass) + x * r * f
        # From k = 300: the excess, or the deficit x f(x) + (x - k) P(k, x), whose terms
        # cancel by about z^2 at z standard deviations below the mean.
        inv = torch.tensor(
            [1 / (1 - lv) if upper else 1 / lv for lv in levels], dtype=x.dtype, device=x.device
        )
        if upper:
            plain = x + gamma_excess(ak, x, log_q) * inv
        else:
            deficit = torch.exp(_log_density_ratio(ak, x)) + (x - ak) * torch.exp(log_p)
            plain = x - deficit * inv
        # A quantile below the smallest normal number was raised to it, which leaves a
        # correction of that size and either sign: a mean of positive outcomes is >= 0.
        out = torch.where(ak < _math.GAMMAINC_SWITCH, integral, plain).clamp(min=0.0)
        return scale * out

    def _mean(self, p: Params) -> Tensor:
        return p["concentration"] * p["scale"]

    def _stddev(self, p: Params) -> Tensor:
        return torch.sqrt(p["concentration"]) * p["scale"]

    def _quantile_at(self, p: Params, q: Tensor, z: Tensor | None = None) -> Tensor:
        """Solve the cdf in ``log y`` at levels ``q`` that broadcast against ``p[..., None]``.

        ``z``, the normal quantiles of ``q`` for the start, is computed in the graph unless
        given.
        """
        return gamma_quantile_at(p["concentration"][..., None], p["scale"][..., None], q, z)

    def _quantiles(self, p: Params, levels: list[float]) -> Tensor:
        ref = p["scale"]
        q = torch.tensor(levels, dtype=ref.dtype, device=ref.device)
        return self._quantile_at(p, q, _math.normal_quantiles(levels, ref))

    def _safe_value(self, p: Params) -> Tensor:
        return p["concentration"] * p["scale"]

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
        return _math.levels_last(self._quantile_at, p, p["scale"], noise)

    def _sample_direct(
        self, p: Params, sample_shape: Sequence[int], generator: torch.Generator | None
    ) -> Tensor | None:
        p, _ = self._check_params(p)
        gamma = torch.distributions.Gamma(p["concentration"], 1 / p["scale"])
        return gamma.rsample(torch.Size(sample_shape), generator=generator)

    def _to_support(self, y: Tensor) -> Tensor:
        # A positive support: draws that round to 0 or overflow stay inside.
        return _math.clamp_positive(y)

    def _to_torch(self, p: Params) -> torch.distributions.Distribution:
        return torch.distributions.Gamma(p["concentration"], 1 / p["scale"])

    def _kl(self, p: Params, q: Params) -> Tensor:
        # B(a2, a1) + a1 phi(t1 / t2) + (a1 - a2) log(t1 / t2), with B the centred Bregman
        # divergence of lgamma: no difference of large lgamma terms.
        a1, a2 = p["concentration"], q["concentration"]
        t1, t2 = p["scale"], q["scale"]
        log_r = torch.log(t1) - torch.log(t2)
        return _math.lgamma_bregman(a2, a1) + a1 * _math.phi_ratio(t1, t2) + (a1 - a2) * log_r
