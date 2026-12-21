"""Weibull distribution head."""

import math
from collections.abc import Sequence

import torch
from torch import Tensor

from kleros import _math
from kleros._typing import Noise, Params
from kleros.layers.heads._base import DistributionHead, ParamSpec

__all__ = ["IndependentWeibull"]


def _scaled_exp(scale: Tensor, t: Tensor) -> Tensor:
    """Return ``scale * exp(t)``, finite wherever the product is.

    The product keeps two roundings; where ``exp(t)`` would overflow or underflow
    (``|t| > 80``), ``exp(log(scale) + t)`` takes over, whose rounding grows with the
    exponent but which no longer meets an infinite or zero factor.
    """
    far = t.abs() > 80
    near = torch.where(far, torch.zeros_like(t), t)
    return torch.where(far, torch.exp(torch.log(scale) + t), scale * torch.exp(near))


# Below this log u the expected excess takes P(a, u) = u^a / Gamma(1 + a): the next term,
# a u / (a + 1), is below 1e-26 of it (design 0027).
_LOG_U_TINY = -60.0


# ---------------------------------------------------------------------- CRPS (design 0026)

# The score is scale * S with a = 1/k, z = y / scale, u = z^k; below u = U0 a power series,
# above it an integral from U0 to u, every term of the order of a (design 0026).
_U0 = 0.5
_LOG_U0 = math.log(_U0)
_LOG2 = math.log(2.0)
# Above log u = 6, Q(a, u) < 1e-120 for every a at which Gamma(1 + a) is a float32: it is
# set to 0, so that exp(log u) never overflows.
_CAP_T = 6.0
# Terms of the series in x <= 2 (T, the lower incomplete gamma and a L): the next term of
# the slowest, 2^n / n!, is below 1e-21 at n = 30.
_TERMS = 30
# Steps of Legendre's continued fraction of Gamma(a, x) for x >= 2 and a <= 1, by dtype:
# against scipy, 20 steps reach 5e-10 at x = 2 and 48 reach 1e-14.
_CF_STEPS = {torch.float32: 20, torch.float64: 48}
_LOG_X_CF = math.log(2.0)
# Up to this a = 1/k, Gamma(1 + a) Q(a, x) uses its small-a forms.
_A_SMALL = 1.0
# (-1)^n (2^n - 2) / n!, n >= 2: the coefficients of (1 - e^-w)^2.
_SQUARE_COEFFS = tuple((-1) ** n * (2**n - 2) / math.factorial(n) for n in range(2, _TERMS + 2))
# Gamma(a, 1/2) and Gamma(a, 1) for a in [0, 1], Chebyshev series of degree 12 in 2a - 1,
# fitted once to mpmath (relative error 2e-15). Both are entire in a; they are the
# constants that a series in x reaches only with cancellation.
_GAMMA_HALF = (
    0.572735255027513,
    0.022880642316422728,
    0.010366772359469692,
    0.0004950653973972729,
    4.992393464131179e-05,
    2.815582053762055e-06,
    1.754646192914527e-07,
    9.15136107918576e-09,
    4.572459376940029e-10,
    2.096457195877887e-11,
    9.057541041976527e-13,
    3.678040777926456e-14,
    1.6397140056002313e-15,
)
_GAMMA_ONE = (
    0.2861731712420475,
    0.07362130999322541,
    0.007412878979324402,
    0.0006234896519299999,
    4.546483410918277e-05,
    2.944501220087253e-06,
    1.7227117979784062e-07,
    9.22056090881294e-09,
    4.559133295248904e-10,
    2.0987696623355243e-11,
    9.053185551649151e-13,
    3.6788947956377065e-14,
    1.503071171800212e-15,
)
# lgamma(1 + a) from its zeta series up to this a (40 terms, 1e-12 at a = 1/2).
_LGAMMA1P_SERIES_UPTO = 0.5
_LGAMMA1P_COEFFS = _math._lgamma1p_series()


def _lgamma1p(a: Tensor, *, served: bool = False) -> Tensor:
    """Return ``lgamma(1 + a)`` with relative accuracy for small ``a``.

    The zeta series up to ``a = 1/2``; ``torch.lgamma(1 + a)`` above, where the value is
    not small, or the ONNX-safe :func:`~kleros._math.lgamma` when ``served``. Below,
    ``1 + a`` would be rounded first (6e-4 of the value at ``a = 1e-4`` in float32).
    """
    small = a <= _LGAMMA1P_SERIES_UPTO
    s = torch.where(small, a, torch.full_like(a, _LGAMMA1P_SERIES_UPTO))
    poly = torch.zeros_like(s)
    for c in reversed(_LGAMMA1P_COEFFS):
        poly = c + s * poly
    series = s * (-_math.EULER_GAMMA + s * poly)
    big = torch.where(small, torch.ones_like(a), a)
    above = _math.lgamma(1 + big) if served else torch.lgamma(1 + big)
    return torch.where(small, series, above)


def _expm1(x: Tensor) -> Tensor:
    """Return ``exp(x) - 1`` whose gradient stays accurate for very negative ``x``.

    torch's backward of ``expm1`` is ``grad * (result + 1)``, which is 0 where the result
    rounds to -1 (below about -17 in float32). Below -1, ``exp(x) - 1`` has no
    cancellation and its gradient is ``exp(x)``.
    """
    low = x < -1
    minus_one = -torch.ones_like(x)
    return torch.where(
        low,
        torch.exp(torch.where(low, x, minus_one)) - 1,
        torch.expm1(torch.where(low, minus_one, x)),
    )


def _t_series(a: Tensor, x: Tensor) -> Tensor:
    """Return ``T(a, x) = sum_{n>=1} (-x)^n / (n! (a + n))`` for ``x <= 2``."""
    c = torch.ones_like(x)
    total = torch.zeros_like(x)
    for n in range(1, _TERMS + 1):
        c = c * (-x / n)
        total = total + c / (a + n)
    return total


def _lower_a(a: Tensor, log_x: Tensor) -> Tensor:
    """Return ``a gamma(a, x) = Gamma(1 + a) P(a, x)`` for ``x <= 2``, from ``log x``.

    ``x^a e^-x sum_j x^j / ((a + 1) ... (a + j))``: positive terms, no Gamma function.
    """
    x = torch.exp(log_x)
    term = torch.ones_like(x)
    total = torch.ones_like(x)
    for j in range(1, _TERMS + 1):
        term = term * x / (a + j)
        total = total + term
    return torch.exp(a * log_x - x) * total


def _continued_fraction(a: Tensor, x: Tensor) -> Tensor:
    """Return ``h`` of Legendre's continued fraction ``Gamma(a, x) = x^a e^-x h``.

    Modified Lentz, a fixed number of steps by dtype; for ``x >= 2``.
    """
    tiny = torch.finfo(x.dtype).tiny * 1e10
    b = x + 1 - a
    c = torch.full_like(b, 1 / tiny)
    d = 1 / b
    h = d
    for i in range(1, _CF_STEPS.get(x.dtype, 48) + 1):
        an = -i * (i - a)
        b = b + 2
        d = an * d + b
        d = torch.where(d.abs() < tiny, torch.full_like(d, tiny), d)
        c = b + an / c
        c = torch.where(c.abs() < tiny, torch.full_like(c, tiny), c)
        d = 1 / d
        h = h * d * c
    return h


def _clenshaw(coeffs: tuple[float, ...], a: Tensor) -> Tensor:
    """Return the Chebyshev series ``coeffs`` at ``2a - 1``, for ``a`` in ``[0, 1]``."""
    s = 2 * a - 1
    b1 = torch.zeros_like(a)
    b2 = torch.zeros_like(a)
    for c in reversed(coeffs[1:]):
        b1, b2 = 2 * s * b1 - b2 + c, b1
    return s * b1 - b2 + coeffs[0]


def _upper_small_x(a: Tensor, log_x: Tensor) -> Tensor:
    """Return ``Gamma(1 + a) Q(a, x)`` for ``a <= 1`` and ``x <= 1``, from ``log x``.

    ``a Gamma(a, 1) - expm1(a log x) + a (T(a, 1) - x^a T(a, x))``, the integral from
    ``x`` to 1 by the alternating series ``T``: every term is of the order of ``a``, and
    ``x`` itself may underflow.
    """
    x_a = torch.exp(a * log_x)
    one = torch.ones_like(log_x)
    return (
        a * _clenshaw(_GAMMA_ONE, a)
        - _expm1(a * log_x)
        + a * (_t_series(a, one) - x_a * _t_series(a, torch.exp(log_x)))
    )


def _upper_cf(a: Tensor, log_x: Tensor) -> Tensor:
    """Return ``a Gamma(a, x)`` for ``a <= 1`` and ``x >= 2``, ``log x`` capped at 6."""
    beyond = log_x > _CAP_T
    lb = torch.where(beyond, torch.full_like(log_x, _CAP_T), log_x)
    xb = torch.exp(lb)
    return a * torch.exp(a * lb - xb) * _continued_fraction(a, xb)


def _upper_a(a: Tensor, log_x: Tensor, g1: Tensor) -> Tensor:
    """Return ``Gamma(1 + a) Q(a, x)`` for ``x <= 1`` and any ``a`` (``g1 = Gamma(1 + a)``).

    The small-``a`` form up to ``a = 1``; above, ``Gamma(1 + a) - a gamma(a, x)``, where
    ``P(a, x) <= P(1, 1) = 0.63``.
    """
    small = a <= _A_SMALL
    a_s = torch.where(small, a, torch.full_like(a, _A_SMALL))
    return torch.where(small, _upper_small_x(a_s, log_x), g1 - _lower_a(a, log_x))


def _a_l_series(a: Tensor, log_u: Tensor, log_z: Tensor) -> Tensor:
    """Return ``a L(a, u) = z a sum_{n>=2} c_n u^n / (n + a)`` for ``u <= 1/2``.

    ``L(a, u)`` is the integral of ``(1 - e^-w)^2 w^(a - 1)`` from 0 to ``u``, and
    ``z = u^a``.
    """
    u = torch.exp(log_u)
    total = torch.zeros_like(u)
    for i in range(len(_SQUARE_COEFFS) - 1, -1, -1):  # Horner in u, n = i + 2
        total = total * u + _SQUARE_COEFFS[i] / (i + 2 + a)
    return torch.exp(log_z) * a * total * u * u


def _crps_log_ratio(y: Tensor, scale: Tensor) -> Tensor:
    """Return ``log(y / scale)``, from ``log1p((y - scale) / scale)`` above ``scale / 2``.

    There ``y - scale`` is exact (Sterbenz), so ``k log z`` keeps the relative accuracy of
    the difference for large ``k``; ``log y - log scale`` below, where the ratio may
    underflow.
    """
    near = y >= 0.5 * scale
    d = torch.where(near, (y - scale) / scale, torch.zeros_like(y))
    return torch.where(near, torch.log1p(d), torch.log(y) - torch.log(scale))


def _weibull_crps(scale: Tensor, k: Tensor, y: Tensor) -> Tensor:
    """Return the CRPS of ``Weibull(scale, k)`` at ``y``, centred (training path).

    ``scale * S`` with ``a = 1/k``, ``z = y / scale``, ``u = z^k``. Up to ``u = 1/2``,
    ``S = a L(a, u) + 2^-a Gamma(1 + a) Q(a, 2u)``; above, where the ``Q(a, 2u)`` terms
    cancel exactly,
    ``S = a L(a, 1/2) + (z - 2^-a) - 2 Gamma(1 + a) (P(a, u) - P(a, 1/2))
    + 2^-a Gamma(1 + a) Q(a, 1)``. Every term is of the order of ``a``, the relative
    spread, for large ``k``. At or below 0, ``scale 2^-a Gamma(1 + a) - y``.
    """
    a = 1 / k
    positive = y > 0
    ys = torch.where(positive, y, scale)
    log_z = _crps_log_ratio(ys, scale)
    t = k * log_z  # log u
    lg = _lgamma1p(a)
    g1 = torch.exp(lg)  # Gamma(1 + a), the mean / scale
    at_zero = torch.exp(lg - a * _LOG2)  # 2^-a Gamma(1 + a), the score at 0 / scale
    small = a <= _A_SMALL
    a_s = torch.where(small, a, torch.full_like(a, _A_SMALL))
    a_log_u0 = a * _LOG_U0
    log_u0 = torch.full_like(a, _LOG_U0)
    lp0 = _lower_a(a, log_u0)  # Gamma(1 + a) P(a, u0)
    # Gamma(1 + a) Q(a, u0) and Gamma(1 + a) Q(a, 2 u0): Chebyshev series for a <= 1.
    uq0 = torch.where(small, a_s * _clenshaw(_GAMMA_HALF, a_s), g1 - lp0)
    uq1 = torch.where(
        small, a_s * _clenshaw(_GAMMA_ONE, a_s), g1 - _lower_a(a, torch.zeros_like(a))
    )
    a_l0 = _a_l_series(a, log_u0, a_log_u0)
    # Below u0: a L(a, u) + 2^-a Gamma(1 + a) Q(a, 2u).
    low = t <= _LOG_U0
    t_low = torch.where(low, t, log_u0)
    lz_low = torch.where(low, log_z, a_log_u0)
    s_low = _a_l_series(a, t_low, lz_low) + torch.exp(-a * _LOG2) * _upper_a(a, t_low + _LOG2, g1)
    # Above u0: z - u0^a from expm1 near u0; far above from z = y / scale directly, since
    # exp(log z) would carry the rounding of log z, eps |log z|.
    t_high = torch.where(low, log_u0 + 1.0, t)
    lz_high = torch.where(low, a_log_u0 + 1.0, log_z)
    gap = lz_high - a_log_u0
    close = gap < 1.0
    z_minus = torch.where(
        close,
        torch.exp(a_log_u0) * _expm1(torch.where(close, gap, torch.zeros_like(gap))),
        torch.where(low, torch.full_like(ys, 3.0), ys / scale) - torch.exp(a_log_u0),
    )
    near = t_high < _LOG_X_CF  # u0 < u < 2
    t_near = torch.where(near, t_high, log_u0)
    t_far = torch.where(near, torch.full_like(t, _LOG_X_CF), t_high)
    # a <= 1, u < 2: (u^a - u0^a) + a (u^a T(u) - u0^a T(u0)); no Gamma(1 + a) at all.
    z_near = torch.exp(torch.where(near, lz_high, a_log_u0))
    diff_small_near = torch.where(near, z_minus, torch.zeros_like(t)) + a_s * (
        z_near * _t_series(a_s, torch.exp(t_near))
        - torch.exp(a_s * _LOG_U0) * _t_series(a_s, torch.full_like(t, _U0))
    )
    # a <= 1, u >= 2: Gamma(1 + a) Q(a, u0) - a Gamma(a, u).
    diff_small_far = uq0 - _upper_cf(a_s, t_far)
    # a > 1, u < 2: a gamma(a, u) - a gamma(a, u0), both positive series.
    diff_big_near = _lower_a(a, t_near) - lp0
    # a > 1, u >= 2: log P and log Q, each from its accurate side.
    beyond = t_far > _CAP_T
    t_cap = torch.where(beyond, torch.full_like(t, _CAP_T), t_far)
    log_p, log_q = _math.log_gammainc_pair(a, torch.exp(t_cap))
    lower_side = (log_p < math.log(0.5)) & ~beyond
    q_u = torch.where(beyond, torch.zeros_like(t), torch.exp(log_q))
    diff_big_far = torch.where(lower_side, g1 * torch.exp(log_p) - lp0, uq0 - g1 * q_u)
    diff = torch.where(
        small,
        torch.where(near, diff_small_near, diff_small_far),
        torch.where(near, diff_big_near, diff_big_far),
    )
    s_high = a_l0 + z_minus - 2 * diff + torch.exp(-a * _LOG2) * uq1
    s = torch.where(low, s_low, s_high)
    # Rounding can leave a few ulp below 0 only where the score is about 0.
    inside = scale * s.clamp(min=0)
    outside = scale * at_zero - y
    return torch.where(positive, inside, outside)


class IndependentWeibull(DistributionHead):
    r"""Weibull distribution head for positive targets.

    Maps the network output to the scale and shape of an independent Weibull distribution
    for every element of the target. It is the standard model of lifetimes and waiting
    times: a shape below 1 means early failures, above 1 wear-out, and 1 the exponential
    distribution.

    Read more in the :ref:`User Guide <heads-weibull>`.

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
        If ``event_shape``, ``min_positive`` or ``target_scale`` is invalid.

    See Also
    --------
    IndependentGamma : Another flexible family for positive targets.
    IndependentLogNormal : Heavier right tail, multiplicative errors.

    Notes
    -----
    The support is :math:`y > 0`. The density of one element is

    .. math::

        p(y) = \frac{k}{\lambda} z^{k - 1} e^{-z^k}, \qquad z = \frac{y}{\lambda}

    with :math:`\lambda` = ``scale`` (``"positive"``, role ``"scale"``) and :math:`k` =
    ``concentration`` (``"positive_exp"``, no role). Standardisation is scale-only: ``y``
    and ``scale`` are divided by ``target_scale``. The cdf is :math:`1 - e^{-z^k}`, computed
    with an ONNX-safe ``expm1`` so the lower tail keeps relative accuracy. Quantiles are
    closed form, :math:`\lambda (-\log(1 - q))^{1/k}`, finite wherever the quantile is
    (in log space where the power alone would overflow). The mean is
    :math:`\lambda \Gamma(1 + 1/k)` and the standard deviation
    :math:`\lambda \sqrt{\Gamma(1 + 2/k) - \Gamma(1 + 1/k)^2}`, computed without
    cancellation for large ``k`` (relative error below 3e-6 in float32). Samples are
    :math:`\lambda E^{1/k}` with a standard exponential :math:`E`, so ``rsample`` is
    available.

    :meth:`~kleros.layers.DistributionHead.kl_divergence` has a closed form between two
    parameter sets of this head, centred so that it stays accurate when they are close.

    :meth:`~kleros.layers.DistributionHead.crps` has the closed form [1]_

    .. math::

        \mathrm{CRPS} = y \, (2F(y) - 1) - 2 \lambda \Gamma(1 + a) P(1 + a, u)
            + \lambda \Gamma(1 + a) \, 2^{-a}, \qquad a = \frac{1}{k}, \;
            u = \Big(\frac{y}{\lambda}\Big)^k

    with :math:`P` the regularised incomplete gamma function. Its terms are of the
    size of ``y`` and of the mean while the score is of the size of the spread, so
    the library writes it as :math:`\lambda S` with the integral of :math:`F^2` and
    :math:`(1 - F)^2` in :math:`w = (x / \lambda)^k`: a power series up to
    :math:`u = 1/2`, and above it an integral over :math:`[1/2, u]` in which every
    term is of the order of :math:`a`. Its float32 error is below 2e-6 of the score
    for concentrations from 0.1 to 1e6, where the formula above is wrong by 3e-2 at
    ``concentration = 1e4``; it costs about 100 times the NLL. Two limits: the
    gradient in ``scale`` loses digits for targets far above the mean at small
    concentrations (4e-2 of a thousandth of the spread at ``concentration = 0.1``),
    and below a concentration of 0.03 the factor :math:`\Gamma(1 + 1/k)` overflows
    float32 whatever the scale (0.006 in float64), so the score is not finite there.
    :class:`~kleros.losses.CRPSLoss` trains the head with it, as an alternative to
    the likelihood; the gradient of the score in ``y`` is bounded by 1.

    :meth:`~kleros.layers.DistributionHead.entropy` is
    :math:`\gamma (1 - 1/k) + \log(\lambda / k) + 1`.

    :meth:`~kleros.layers.DistributionHead.expected_excess` over a threshold
    :math:`t > 0` is :math:`\lambda \Gamma(1 + a) \, Q(a, (t / \lambda)^k)` with
    :math:`a = 1/k` and :math:`Q` the regularised upper incomplete gamma function, and the
    tail means beyond and below the quantile at level :math:`\alpha` are

    .. math::

        \frac{\lambda \Gamma(1 + a) \, Q(1 + a, u_\alpha)}{1 - \alpha}, \qquad
        \frac{\lambda \Gamma(1 + a) \, P(1 + a, u_\alpha)}{\alpha}, \qquad
        u_\alpha = -\log(1 - \alpha),

    each one positive term formed in log space, so neither tail underflows before the
    division by its mass. Against mpmath, for concentrations from 0.05 to 1e6 and levels
    from 1e-6 to :math:`1 - 10^{-6}`, the error is 2e-12 (float64) and 2e-5 (float32)
    of the value wherever it is a normal float.

    References
    ----------
    .. [1] Jordan, A., Krüger, F. and Lerch, S. (2019). Evaluating probabilistic
       forecasts with scoringRules. *Journal of Statistical Software* 90(12).
       :doi:`10.18637/jss.v090.i12`

    Examples
    --------
    >>> import torch
    >>> import kleros
    >>> y = torch.tensor([[1.0], [2.0], [3.0]])
    >>> head = kleros.layers.IndependentWeibull(event_shape=1).estimate_target_stats_(y)
    >>> head.target_scale
    tensor([2.])
    >>> # raw is unconstrained; the head applies each constraint, e.g. scale > 0
    >>> params = head(torch.zeros(3, head.input_size))
    >>> head.quantiles(params, (0.5, 0.9)).shape
    torch.Size([3, 1, 2])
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
        target_scale: float | Tensor | None = None,
        min_positive: float = 1e-6,
    ) -> None:
        super().__init__(
            event_shape=event_shape, target_scale=target_scale, min_positive=min_positive
        )

    def param_specs(self) -> dict[str, ParamSpec]:
        """Declare ``scale`` and ``concentration``, both of shape ``event_shape``.

        ``scale`` has role ``"scale"``, so standardisation is scale-only;
        ``concentration`` is unitless and uses the log link ``"positive_exp"``.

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
        >>> list(kleros.layers.IndependentWeibull().param_specs())
        ['scale', 'concentration']
        """
        e = self.event_shape
        return {
            "scale": ParamSpec(e, "positive", role="scale"),
            "concentration": ParamSpec(e, "positive_exp"),
        }

    def _in_support(self, y: Tensor) -> Tensor:
        return torch.isfinite(y) & (y > 0)

    @staticmethod
    def _log_ratio(y: Tensor, scale: Tensor) -> Tensor:
        """Return ``log(y / scale)``, also where ``y / scale`` under- or overflows.

        The ratio is more accurate near 1; ``log y - log scale`` takes over where float32
        rounds the ratio to 0 or infinity (``2e-43 / 4e7`` would give ``-inf``).
        """
        ratio = (y / scale).detach()
        info = torch.finfo(ratio.dtype)
        representable = (ratio > info.tiny) & (ratio < info.max)
        diff = torch.log(y) - torch.log(scale)
        # The value of the ratio and the gradient of the difference: through the ratio,
        # the chain rule forms 1 / ratio, which overflows float32 for a ratio of 1e-16
        # and an upstream gradient of 1e23 although the result is finite. The ratio is
        # computed from y replaced where it is not representable, so that no infinity
        # enters the graph either (0 * inf = NaN).
        safe = torch.where(representable, y, scale) / scale
        accurate = diff + (torch.log(safe) - diff).detach()
        return torch.where(representable, accurate, diff)

    def _log_prob(self, p: Params, y: Tensor) -> Tensor:
        scale, k = p["scale"], p["concentration"]
        positive = y > 0
        log_z = self._log_ratio(torch.where(positive, y, scale), scale)
        lp = torch.log(k) - torch.log(scale) + (k - 1) * log_z - torch.exp(k * log_z)
        return torch.where(positive, lp, torch.full_like(lp, -torch.inf))

    def _cdf(self, p: Params, y: Tensor) -> Tensor:
        scale, k = p["scale"], p["concentration"]
        positive = y > 0
        log_z = self._log_ratio(torch.where(positive, y, scale), scale)
        c = -_math.expm1(-torch.exp(k * log_z))
        return torch.where(positive, c, torch.zeros_like(c))

    def _crps(self, p: Params, y: Tensor) -> Tensor:
        return _weibull_crps(p["scale"], p["concentration"], y)

    def _normal_score(self, p: Params, y: Tensor) -> Tensor:
        scale, k = p["scale"], p["concentration"]
        positive = y > 0
        log_z = self._log_ratio(torch.where(positive, y, scale), scale)
        t = k * log_z
        log_s = -torch.exp(t)  # log(1 - F) = -(y / scale)^k
        # log F = log(1 - exp(-e^t)) = t - e^t / 2 + O(e^2t) far in the lower tail, where
        # e^t underflows to 0 in float32 below t = -103 and log1mexp would give -inf.
        far = t < -20.0
        t_far = torch.where(far, t, torch.full_like(t, -20.0))
        log_f = torch.where(far, t_far - 0.5 * torch.exp(t_far), _math.log1mexp(log_s))
        z = _math.ndtri_log(log_f, log_s)
        return torch.where(positive, z, torch.full_like(z, -torch.inf))

    def _from_normal_score(self, p: Params, w: Tensor) -> Tensor:
        # -log(1 - F): -log1p(-Phi(w)) below the median, -log Phi(-w) above.
        lower = w < 0
        log_f = _math.log_ndtr_safe(w)
        minus_log_s = torch.where(
            lower,
            -_math.log1p(-torch.exp(log_f)),
            -_math.log_ndtr_safe(-w),
        )
        # log(-log1p(-F)) = log F + F/2 + O(F^2) far in the lower tail, where F underflows
        # in float32 while (scale F^(1/k)) is still a normal float.
        far = log_f < -20.0
        log_f_far = torch.where(far, log_f, torch.full_like(log_f, -20.0))
        log_m = torch.where(far, log_f_far + 0.5 * torch.exp(log_f_far), torch.log(minus_log_s))
        return _scaled_exp(p["scale"], log_m / p["concentration"])

    def _entropy(self, p: Params) -> Tensor:
        # gamma (1 - 1/k) + log(scale / k) + 1.
        k = p["concentration"]
        return _math.EULER_GAMMA * (1 - 1 / k) + torch.log(p["scale"] / k) + 1

    def _expected_excess(self, p: Params, k: Tensor) -> Tensor:
        # The integral of exp(-(x / scale)^c) above k, in w = (x / scale)^c:
        # scale Gamma(1 + a) Q(a, u), a = 1/c, u = (k / scale)^c. One positive term, so
        # no cancellation in either tail (design 0027).
        scale, c = p["scale"], p["concentration"]
        a = 1 / c
        positive = k > 0
        ks = torch.where(positive, k, scale)
        t = c * self._log_ratio(ks, scale)  # log u
        lg = _lgamma1p(a, served=True)
        # Below log u = -60, P(a, u) = u^a / Gamma(1 + a) to rounding: from log u, so that
        # u, which underflows float32 from -87, keeps the slope -P(Y > k) in k.
        tiny_u = t < _LOG_U_TINY
        log_p_tiny = a * torch.where(tiny_u, t, torch.full_like(t, _LOG_U_TINY)) - lg
        # Beyond the largest float u, Q(a, u) underflows; capped so that exp stays finite.
        cap = math.log(torch.finfo(ks.dtype).max) - 1
        u = torch.exp(torch.where(tiny_u, torch.full_like(t, _LOG_U_TINY), t).clamp(max=cap))
        log_q = torch.where(tiny_u, _math.log1mexp(log_p_tiny), _math.log_gammainc_pair(a, u)[1])
        inside = scale * torch.exp(lg + log_q)
        return torch.where(positive, inside, self._mean(p) - k)

    def _tail_means(self, p: Params, levels: list[float], upper: bool) -> Tensor:
        # With u = -log(1 - level), the quantile is scale u^a, and the integral of y f(y)
        # beyond it is scale Gamma(1 + a) Q(1 + a, u), below it scale Gamma(1 + a)
        # P(1 + a, u): one positive term per tail, in log space (design 0027).
        scale = p["scale"][..., None]
        a = 1 / p["concentration"][..., None]
        u = torch.tensor([-math.log1p(-q) for q in levels], dtype=a.dtype, device=a.device)
        log_p, log_q = _math.log_gammainc_pair(1 + a, u.expand(a.shape[:-1] + u.shape))
        mass = [math.log1p(-q) if upper else math.log(q) for q in levels]
        log_mass = torch.tensor(mass, dtype=a.dtype, device=a.device)
        lg = _lgamma1p(a, served=True)
        return scale * torch.exp(lg + (log_q if upper else log_p) - log_mass)

    def _mean(self, p: Params) -> Tensor:
        return p["scale"] * _math.weibull_moments(p["concentration"])[0]

    def _stddev(self, p: Params) -> Tensor:
        return p["scale"] * _math.weibull_moments(p["concentration"])[1]

    def _quantiles(self, p: Params, levels: list[float]) -> Tensor:
        scale = p["scale"][..., None]
        log_c = torch.tensor(
            [math.log(-math.log1p(-q)) for q in levels], dtype=scale.dtype, device=scale.device
        )
        return _scaled_exp(scale, log_c / p["concentration"][..., None])

    def _safe_value(self, p: Params) -> Tensor:
        return p["scale"]

    def _draw_noise(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        device: torch.device,
        generator: torch.Generator | None,
    ) -> Noise:
        return torch.empty(shape, dtype=dtype, device=device).exponential_(generator=generator)

    def _transform_noise(self, p: Params, noise: Noise) -> Tensor:
        assert isinstance(noise, Tensor)
        return _scaled_exp(p["scale"], torch.log(noise) / p["concentration"])

    def _to_support(self, y: Tensor) -> Tensor:
        # A positive support: draws that round to 0 or overflow stay inside.
        return _math.clamp_positive(y)

    def _to_torch(self, p: Params) -> torch.distributions.Distribution:
        return torch.distributions.Weibull(p["scale"], p["concentration"])

    def _kl(self, p: Params, q: Params) -> Tensor:
        # With s = k2 / k1 and x = k2 log(l1 / l2) + lgamma(1 + s) (Bauckhage, 2013):
        # (exp(x) - 1 - x) + lgamma(1 + s) - log s - gamma (1 - s), zero at p = q.
        k1, k2 = p["concentration"], q["concentration"]
        s = k2 / k1
        lg = torch.lgamma(1 + s)
        x = k2 * self._log_ratio(p["scale"], q["scale"]) + lg
        return _math.expm1_minus(x) + lg - torch.log(s) - _math.EULER_GAMMA * (1 - s)
