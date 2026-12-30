"""Log-logistic distribution head."""

import math
from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor

from kleros import _math
from kleros._typing import Noise, Params
from kleros.layers.heads._base import DistributionHead, ParamSpec
from kleros.layers.heads.dagum import _heavy_lower_tails
from kleros.layers.heads.weibull import IndependentWeibull, _scaled_exp

__all__ = ["IndependentLogLogistic"]

# tan(x) - x = sum_{n>=2} T_n x^(2n-1), T_n = 2 (4^n - 1) zeta(2n) / pi^(2n): below x = 1/2
# the ratio of consecutive terms is at most (x / (pi/2))^2 = 0.1, so 16 terms reach 1e-17.
_TAN_SERIES_UPTO = 0.5
_TAN_MINUS_X = tuple(2 * (4**n - 1) * _math._zeta(2 * n) / math.pi ** (2 * n) for n in range(2, 18))


def _tan_minus_x(x: Tensor) -> Tensor:
    """Return ``tan(x) - x`` for ``0 <= x < pi/2``, from its Taylor series below ``1/2``.

    There the two terms cancel: at ``x = 1e-2`` the difference is ``3e-5`` of ``x``.
    """
    small = x < _TAN_SERIES_UPTO
    xs = torch.where(small, x, torch.full_like(x, _TAN_SERIES_UPTO))
    x2 = xs * xs
    series = torch.zeros_like(xs)
    for c in reversed(_TAN_MINUS_X):
        series = c + x2 * series
    xb = torch.where(small, torch.ones_like(x), x)
    return torch.where(small, series * x2 * xs, torch.tan(xb) - xb)


def _log_mean_ratio(a: Tensor, ac: Tensor) -> Tensor:
    """Return ``log(pi a / sin(pi a)) = log B(1 + a, 1 - a)``, the mean over the scale.

    ``ac = 1 - a``, passed exactly: as ``a`` approaches 1 the mean grows as ``1 / ac``,
    and ``1 - a`` rounded from ``a`` would carry ``eps / ac`` of relative error. The sine
    is taken from the nearer end for the same reason.
    """
    return torch.log(math.pi * a) - torch.log(torch.sin(math.pi * torch.minimum(a, ac)))


# Below log x = -60, I_x(a, b) is the first term of its series to 1e-26 of the value: the
# next is x (a + b) / (a + 1) times it, with a + b <= 2 here.
_LOG_X_TINY = -60.0


def _log_betainc(a: Tensor, b: Tensor, log_beta: Tensor, log_x: Tensor, log_y: Tensor) -> Tensor:
    """Return ``log I_x(a, b)`` from ``log x`` and ``log y = log(1 - x)``.

    ``log_beta`` is ``log B(a, b)``, which every caller has in closed form. The side of
    ``x`` or ``y`` below 1/2 is the positive series of ``_math.log_betainc_lower``,
    relative however small the value, and below ``x = e^-60`` its first term
    ``x^a y^b / (a B(a, b))`` from ``log x``, so that ``x`` may underflow (a threshold
    below the median of a large ``concentration``); the other side is ``log1mexp`` of the
    mirror, a value above 1/2.
    """
    low = log_x <= -math.log(2.0)
    half = torch.full_like(log_x, 0.5)
    x, y = torch.exp(log_x), torch.exp(log_y)

    def side(
        a: Tensor, b: Tensor, log_x: Tensor, log_y: Tensor, x: Tensor, y: Tensor, use: Tensor
    ) -> Tensor:
        tiny = log_x < _LOG_X_TINY
        series_at = use & ~tiny
        series = _math.log_betainc_lower(
            a, b, torch.where(series_at, x, half), torch.where(series_at, y, half)
        )
        first = a * log_x + b * log_y - torch.log(a) - log_beta
        return torch.where(tiny, first, series)

    direct = side(a, b, log_x, log_y, x, y, low)
    mirror = side(b, a, log_y, log_x, y, x, ~low)
    return torch.where(low, direct, _math.log1mexp(torch.where(low, half.log(), mirror)))


# Terms of the binomial series of (1 - v)^a in _upper_piece: below v = 1/2 they shrink by
# at least 1/2 each, so 60 terms reach 1e-18 of the first.
_PIECE_TERMS = 60


def _upper_piece(a: Tensor, ac: Tensor, c: float) -> Tensor:
    """Return ``int_{1/2}^{1-c} u^a (1 - u)^(-a) du`` for ``0 < c < 1/2``, ``ac = 1 - a``.

    In ``v = 1 - u``, the integral of ``v^(ac - 1) (1 - v)^a`` from ``c`` to 1/2, by the
    binomial series of ``(1 - v)^a``: ``sum_n d_n (2^-(n + ac) - c^(n + ac)) / (n + ac)``
    with ``d_0 = 1`` and ``d_n = d_(n-1) (n - 1 - a) / n < 0``. The first term is
    ``c^ac expm1(ac log(1/(2c))) / ac``, finite as ``ac`` vanishes, where the incomplete
    beta functions of the two ends grow as ``1 / ac`` and cancel; the others are at most
    half of it together.
    """
    log_half, log_c = -math.log(2.0), math.log(c)
    total = torch.exp(ac * log_c) * _math.expm1(ac * (log_half - log_c)) / ac
    d = torch.ones_like(a)
    for n in range(1, _PIECE_TERMS):
        d = d * ((n - 1 - a) / n)
        e = n + ac
        total = total + d * (torch.exp(e * log_half) - torch.exp(e * log_c)) / e
    return total


class IndependentLogLogistic(DistributionHead):
    r"""Log-logistic distribution head for positive targets.

    Maps the network output to the scale and shape of an independent log-logistic
    distribution for every element of the target: ``log y`` follows a logistic
    distribution. It is the third standard family of accelerated failure-time
    models, next to the Weibull and log-normal, and the model of incomes and flows
    whose upper tail decays as a power: :math:`P(Y > y) \sim (y / \alpha)^{-\beta}`.

    Read more in the :ref:`User Guide <heads-loglogistic>`.

    Parameters
    ----------
    event_shape : int or tuple of int, default=()
        Shape of one target. ``()`` means one scalar target per sample.
    target_scale : float or Tensor of shape event_shape, default=None
        Scale-only standardisation statistic. ``None`` means 1. See
        :meth:`~kleros.layers.DistributionHead.estimate_target_stats_`, which sets it to the
        geometric mean of ``y``, an estimate of the median that exists for every
        ``concentration``.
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
    IndependentDagum : A second shape for the lower tail; this head is its ``shape = 1``.
    IndependentWeibull : Lighter, stretched-exponential upper tail.
    IndependentLogNormal : ``log y`` normal instead of logistic; lighter upper tail.

    Notes
    -----
    The support is :math:`y > 0`. The density of one element is

    .. math::

        p(y) = \frac{\beta}{\alpha} \frac{z^{\beta - 1}}{(1 + z^\beta)^2},
        \qquad z = \frac{y}{\alpha}

    with :math:`\alpha` = ``scale`` (``"positive"``, role ``"scale"``), the median, and
    :math:`\beta` = ``concentration`` (``"positive_exp"``, no role), the tail index.
    Standardisation is scale-only: ``y`` and ``scale`` are divided by ``target_scale``,
    which :meth:`~kleros.layers.DistributionHead.estimate_target_stats_` sets to the
    geometric mean of ``y``: ``log y`` is logistic, so its mean estimates
    :math:`\log \alpha`, whatever :math:`\beta`, where the mean of ``y`` may not exist.
    With :math:`t = \beta \log z`, the cdf is :math:`\mathrm{sigmoid}(t)`, relative in
    its lower tail, and the log density :math:`\log \beta - \log y +
    \log \mathrm{sigmoid}(t) + \log \mathrm{sigmoid}(-t)`, relative in either tail.
    Quantiles are closed form, :math:`\alpha \, (q / (1 - q))^{1/\beta}`, with the
    log-odds in Python. Samples are :math:`\alpha e^{L / \beta}` with a standard
    logistic :math:`L`, so ``rsample`` is available.

    With :math:`a = 1/\beta`, the mean :math:`\alpha \pi a / \sin(\pi a)` exists for
    :math:`\beta > 1` and the standard deviation
    :math:`\alpha \sqrt{x (\tan x - x)} / \sin x`, :math:`x = \pi a`, for
    :math:`\beta > 2`. :math:`\tan x - x` comes from its Taylor series below
    :math:`x = 1/2`, where its terms cancel; near :math:`\beta = 2`, :math:`\tan x`
    and :math:`\sin x` come from :math:`\pi/2 - x = \pi(\beta - 2) / (2\beta)`, and
    :math:`1 - a` is formed as :math:`(\beta - 1)/\beta`. Against mpmath, for
    :math:`\beta` from 1.0001 to 1e6, both are within 4e-15 (float64) and 2e-6
    (float32) of the value. Since :math:`\beta` comes from the network, both are
    computed element by element and are ``inf`` where they do not exist, as in
    :class:`torch.distributions.Pareto`. The default summaries are therefore none:
    the quantiles ``p50`` and ``p90`` are served by default.

    :meth:`~kleros.layers.DistributionHead.entropy` is :math:`\log(\alpha / \beta) + 2`.

    :meth:`~kleros.layers.DistributionHead.expected_excess` over a threshold
    :math:`k > 0` is one positive term,
    :math:`\mathrm{mean} \cdot I_{1 - F(k)}(1 - a, a)`, and the tail means beyond and
    below the quantile at level :math:`\ell` are

    .. math::

        \mathrm{mean} \, \frac{I_{1 - \ell}(1 - a, 1 + a)}{1 - \ell}, \qquad
        \mathrm{mean} \, \frac{I_\ell(1 + a, 1 - a)}{\ell},

    with :math:`I` the regularised incomplete beta function, each from the side of its
    argument below 1/2 and in log space, so that a small tail keeps its relative
    accuracy; below :math:`e^{-60}` the argument enters through its log, as the first
    term of the series, so that :math:`F(k)` may underflow. Beyond the median, the
    lower tail is the integral up to 1/2 plus a binomial series from 1/2 to the level,
    finite as :math:`\beta` approaches 1, where
    :math:`1 - I_{1-\ell}(1 - a, 1 + a)` would cancel. Against mpmath, for
    :math:`\beta` from 1.0001 to 1e6 and levels from 1e-6 to :math:`1 - 10^{-6}`, the
    tail means are within 1e-14 (float64) and 5e-6 (float32) of the value, and the
    excess within 1e-12 and 1e-4: its worst is just below the median of a concentrated
    distribution, where it is a hundredth of the mean. Where the mean does not exist
    (:math:`\beta \le 1`), the excess and the upper tail mean are ``inf`` (design
    0031, D2). The lower tail mean stays finite there:
    :math:`\alpha \, B_\ell(1 + a, 1 - a) / \ell`, with :math:`B_\ell` the integral
    itself, whose second parameter :math:`1 - a \le 0` leaves :math:`B(1 + a, 1 - a)`
    infinite. It is the Dagum head's of ``shape`` 1: the positive series up to 1/2,
    then a binomial series to the level whose terms are taken from ``expm1(x)/x``
    where they would cancel, within 2e-14 (float64) and 5e-6 (float32) of mpmath for
    :math:`1/2 < \beta \le 1` and 1e-13 and 1e-5 for :math:`0.01 \le \beta \le 1/2`,
    continuous across :math:`\beta = 1`; ``inf`` where the value exceeds the float
    range (designs 0033, 0045).

    The evaluation (:ref:`evaluation`) rates the head stable to raw outputs of scale 10:
    at scale 30, one row in a thousand has a gradient that is not finite, where
    ``concentration`` reaches 1e34 and ``scale`` its floor. The gradient of the log
    density with respect to ``scale`` is :math:`\beta / \alpha` there, beyond the range
    of float32; the loss itself stays finite.

    The head has no closed-form KL divergence. Its CRPS has a closed form [1]_, but
    the forms found lose their accuracy as :math:`\beta` nears 1 (0.15 in float32 at
    :math:`\beta = 1.001`), so it is not implemented, by decision (``SPEC.md`` §9.5),
    and ``crps`` raises ``NotImplementedError``.

    References
    ----------
    .. [1] Taillardat, M., Mestre, O., Zamo, M. and Naveau, P. (2016). Calibrated
       ensemble forecasts using quantile regression forests and ensemble model output
       statistics. *Monthly Weather Review* 144(6), 2375–2393.
       :doi:`10.1175/MWR-D-15-0260.1`

    Examples
    --------
    >>> import torch
    >>> import kleros
    >>> y = torch.tensor([[1.0], [2.0], [4.0]])
    >>> head = kleros.layers.IndependentLogLogistic(event_shape=1).estimate_target_stats_(y)
    >>> head.target_scale  # the geometric mean of y
    tensor([2.])
    >>> # raw is unconstrained; the head applies each constraint, e.g. scale > 0
    >>> params = head(torch.zeros(3, head.input_size))
    >>> head.quantiles(params, (0.5, 0.9)).shape
    torch.Size([3, 1, 2])
    >>> p = {"scale": torch.ones(2, 1), "concentration": torch.tensor([[0.5], [2.0]])}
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
        >>> list(kleros.layers.IndependentLogLogistic().param_specs())
        ['scale', 'concentration']
        """
        e = self.event_shape
        return {
            "scale": ParamSpec(e, "positive", role="scale"),
            "concentration": ParamSpec(e, "positive_exp"),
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
        >>> kleros.layers.IndependentLogLogistic().default_summaries()
        ()
        """
        return ()

    def _target_moments(self, y64: Tensor, observed: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        # The geometric mean in place of the mean: log y is logistic, so it estimates the
        # median, the scale, and it stays finite where the mean of y does not exist
        # (concentration <= 1). Only the centre is read (scale-only).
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
        lp = torch.log(p["concentration"]) - torch.log(ys) + F.logsigmoid(t) + F.logsigmoid(-t)
        return torch.where(positive, lp, torch.full_like(lp, -torch.inf))

    def _cdf(self, p: Params, y: Tensor) -> Tensor:
        t, positive = self._t(p, y)
        c = torch.sigmoid(t)
        return torch.where(positive, c, torch.zeros_like(c))

    def _entropy(self, p: Params) -> Tensor:
        # log(scale / concentration) + 2.
        return torch.log(p["scale"]) - torch.log(p["concentration"]) + 2

    def _shape(self, p: Params, above: float) -> tuple[Tensor, Tensor, Tensor]:
        """Return ``concentration > above``, ``a = 1/concentration`` and ``1 - a``.

        ``1 - a = (concentration - 1) / concentration``, exact where it is small.
        Where the moment does not exist a stand-in ``concentration = 2 above`` keeps
        every branch finite, so that the gradient of the elements whose value is
        ``inf`` is 0, not NaN.
        """
        beta = p["concentration"]
        exists = beta > above
        safe = torch.where(exists, beta, torch.full_like(beta, 2.0 * above))
        return exists, 1 / safe, (safe - 1) / safe

    def _log_mean(self, p: Params) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Return where the mean exists, ``a``, ``1 - a`` and ``log B(1 + a, 1 - a)``."""
        exists, a, ac = self._shape(p, 1.0)
        return exists, a, ac, _log_mean_ratio(a, ac)

    def _mean(self, p: Params) -> Tensor:
        exists, _, _, log_ratio = self._log_mean(p)
        mean = p["scale"] * torch.exp(log_ratio)
        return torch.where(exists, mean, torch.full_like(mean, torch.inf))

    def _stddev(self, p: Params) -> Tensor:
        exists, a, _ = self._shape(p, 2.0)
        beta = 1 / a
        x = math.pi * a
        # Near concentration 2, x nears pi/2: tan x and sin x from d = pi/2 - x, formed
        # exactly as pi (beta - 2) / (2 beta), since x rounded would carry eps / d.
        far = x > math.pi / 4
        d = torch.where(far, math.pi * (beta - 2) / (2 * beta), torch.full_like(x, 1.0))
        tan_x = torch.where(far, 1 / torch.tan(d), torch.tan(torch.where(far, 0.5, x)))
        sin_x = torch.where(far, torch.cos(d), torch.sin(x))
        small = torch.where(far, torch.full_like(x, 0.25), x)
        tan_minus_x = torch.where(far, tan_x - x, _tan_minus_x(small))
        sd = p["scale"] * torch.sqrt(x * tan_minus_x) / sin_x
        return torch.where(exists, sd, torch.full_like(sd, torch.inf))

    def _expected_excess(self, p: Params, k: Tensor) -> Tensor:
        # The integral of 1 - F above k, in s = 1 - F: mean * I_{1-F(k)}(1 - a, a), one
        # positive term (design 0031, D3), with B(1 - a, a) = pi / sin(pi a). k <= 0:
        # mean - k.
        exists, a, ac, log_ratio = self._log_mean(p)
        t, positive = self._t(p, k)
        log_beta = math.log(math.pi) - torch.log(torch.sin(math.pi * torch.minimum(a, ac)))
        # logsigmoid, not -softplus: torch.nn.functional.softplus returns t itself above
        # t = 20, which drops e^-t, the whole of log(1 - F) relative to its size.
        log_i = _log_betainc(ac, a, log_beta, F.logsigmoid(-t), F.logsigmoid(t))
        log_mean = torch.log(p["scale"]) + log_ratio
        out = torch.where(positive, torch.exp(log_mean + log_i), torch.exp(log_mean) - k)
        return torch.where(exists, out, torch.full_like(out, torch.inf))

    def _tail_means(self, p: Params, levels: list[float], upper: bool) -> Tensor:
        # The integral of the quantile function over a tail is a beta integral:
        # mean * I_{1-l}(1 - a, 1 + a) above the level, mean * I_l(1 + a, 1 - a) below it,
        # each in log space from the side below 1/2 (design 0031, D3). Both have
        # B(1 + a, 1 - a) = pi a / sin(pi a), the mean over the scale.
        exists, a, ac, log_ratio = self._log_mean(p)
        log_mean = torch.log(p["scale"]) + log_ratio
        out = []
        for level in levels:
            lo, hi = torch.full_like(a, math.log(level)), torch.full_like(a, math.log1p(-level))
            if upper:
                log_i = _log_betainc(ac, 1 + a, log_ratio, hi, lo)
                out.append(torch.exp(log_mean + log_i - math.log1p(-level)))
            elif level <= 0.5:
                log_i = _log_betainc(1 + a, ac, log_ratio, lo, hi)
                out.append(torch.exp(log_mean + log_i - math.log(level)))
            else:
                # Beyond the median, mean * (1 - I_{1-l}(1 - a, 1 + a)) would cancel where
                # 1 - a is small: the integral up to 1/2, then from 1/2 to the level.
                half = torch.full_like(a, -math.log(2.0))
                log_i = _log_betainc(1 + a, ac, log_ratio, half, half)
                below = torch.exp(log_i + log_ratio) + _upper_piece(a, ac, 1 - level)
                out.append(p["scale"] * below / level)
        tails = torch.stack(out, -1)
        missing = torch.full_like(tails, torch.inf if upper else torch.nan)
        if not upper:  # the Dagum distribution of shape 1 (design 0033)
            beta = p["concentration"]
            one = torch.ones_like(beta)
            missing = _heavy_lower_tails(p["scale"], beta, one, exists, levels)
        return torch.where(exists[..., None], tails, missing)

    def _quantiles(self, p: Params, levels: list[float]) -> Tensor:
        scale = p["scale"][..., None]
        log_odds = torch.tensor(
            [math.log(q) - math.log1p(-q) for q in levels], dtype=scale.dtype, device=scale.device
        )
        return _scaled_exp(scale, log_odds / p["concentration"][..., None])

    def _safe_value(self, p: Params) -> Tensor:
        return p["scale"]

    def _draw_noise(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        device: torch.device,
        generator: torch.Generator | None,
    ) -> Noise:
        u = _math.open_uniform(shape, dtype, device, generator)
        return torch.log(u) - torch.log1p(-u)

    def _transform_noise(self, p: Params, noise: Noise) -> Tensor:
        assert isinstance(noise, Tensor)
        return _scaled_exp(p["scale"], noise / p["concentration"])

    def _to_support(self, y: Tensor) -> Tensor:
        # A positive support: draws that round to 0 or overflow stay inside.
        return _math.clamp_positive(y)

    def _to_torch(self, p: Params) -> torch.distributions.Distribution:
        scale, beta = p["scale"], p["concentration"]
        base = torch.distributions.Uniform(
            torch.zeros_like(scale), torch.ones_like(scale), validate_args=False
        )
        transforms = [
            torch.distributions.SigmoidTransform().inv,
            torch.distributions.AffineTransform(torch.log(scale), 1 / beta),
            torch.distributions.ExpTransform(),
        ]
        return torch.distributions.TransformedDistribution(base, transforms, validate_args=False)
