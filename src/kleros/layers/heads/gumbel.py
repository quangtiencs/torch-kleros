"""Gumbel distribution head."""

import math
from collections.abc import Sequence

import torch
from torch import Tensor

from kleros import _math
from kleros._typing import Noise, Params
from kleros.layers.heads._location_scale import _LocationScaleHead

__all__ = ["IndependentGumbel"]

_EULER_GAMMA = 0.5772156649015329


class IndependentGumbel(_LocationScaleHead):
    r"""Gumbel (maximum extreme value) distribution head.

    Maps the network output to the location and scale of an independent Gumbel
    distribution for every element of the target. It is right-skewed, with a light left
    tail and an exponential right tail, and it models maxima: the peak load of a day, the
    highest water level of a year, the longest wait in a batch.

    Read more in the :ref:`User Guide <heads-gumbel>`.

    Parameters
    ----------
    event_shape : int or tuple of int, default=()
        Shape of one target. ``()`` means one scalar target per sample.
    target_loc, target_scale : float or Tensor of shape event_shape, default=None
        Standardisation statistics. ``None`` means 0 and 1. See
        :meth:`~kleros.layers.DistributionHead.estimate_target_stats_`.
    min_positive : float, default=1e-6
        Floor of ``scale``, relative to ``target_scale``.

    Attributes
    ----------
    input_size : int
        Number of raw features the head expects, ``2 * prod(event_shape)``.

    Raises
    ------
    ValueError
        If ``event_shape``, ``min_positive`` or the statistics are invalid.

    See Also
    --------
    IndependentNormal : Symmetric, light tails.
    IndependentLogNormal : Right-skewed, for positive targets.

    Notes
    -----
    The density of one element is

    .. math::

        p(y) = \frac{1}{\beta} \exp\left(-z - e^{-z}\right), \qquad
        z = \frac{y - \mu}{\beta}

    with :math:`\mu` = ``loc`` (``"real"``, role ``"location"``) and :math:`\beta` =
    ``scale`` (``"positive"``, role ``"scale"``). ``loc`` is the mode. The mean is
    :math:`\mu + \gamma \beta` with :math:`\gamma` the Euler-Mascheroni constant, and the
    standard deviation is :math:`\beta \pi / \sqrt{6}`. The cdf is
    :math:`\exp(-e^{-z})`. Quantiles are closed form,
    ``loc - scale * log(-log(q))``, and need no extra. ``rsample`` is available.

    :meth:`~kleros.layers.DistributionHead.kl_divergence` has a closed form between two
    parameter sets of this head, centred so that it stays accurate when they are close.

    :meth:`~kleros.layers.DistributionHead.crps` has the closed form [1]_
    :math:`\beta \, (z - \gamma - \log 2 + 2 \operatorname{Ein}(e^{-z}))`, with
    :math:`\operatorname{Ein}(x) = \int_0^x (1 - e^{-u}) / u \, du` the entire exponential
    integral, from a series and a continued fraction (relative error 3e-7 in float32).
    :class:`~kleros.losses.CRPSLoss` trains the head with it, as an alternative to the
    likelihood; the gradient of the score in ``y`` is bounded by 1.

    :meth:`~kleros.layers.DistributionHead.entropy` is :math:`\log \beta + \gamma + 1`. The
    excess over :math:`k` is :math:`\beta \operatorname{Ein}(e^{-z})`; the conditional
    values at risk use :math:`\operatorname{Ein}` and :math:`E_1` at
    :math:`x = -\log \alpha`, computed in Python.

    References
    ----------
    .. [1] Jordan, A., Krueger, F. and Lerch, S. (2019). Evaluating probabilistic
       forecasts with scoringRules. Journal of Statistical Software, 90(12), 1-37.
       :doi:`10.18637/jss.v090.i12`

    Examples
    --------
    >>> import torch
    >>> import kleros
    >>> head = kleros.layers.IndependentGumbel(event_shape=1)
    >>> # raw is unconstrained; the head applies each constraint, e.g. scale > 0
    >>> params = head(torch.zeros(8, head.input_size))
    >>> head.quantiles(params, (0.5, 0.9)).shape
    torch.Size([8, 1, 2])
    """

    has_kl = True
    has_crps = True
    has_entropy = True
    has_cvar = True

    def __init__(
        self,
        *,
        event_shape: int | Sequence[int] = (),
        target_loc: float | Tensor | None = None,
        target_scale: float | Tensor | None = None,
        min_positive: float = 1e-6,
    ) -> None:
        super().__init__(
            event_shape=event_shape,
            target_loc=target_loc,
            target_scale=target_scale,
            min_positive=min_positive,
        )

    def _standard_log_prob(self, z: Tensor) -> Tensor:
        return -z - torch.exp(-z)

    def _standard_cdf(self, z: Tensor) -> Tensor:
        return torch.exp(-torch.exp(-z))

    def _standard_quantiles(self, levels: list[float]) -> list[float]:
        return [-math.log(-math.log(q)) for q in levels]

    def _standard_log_cdf_pair(self, z: Tensor) -> tuple[Tensor, Tensor]:
        # log F = -exp(-z); the cap keeps it finite in float32 far in the lower tail.
        v = torch.exp((-z).clamp(max=80.0))
        log_f = -v
        # log(1 - exp(-v)) = log v + log((1 - exp(-v)) / v) = -z - v/2 + v^2/24 - ... for
        # small v, which stays exact where v underflows; log1mexp elsewhere.
        small = z > 4.6
        series = -z - v / 2 + v * v / 24
        log_s = torch.where(small, series, _math.log1mexp(torch.where(small, -1.0, log_f)))
        return log_f, log_s

    def _standard_from_log_pair(self, log_f: Tensor, log_s: Tensor) -> Tensor:
        # -log F, from log F in the lower half and -log1p(-S) in the upper half.
        upper = log_s < log_f
        minus_log_f = torch.where(upper, -_math.log1p(-torch.exp(log_s)), -log_f)
        return -torch.log(minus_log_f)

    def _mean(self, p: Params) -> Tensor:
        return p["loc"] + _EULER_GAMMA * p["scale"]

    def _stddev(self, p: Params) -> Tensor:
        return p["scale"] * (math.pi / math.sqrt(6.0))

    def _crps(self, p: Params, y: Tensor) -> Tensor:
        # -z - 2 Ei(-exp(-z)) + gamma - log 2, with Ei(-x) = -E1(x) and the regular part
        # Ein(x) = E1(x) + log x + gamma: z - gamma - log 2 + 2 Ein(exp(-z)).
        scale = p["scale"]
        z = (y - p["loc"]) / scale
        return scale * (z - (_EULER_GAMMA + math.log(2.0)) + 2 * _math.ein_exp(-z))

    def _entropy(self, p: Params) -> Tensor:
        return torch.log(p["scale"]) + (_EULER_GAMMA + 1)

    def _standard_excess(self, z: Tensor) -> Tensor:
        # The integral of 1 - exp(-exp(-x)) from z; with w = exp(-x) it is Ein(exp(-z)).
        return _math.ein_exp(-z)

    def _standard_tail_means(self, levels: list[float], upper: bool) -> list[float]:
        # With x = -log q = exp(-z_q): z_q + Ein(x) / (1 - q) above. Below, the deficit is
        # the integral of the cdf up to z_q, E1(x), and E1(x) / q = exp(x) E1(x) where the
        # continued fraction gives it, so that it never underflows.
        out = []
        for q in levels:
            x = -math.log(q)
            z = -math.log(x)
            if upper:
                out.append(z + _math.ein_float(x) / (1 - q))
            elif x > 1:
                out.append(z - _math.e1_cf_float(x))
            else:
                out.append(z - _math.e1_float(x) / q)
        return out

    def _draw_noise(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        device: torch.device,
        generator: torch.Generator | None,
    ) -> Noise:
        u = _math.open_uniform(shape, dtype, device, generator)
        return -torch.log(-torch.log(u))

    def _to_torch(self, p: Params) -> torch.distributions.Distribution:
        return torch.distributions.Gumbel(p["loc"], p["scale"])

    def _kl(self, p: Params, q: Params) -> Tensor:
        # -log r + d + gamma (r - 1) + exp(L - d) - 1, with r = b1/b2, d = (m1 - m2)/b2 and
        # L = lgamma(1 + r); written as -log r + gamma (r - 1) + L + (exp(x) - 1 - x).
        r = p["scale"] / q["scale"]
        d = (p["loc"] - q["loc"]) / q["scale"]
        big_l = torch.lgamma(1 + r)
        return -torch.log(r) + _math.EULER_GAMMA * (r - 1) + big_l + _math.expm1_minus(big_l - d)
