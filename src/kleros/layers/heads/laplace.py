"""Laplace distribution head."""

import math
from collections.abc import Sequence

import torch
from torch import Tensor

from kleros import _math
from kleros._typing import Noise, Params
from kleros.layers.heads._location_scale import _LocationScaleHead

__all__ = ["IndependentLaplace"]

_LOG_2 = math.log(2.0)


class IndependentLaplace(_LocationScaleHead):
    r"""Laplace distribution head.

    Maps the network output to the location and scale of an independent Laplace
    distribution for every element of the target. Its NLL grows linearly in the error, so
    it is the probabilistic counterpart of an absolute-error regression: robust to
    outliers, with ``loc`` estimating the median.

    Read more in the :ref:`User Guide <heads-laplace>`.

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
    IndependentNormal : Lighter tails; the NLL is a squared-error loss.
    IndependentStudentT : Polynomial tails, more robust still.

    Notes
    -----
    The density of one element is

    .. math::

        p(y) = \frac{1}{2 b} \exp\left(-\frac{|y - \mu|}{b}\right)

    with :math:`\mu` = ``loc`` (``"real"``, role ``"location"``) and :math:`b` = ``scale``
    (``"positive"``, role ``"scale"``). The mean and median are ``loc`` and the standard
    deviation is :math:`\sqrt{2} b`. Quantiles are closed form,
    ``loc + scale * z`` with :math:`z = -\operatorname{sign}(q - \tfrac12)
    \log(1 - 2 |q - \tfrac12|)`, and need no extra. The cdf is exact in float32 except
    for rounding. ``rsample`` is available.

    :meth:`~kleros.layers.DistributionHead.kl_divergence` has a closed form between two
    parameter sets of this head, centred so that it stays accurate when they are close.

    :meth:`~kleros.layers.DistributionHead.crps` has the closed form [1]_
    :math:`|y - \mu| + b \, (e^{-|y - \mu| / b} - \tfrac34)`, computed with ``expm1``.
    :class:`~kleros.losses.CRPSLoss` trains the head with it, as an alternative to the
    likelihood; the gradient of the score in ``y`` is bounded by 1.

    :meth:`~kleros.layers.DistributionHead.entropy` is :math:`1 + \log(2 b)`. The excess
    over :math:`k` is :math:`\tfrac{b}{2} e^{-|z|} + \max(-z, 0) \, b`; beyond the median
    the upper tail is exponential, so ``upper_cvar`` is the quantile plus :math:`b`.

    References
    ----------
    .. [1] Jordan, A., Krueger, F. and Lerch, S. (2019). Evaluating probabilistic
       forecasts with scoringRules. Journal of Statistical Software, 90(12), 1-37.
       :doi:`10.18637/jss.v090.i12`

    Examples
    --------
    >>> import torch
    >>> import kleros
    >>> head = kleros.layers.IndependentLaplace(event_shape=1)
    >>> # raw is unconstrained; the head applies each constraint, e.g. scale > 0
    >>> params = head(torch.zeros(8, head.input_size))
    >>> head.quantiles(params, (0.25, 0.75)).shape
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
        return -z.abs() - _LOG_2

    def _standard_cdf(self, z: Tensor) -> Tensor:
        return 0.5 - 0.5 * torch.sign(z) * torch.expm1(-z.abs())

    def _standard_quantiles(self, levels: list[float]) -> list[float]:
        return [-math.copysign(1.0, q - 0.5) * math.log1p(-2 * abs(q - 0.5)) for q in levels]

    def _standard_log_cdf_pair(self, z: Tensor) -> tuple[Tensor, Tensor]:
        # The tail beyond |z| is exp(-|z|) / 2; the other side is its log1mexp.
        tail = -z.abs() - math.log(2.0)
        body = _math.log1mexp(tail)
        negative = z < 0
        return torch.where(negative, tail, body), torch.where(negative, body, tail)

    def _standard_from_log_pair(self, log_f: Tensor, log_s: Tensor) -> Tensor:
        lower = log_f < log_s
        return torch.where(lower, log_f + math.log(2.0), -(log_s + math.log(2.0)))

    def _stddev(self, p: Params) -> Tensor:
        return math.sqrt(2.0) * p["scale"]

    def _crps(self, p: Params, y: Tensor) -> Tensor:
        # |d| + scale exp(-|d| / scale) - 3 scale / 4, as |d| + scale expm1(-|d| / scale)
        # (at least 0, and 0 at d = 0) plus scale / 4.
        scale = p["scale"]
        d = (y - p["loc"]).abs()
        return d + scale * (torch.expm1(-d / scale) + 0.25)

    def _entropy(self, p: Params) -> Tensor:
        return torch.log(p["scale"]) + (1 + math.log(2.0))

    def _standard_excess(self, z: Tensor) -> Tensor:
        # E[(Z - z)+] = exp(-z) / 2 above 0, and -z + exp(z) / 2 below: both terms >= 0.
        # |z| as a where, not abs: abs has slope 0 at 0, where the slope is -1/2.
        a = torch.where(z >= 0, z, -z)
        return torch.relu(-z) + 0.5 * torch.exp(-a)

    def _standard_tail_means(self, levels: list[float], upper: bool) -> list[float]:
        # Beyond the median the tail is exponential: z_q + 1 (memoryless). Before it, with
        # the tail mass t = 1 - q: z_q + (-z_q + q) / t = q (1 - z_q) / t, and the mirror.
        out = []
        for q in levels:
            # The quantile from the smaller tail, exact: log(2q) below the median.
            z = math.log(2 * q) if q < 0.5 else -math.log(2 * (1 - q))
            if upper:
                out.append(z + 1 if q >= 0.5 else q * (1 - z) / (1 - q))
            else:
                out.append(z - 1 if q <= 0.5 else -(1 - q) * (1 + z) / q)
        return out

    def _draw_noise(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        device: torch.device,
        generator: torch.Generator | None,
    ) -> Noise:
        # Difference of two standard exponentials: no log(0) at the ends of U(0, 1).
        e1 = torch.empty(shape, dtype=dtype, device=device).exponential_(generator=generator)
        e2 = torch.empty(shape, dtype=dtype, device=device).exponential_(generator=generator)
        return e1 - e2

    def _to_torch(self, p: Params) -> torch.distributions.Distribution:
        return torch.distributions.Laplace(p["loc"], p["scale"])

    def _kl(self, p: Params, q: Params) -> Tensor:
        # log(b2/b1) + |d|/b2 + (b1/b2) exp(-|d|/b1) - 1 = phi(r) + r (exp(-a) - 1 + a),
        # with r = b1 / b2 and a = |d| / b1: both terms are non-negative.
        b1, b2 = p["scale"], q["scale"]
        a = (p["loc"] - q["loc"]).abs() / b1
        return _math.phi_ratio(b1, b2) + (b1 / b2) * _math.expm1_minus(-a)
