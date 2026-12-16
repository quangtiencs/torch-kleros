"""Cauchy distribution head."""

import math
from collections.abc import Sequence

import torch
from torch import Tensor

from kleros._typing import Noise, Params
from kleros.layers.heads._location_scale import _LocationScaleHead

__all__ = ["IndependentCauchy"]

_LOG_PI = math.log(math.pi)


class IndependentCauchy(_LocationScaleHead):
    r"""Cauchy distribution head.

    Maps the network output to the location and scale of an independent Cauchy
    distribution for every element of the target. Its tails are so heavy that the mean and
    the variance do not exist; it suits targets with frequent wild errors, where only the
    median and the quantiles are meaningful summaries.

    Read more in the :ref:`User Guide <heads-cauchy>`.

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
    IndependentStudentT : Tails between Cauchy (``df=1``) and normal.

    Notes
    -----
    The density of one element is

    .. math::

        p(y) = \frac{1}{\pi \gamma \left(1 + z^2\right)}, \qquad
        z = \frac{y - x_0}{\gamma}

    with :math:`x_0` = ``loc`` (``"real"``, role ``"location"``), the median, and
    :math:`\gamma` = ``scale`` (``"positive"``, role ``"scale"``), the half interquartile
    range. ``mean`` and ``stddev`` do not exist: they raise ``ValueError`` and are not
    served, so the default summaries are the quantiles ``p50`` and ``p90`` only. It is the
    Student's t distribution with ``df=1``. The cdf is :math:`\tfrac12 + \arctan(z)/\pi`,
    computed as :math:`\arctan(-1/z)/\pi` for :math:`z < 0` so that the lower tail keeps
    relative accuracy. Quantiles are closed form, ``loc + scale * tan(pi * (q - 1/2))``
    computed in Python, and need no extra. ``rsample`` is available.

    :meth:`~kleros.layers.DistributionHead.kl_divergence` has a closed form between two
    parameter sets of this head, centred so that it stays accurate when they are close.

    :meth:`~kleros.layers.DistributionHead.crps` is finite although the mean is not: the
    score needs :math:`\mathbb{E}|X|^{1/2}` only [1]_. It is

    .. math::

        \mathrm{CRPS} = \frac{2}{\pi} |y - x_0| \arctan |z|
            + \frac{\gamma}{\pi} \left( 2 \log 2 - \log(1 + z^2) \right)

    the limit of the Student's t score at one degree of freedom, and grows as
    :math:`|y - x_0|`. :class:`~kleros.losses.CRPSLoss` trains the head with it.

    :meth:`~kleros.layers.DistributionHead.entropy` is :math:`\log(4 \pi \gamma)`, the only
    summary. Without a mean, the expected excess and the conditional values at risk are
    infinite: ``has_cvar`` is ``False``.

    References
    ----------
    .. [1] Gneiting, T. and Raftery, A. E. (2007). Strictly proper scoring rules,
       prediction, and estimation. Journal of the American Statistical Association,
       102(477), 359-378. :doi:`10.1198/016214506000001437`

    Examples
    --------
    >>> import torch
    >>> import kleros
    >>> head = kleros.layers.IndependentCauchy(event_shape=1)
    >>> # raw is unconstrained; the head applies each constraint, e.g. scale > 0
    >>> params = head(torch.zeros(8, head.input_size))
    >>> head.supported_summaries()
    ('entropy',)
    >>> head.quantiles(params, (0.25, 0.5, 0.75)).shape
    torch.Size([8, 1, 3])
    """

    has_kl = True
    has_crps = True
    has_entropy = True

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

    def supported_summaries(self) -> tuple[str, ...]:
        """Return ``("entropy",)``: the Cauchy distribution has no mean and no variance.

        Quantiles, including the median ``p50``, exist and are served instead, and the
        entropy ``log(4 pi scale)`` measures the spread.

        Returns
        -------
        tuple of str
            ``("entropy",)``.

        See Also
        --------
        DistributionHead.supported_summaries : The contract of this method.

        Examples
        --------
        >>> import kleros
        >>> kleros.layers.IndependentCauchy().supported_summaries()
        ('entropy',)
        """
        return self._entropy_summary()

    def default_summaries(self) -> tuple[str, ...]:
        """Return no summaries; the default quantiles ``p50`` and ``p90`` are still served.

        ``export_onnx`` adds the levels of :meth:`default_quantiles` as outputs.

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
        >>> kleros.layers.IndependentCauchy().default_summaries()
        ()
        """
        return ()

    def _standard_log_prob(self, z: Tensor) -> Tensor:
        return -_LOG_PI - torch.log1p(z * z)

    def _standard_cdf(self, z: Tensor) -> Tensor:
        negative = z < 0
        safe = torch.where(negative, z, -torch.ones_like(z))
        lower = torch.atan(-1 / safe) / math.pi  # relative accuracy far in the lower tail
        return torch.where(negative, lower, 0.5 + torch.atan(z) / math.pi)

    def _standard_log_cdf_pair(self, z: Tensor) -> tuple[Tensor, Tensor]:
        # F(z) = atan(-1/z) / pi below 0 and S(z) = F(-z); each tail keeps its digits.
        def lower_tail(t: Tensor) -> Tensor:
            negative = t < 0
            safe = torch.where(negative, t, -torch.ones_like(t))
            c = torch.where(
                negative, torch.atan(-1 / safe) / math.pi, 0.5 + torch.atan(t) / math.pi
            )
            return torch.log(c)

        return lower_tail(z), lower_tail(-z)

    def _standard_from_log_pair(self, log_f: Tensor, log_s: Tensor) -> Tensor:
        # tan(pi (q - 1/2)) = -1 / tan(pi q), from the smaller of q and 1 - q.
        lower = log_f <= log_s
        t = torch.exp(torch.where(lower, log_f, log_s))
        tail = 1 / torch.tan(math.pi * t)
        return torch.where(lower, -tail, tail)

    def _standard_quantiles(self, levels: list[float]) -> list[float]:
        # tan(pi (q - 1/2)) = -1 / tan(pi q): no cancellation of q - 1/2 near 0 or 1.
        return [
            0.0
            if q == 0.5
            else (-1 / math.tan(math.pi * q) if q < 0.5 else 1 / math.tan(math.pi * (1 - q)))
            for q in levels
        ]

    def _crps(self, p: Params, y: Tensor) -> Tensor:
        # The score at the median, 2 log 2 / pi, plus the integral of 2 F - 1 from 0 to z:
        # (2 / pi) (z atan z - log(1 + z^2) / 2). Finite although the mean is not.
        scale = p["scale"]
        d = y - p["loc"]
        z = d / scale
        spread = (2 * math.log(2.0) - torch.log1p(z * z)) / math.pi
        return (2 / math.pi) * d * torch.atan(z) + scale * spread

    def _entropy(self, p: Params) -> Tensor:
        return torch.log(p["scale"]) + math.log(4 * math.pi)

    def _draw_noise(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        device: torch.device,
        generator: torch.Generator | None,
    ) -> Noise:
        return torch.empty(shape, dtype=dtype, device=device).cauchy_(generator=generator)

    def _to_torch(self, p: Params) -> torch.distributions.Distribution:
        return torch.distributions.Cauchy(p["loc"], p["scale"])

    def _kl(self, p: Params, q: Params) -> Tensor:
        # log(((s1 + s2)^2 + d^2) / (4 s1 s2)) = log1p(((s1 - s2)^2 + d^2) / (4 s1 s2)).
        s1, s2 = p["scale"], q["scale"]
        ds, d = (s1 - s2) / s1, (p["loc"] - q["loc"]) / s1
        return torch.log1p((ds * ds + d * d) * s1 / (4 * s2))
