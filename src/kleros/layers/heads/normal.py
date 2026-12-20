"""Normal distribution head."""

import functools
import math
from collections.abc import Sequence
from statistics import NormalDist

import torch
from torch import Tensor

from kleros import _math
from kleros._typing import Noise, Params
from kleros.layers.heads._location_scale import _LocationScaleHead
from kleros.layers.heads.truncated_normal import _mills_t1

__all__ = ["IndependentNormal"]


class IndependentNormal(_LocationScaleHead):
    r"""Normal distribution head.

    Maps the network output to the location and scale of an independent normal
    distribution for every element of the target. It is the default choice for real
    targets with light tails, and the probabilistic counterpart of a squared-error
    regression that also learns the noise level.

    Read more in the :ref:`User Guide <heads-normal>`.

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
    IndependentStudentT : Heavier tails, robust to outliers.
    IndependentLaplace : Exponential tails; the NLL is an absolute-error loss.
    IndependentMixtureNormal : Several modes per element.

    Notes
    -----
    The density of one element is

    .. math::

        p(y) = \frac{1}{\sigma \sqrt{2 \pi}}
               \exp\left(-\frac{1}{2} \left(\frac{y - \mu}{\sigma}\right)^2\right)

    with :math:`\mu` = ``loc`` (``"real"``, role ``"location"``) and :math:`\sigma` =
    ``scale`` (``"positive"``, role ``"scale"``). The mean is ``loc`` and the standard
    deviation is ``scale``. Quantiles are closed form, ``loc + scale * z`` with ``z`` from
    :class:`statistics.NormalDist`, so they need no extra. The ``cdf`` keeps relative
    accuracy in the lower tail (an ONNX-safe ``erfc`` approximation below -3 standard
    deviations); the upper tail ``1 - cdf`` is accurate in absolute terms only.
    ``rsample`` is available.

    :meth:`~kleros.layers.DistributionHead.kl_divergence` has a closed form between two
    parameter sets of this head, centred so that it stays accurate when they are close.

    :meth:`~kleros.layers.DistributionHead.crps` has the closed form [1]_

    .. math::

        \mathrm{CRPS} = \sigma \left( z \, (2 \Phi(z) - 1) + 2 \varphi(z)
            - \frac{1}{\sqrt{\pi}} \right), \qquad z = \frac{y - \mu}{\sigma}

    computed from :math:`y - \mu`, so it keeps its accuracy far from 0.
    :class:`~kleros.losses.CRPSLoss` trains the head with it, as an alternative to the
    likelihood; the gradient of the score in ``y`` is bounded by 1.

    :meth:`~kleros.layers.DistributionHead.entropy` is
    :math:`\log \sigma + \tfrac{1}{2} \log(2 \pi e)`. The conditional values at risk are
    :math:`\mu + \sigma \varphi(z_\alpha) / (1 - \alpha)` above and
    :math:`\mu - \sigma \varphi(z_\alpha) / \alpha` below, with :math:`z_\alpha` from Python;
    :meth:`~kleros.layers.DistributionHead.expected_excess` is
    :math:`\sigma (\varphi(z) - z \bar\Phi(z))`, written through the Mills ratio so that it
    keeps its relative accuracy far in the tail.

    References
    ----------
    .. [1] Gneiting, T. and Raftery, A. E. (2007). Strictly proper scoring rules,
       prediction, and estimation. Journal of the American Statistical Association,
       102(477), 359-378. :doi:`10.1198/016214506000001437`

    Examples
    --------
    >>> import torch
    >>> import kleros
    >>> head = kleros.layers.IndependentNormal(event_shape=1)
    >>> head.input_size
    2
    >>> # raw is unconstrained; the head applies each constraint, e.g. scale > 0
    >>> params = head(torch.zeros(8, head.input_size))
    >>> head.log_prob(params, torch.zeros(8, 1)).shape
    torch.Size([8, 1])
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
        return _math.normal_log_pdf(z)

    def _standard_cdf(self, z: Tensor) -> Tensor:
        return _math.ndtr(z)

    def _standard_quantiles(self, levels: list[float]) -> list[float]:
        return [NormalDist().inv_cdf(q) for q in levels]

    def _normal_score(self, p: Params, y: Tensor) -> Tensor:
        return (y - p["loc"]) / p["scale"]

    def _from_normal_score(self, p: Params, w: Tensor) -> Tensor:
        return p["loc"] + p["scale"] * w

    def _stddev(self, p: Params) -> Tensor:
        return p["scale"]

    def _crps(self, p: Params, y: Tensor) -> Tensor:
        # E|X - y| - E|X - X'| / 2, with E|X - X'| / 2 = scale / sqrt(pi). In z it is
        # z erf(z / sqrt 2) + 2 pdf(z) - 1 / sqrt(pi), at least 0.2337 at z = 0.
        scale = p["scale"]
        return _math.normal_abs_mean(y - p["loc"], scale) - scale / math.sqrt(math.pi)

    def _entropy(self, p: Params) -> Tensor:
        return torch.log(p["scale"]) + 0.5 * (1 + math.log(2 * math.pi))

    def _standard_excess(self, z: Tensor) -> Tensor:
        # E[(Z - z)+] = max(-z, 0) + g(|z|), g(a) = pdf(a) - a Q(a) = pdf(a) T1(a) / (a + T1(a))
        # with T1 = 1/M - a and M the Mills ratio: 1 - a M = T1 M, so nothing cancels.
        # |z| as a where, not abs: abs has slope 0 at 0, where the slope is -1/2.
        a = torch.where(z >= 0, z, -z)
        inv, t1 = _mills_t1(a)
        return torch.relu(-z) + torch.exp(_math.normal_log_pdf(a)) * t1 / inv

    def _standard_tail_means(self, levels: list[float], upper: bool) -> list[float]:
        # pdf(z_q) / (1 - q) above and -pdf(z_q) / q below: closed form, in Python.
        nd = NormalDist()
        return [
            nd.pdf(nd.inv_cdf(q)) / (1 - q) if upper else -nd.pdf(nd.inv_cdf(q)) / q for q in levels
        ]

    def _draw_noise(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        device: torch.device,
        generator: torch.Generator | None,
    ) -> Noise:
        return torch.randn(shape, dtype=dtype, device=device, generator=generator)

    def _to_torch(self, p: Params) -> torch.distributions.Distribution:
        return torch.distributions.Normal(p["loc"], p["scale"])

    def _kl(self, p: Params, q: Params) -> Tensor:
        # phi(s1 / s2) + ((s1 - s2)^2 + (m1 - m2)^2) / (2 s2^2): non-negative terms only.
        s1, s2 = p["scale"], q["scale"]
        u, d = (s1 - s2) / s2, (p["loc"] - q["loc"]) / s2
        return _math.phi_ratio(s1, s2) + 0.5 * (u * u + d * d)


@functools.cache
def standard_normal() -> IndependentNormal:
    """Return a shared :class:`IndependentNormal`, for the constants of its standard form."""
    return IndependentNormal()
