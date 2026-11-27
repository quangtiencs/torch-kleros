"""Logistic distribution head."""

import math
from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor

from kleros._typing import Noise, Params
from kleros.layers.heads._location_scale import _LocationScaleHead

__all__ = ["IndependentLogistic"]


class IndependentLogistic(_LocationScaleHead):
    r"""Logistic distribution head.

    Maps the network output to the location and scale of an independent logistic
    distribution for every element of the target. Its tails are slightly heavier than the
    normal's (exponential rather than Gaussian), which tolerates mild outliers, and every
    quantity is closed form.

    Read more in the :ref:`User Guide <heads-logistic>`.

    Parameters
    ----------
    event_shape : int or tuple of int, default=()
        Shape of one target. ``()`` means one scalar target per sample.
    target_loc, target_scale : float or Tensor of shape event_shape, default=None
        Standardisation statistics. ``None`` means 0 and 1. See
        :meth:`~kleros.layers.DistributionHead.fit_target_stats_`.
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
    IndependentNormal : Lighter tails.
    IndependentLaplace : Exponential tails with a sharp peak at the median.

    Notes
    -----
    The density of one element is

    .. math::

        p(y) = \frac{e^{-z}}{s (1 + e^{-z})^2}, \qquad z = \frac{y - \mu}{s}

    with :math:`\mu` = ``loc`` (``"real"``, role ``"location"``) and :math:`s` = ``scale``
    (``"positive"``, role ``"scale"``). The mean is ``loc`` and the standard deviation is
    :math:`s \pi / \sqrt{3}`. The cdf is the sigmoid of ``z``, computed as
    ``exp(-softplus(-z))`` so that it keeps relative accuracy in the lower tail in ONNX too.
    Quantiles are closed form, ``loc + scale * log(q / (1 - q))``, and need no extra.
    ``rsample`` is available.

    Examples
    --------
    >>> import torch
    >>> import kleros
    >>> head = kleros.layers.IndependentLogistic(event_shape=1)
    >>> # raw is unconstrained; the head applies each constraint, e.g. scale > 0
    >>> params = head(torch.zeros(8, head.input_size))
    >>> head.cdf(params, torch.zeros(8, 1))[0]
    tensor([0.5000])
    """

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
        # log sigmoid(z) + log sigmoid(-z), finite for every finite z
        return -F.softplus(-z) - F.softplus(z)

    def _standard_cdf(self, z: Tensor) -> Tensor:
        return torch.exp(-F.softplus(-z))

    def _standard_quantiles(self, levels: list[float]) -> list[float]:
        return [math.log(q) - math.log1p(-q) for q in levels]

    def _stddev(self, p: Params) -> Tensor:
        return p["scale"] * (math.pi / math.sqrt(3.0))

    def _draw_noise(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        device: torch.device,
        generator: torch.Generator | None,
    ) -> Noise:
        u = _open_uniform(shape, dtype, device, generator)
        return torch.log(u) - torch.log1p(-u)

    def _to_torch(self, p: Params) -> torch.distributions.Distribution:
        loc, scale = p["loc"], p["scale"]
        base = torch.distributions.Uniform(
            torch.zeros_like(loc), torch.ones_like(loc), validate_args=False
        )
        transforms = [
            torch.distributions.SigmoidTransform().inv,
            torch.distributions.AffineTransform(loc, scale),
        ]
        return torch.distributions.TransformedDistribution(base, transforms, validate_args=False)


def _open_uniform(
    shape: tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device,
    generator: torch.Generator | None,
) -> Tensor:
    """Draw U(0, 1) kept inside the open interval, so logs of u and 1 - u stay finite."""
    u = torch.rand(shape, dtype=dtype, device=device, generator=generator)
    info = torch.finfo(dtype)
    return u.clamp(min=info.tiny, max=1 - info.eps)
