"""Log-normal distribution head."""

from collections.abc import Sequence
from statistics import NormalDist

import torch
from torch import Tensor

from kleros import _math
from kleros._typing import Noise, Params
from kleros.layers.heads import _bounds
from kleros.layers.heads._location_scale import _LocationScaleHead

__all__ = ["IndependentLogNormal"]

# Below this scale of log y the CRPS uses its centred form (design 0011, D4).
_NARROW_CRPS = 1.0


class IndependentLogNormal(_LocationScaleHead):
    r"""Log-normal distribution head for positive targets.

    Maps the network output to the location and scale of ``log y``, which is normal, for
    every element of the target. It suits positive, right-skewed targets whose errors are
    multiplicative, such as prices, durations or concentrations.

    Read more in the :ref:`User Guide <heads-lognormal>`.

    Parameters
    ----------
    event_shape : int or tuple of int, default=()
        Shape of one target. ``()`` means one scalar target per sample.
    target_loc, target_scale : float or Tensor of shape event_shape, default=None
        Standardisation statistics **of** ``log y``. ``None`` means 0 and 1. See
        :meth:`~kleros.layers.DistributionHead.estimate_target_stats_`, which takes
        ``y`` and applies the log itself.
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
    IndependentNormal : The same family for ``log y``, without the transform.

    Notes
    -----
    The support is :math:`y > 0`. The density of one element is

    .. math::

        p(y) = \frac{1}{y \sigma \sqrt{2 \pi}}
               \exp\left(-\frac{1}{2} \left(\frac{\log y - \mu}{\sigma}\right)^2\right)

    with :math:`\mu` = ``loc`` and :math:`\sigma` = ``scale``, the mean and standard
    deviation of ``log y`` (constraints ``"real"`` and ``"positive"``, roles
    ``"location"`` and ``"scale"``). The head transforms ``y`` itself: callers pass ``y``,
    never ``log y``, and the NLL includes the Jacobian ``log y``. The mean is
    :math:`\exp(\mu + \sigma^2 / 2)`, which is not :math:`\exp(\text{median})`, and the
    standard deviation is :math:`\exp(\mu + \sigma^2 / 2) \sqrt{\exp(\sigma^2) - 1}`.
    Quantiles are closed form, ``exp(loc + scale * z)``, and need no extra. Out-of-support
    targets (``y <= 0``) have ``log_prob = -inf``. ``rsample`` is available.

    :meth:`~kleros.layers.DistributionHead.kl_divergence` has a closed form between two
    parameter sets of this head, centred so that it stays accurate when they are close.

    :meth:`~kleros.layers.DistributionHead.crps` has the closed form [1]_

    .. math::

        \mathrm{CRPS} = y \, (2 \Phi(w) - 1) - 2 e^{\mu + \sigma^2 / 2}
            \left( \Phi(w - \sigma) + \Phi(\sigma / \sqrt{2}) - 1 \right),
            \qquad w = \frac{\log y - \mu}{\sigma}

    whose terms are :math:`1 / \sigma` times their sum. Below :math:`\sigma = 1` the
    library uses a centred form of it, accurate to 1e-6 at :math:`\sigma = 10^{-6}` in
    float32, where the formula above is wrong by a factor of 4. The score is in the units
    of ``y``, and overflows where the mean does. A target ``y <= 0`` gets the score at 0
    plus its distance to 0. :class:`~kleros.losses.CRPSLoss` trains the head with it and
    divides it by ``exp(target_loc) * target_scale``, the unit of ``y``.

    References
    ----------
    .. [1] Baran, S. and Lerch, S. (2015). Log-normal distribution based ensemble model
       output statistics models for probabilistic wind-speed forecasting. Quarterly
       Journal of the Royal Meteorological Society, 141(691), 2289-2299.
       :doi:`10.1002/qj.2521`

    Examples
    --------
    >>> import torch
    >>> import kleros
    >>> y = torch.tensor([[1.0], [10.0], [100.0]])
    >>> head = kleros.layers.IndependentLogNormal(event_shape=1)
    >>> head = head.estimate_target_stats_(y)
    >>> # raw is unconstrained; the head applies each constraint, e.g. scale > 0
    >>> params = head(torch.zeros(3, head.input_size))
    >>> head.quantile(params, 0.5)
    tensor([[10.0000],
            [10.0000],
            [10.0000]])
    """

    has_kl = True
    has_crps = True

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

    def _target_transform(self, y: Tensor) -> Tensor:
        return torch.log(y)

    def _in_support(self, y: Tensor) -> Tensor:
        return torch.isfinite(y) & (y > 0)

    def _log_prob(self, p: Params, y: Tensor) -> Tensor:
        positive = y > 0
        log_y = torch.log(torch.where(positive, y, torch.ones_like(y)))
        z = (log_y - p["loc"]) / p["scale"]
        lp = _math.normal_log_pdf(z) - torch.log(p["scale"]) - log_y
        return torch.where(positive, lp, torch.full_like(lp, -torch.inf))

    def _cdf(self, p: Params, y: Tensor) -> Tensor:
        positive = y > 0
        log_y = torch.log(torch.where(positive, y, torch.ones_like(y)))
        c = _math.ndtr((log_y - p["loc"]) / p["scale"])
        return torch.where(positive, c, torch.zeros_like(c))

    def _normal_score(self, p: Params, y: Tensor) -> Tensor:
        positive = y > 0
        log_y = torch.log(torch.where(positive, y, torch.ones_like(y)))
        z = (log_y - p["loc"]) / p["scale"]
        return torch.where(positive, z, torch.full_like(z, -torch.inf))

    def _from_normal_score(self, p: Params, w: Tensor) -> Tensor:
        return torch.exp(p["loc"] + p["scale"] * w)

    def _mean(self, p: Params) -> Tensor:
        return torch.exp(p["loc"] + 0.5 * p["scale"] ** 2)

    def _stddev(self, p: Params) -> Tensor:
        s2 = p["scale"] ** 2
        return torch.exp(p["loc"] + 0.5 * s2) * torch.sqrt(_math.expm1(s2))

    def _quantiles(self, p: Params, levels: list[float]) -> Tensor:
        loc = p["loc"]
        z = torch.tensor(
            [NormalDist().inv_cdf(q) for q in levels], dtype=loc.dtype, device=loc.device
        )
        return torch.exp(loc[..., None] + p["scale"][..., None] * z)

    def _crps(self, p: Params, y: Tensor) -> Tensor:
        loc, scale = p["loc"], p["scale"]
        positive = y > 0
        y_safe = torch.where(positive, y, torch.ones_like(y))
        log_y = torch.log(y_safe)
        log_mean = loc + 0.5 * scale * scale
        w = (log_y - loc) / scale
        # Wide (scale >= 1): y (2 Phi(w) - 1) - 2 M Phi(w - s) + 2 M Phi(-s / sqrt 2), the
        # products with the mean M formed in log space, where Phi(w - s) is tiny.
        log_ndtr = _math.log_ndtr
        wide = (
            y_safe * torch.erf(w / _math.SQRT_2)
            - 2 * torch.exp(log_mean + log_ndtr(w - scale))
            + 2 * torch.exp(log_mean + log_ndtr(-scale / _math.SQRT_2))
        )
        # Narrow: those three terms are of the order of M and their sum of the order of
        # s M. Centred, with D = 2 (Phi(w) - Phi(w - s)) from a quadrature when s is
        # small and M - y = y expm1(log M - log y):
        # y D - (M - y) erf((w - s) / sqrt 2) - M erf(s / 2), each of the order of s M.
        s = scale.clamp(max=_NARROW_CRPS)
        ws = (log_y - loc) / s
        low = ws - s
        tiny = s < _bounds.NARROW
        mass = torch.where(
            tiny,
            _bounds.integrate_around(_bounds.pdf, ws - s / 2, s / 2),
            _bounds.mass(low, ws),
        )
        log_mean_s = loc + 0.5 * s * s
        mean_s = torch.exp(log_mean_s)
        t = log_mean_s - log_y
        near = t.abs() < 1
        gap = torch.where(
            near, y_safe * torch.expm1(torch.where(near, t, torch.zeros_like(t))), mean_s - y_safe
        )
        narrow = (
            2 * y_safe * mass
            - gap * torch.erf(low / _math.SQRT_2)
            - mean_s * _math.erf_small(s / 2)
        )
        inside = torch.where(scale < _NARROW_CRPS, narrow, wide)
        # At or below 0 the score is the distance to 0 plus the score at 0, M erfc(s / 2).
        outside = 2 * torch.exp(log_mean + log_ndtr(-scale / _math.SQRT_2)) - y
        return torch.where(positive, inside, outside)

    def _crps_unit(self, dtype: torch.dtype, device: torch.device) -> Tensor | None:
        # The statistics describe log y: to first order y has the standard deviation
        # exp(target_loc) target_scale, its geometric mean times the spread of log y.
        loc, scale = self._buffers_in(dtype, device)
        return torch.exp(loc) * scale

    def _safe_value(self, p: Params) -> Tensor:
        return torch.exp(p["loc"].clamp(-80, 80))

    def _draw_noise(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        device: torch.device,
        generator: torch.Generator | None,
    ) -> Noise:
        return torch.randn(shape, dtype=dtype, device=device, generator=generator)

    def _transform_noise(self, p: Params, noise: Noise) -> Tensor:
        assert isinstance(noise, Tensor)
        return torch.exp(p["loc"] + p["scale"] * noise)

    def _to_support(self, y: Tensor) -> Tensor:
        # A positive support: draws that round to 0 or overflow stay inside.
        return _math.clamp_positive(y)

    def _to_torch(self, p: Params) -> torch.distributions.Distribution:
        return torch.distributions.LogNormal(p["loc"], p["scale"])

    def _kl(self, p: Params, q: Params) -> Tensor:
        # The divergence of the normals of log y: phi(s1 / s2) + ((s1 - s2)^2 + (m1 - m2)^2)
        # / (2 s2^2), non-negative terms only.
        s1, s2 = p["scale"], q["scale"]
        u, d = (s1 - s2) / s2, (p["loc"] - q["loc"]) / s2
        return _math.phi_ratio(s1, s2) + 0.5 * (u * u + d * d)
