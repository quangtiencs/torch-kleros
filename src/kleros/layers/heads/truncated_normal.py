"""Truncated normal distribution head."""

from collections.abc import Callable, Sequence

import torch
from torch import Tensor

from kleros import _math
from kleros._typing import Noise, Params
from kleros.layers.heads import _bounds
from kleros.layers.heads._location_scale import _LocationScaleHead

__all__ = ["IndependentTruncatedNormal"]


class IndependentTruncatedNormal(_LocationScaleHead):
    r"""Truncated normal distribution head for targets known to lie in ``[low, high]``.

    Maps the network output to the location and scale of a normal distribution restricted
    to ``[low, high]``, for every element of the target. It suits bounded quantities that
    can approach a bound smoothly, such as a percentage of capacity or a grade on a scale,
    where a normal head would put mass outside the bounds.

    Read more in the :ref:`User Guide <heads-truncated-normal>`.

    Parameters
    ----------
    low, high : float, default=None
        Bounds in original units; ``None`` means unbounded on that side. At least one is
        needed and ``low < high``.
    event_shape : int or tuple of int, default=()
        Shape of one target. ``()`` means one scalar target per sample.
    target_loc, target_scale : float or Tensor of shape event_shape, default=None
        Standardisation statistics. ``None`` means 0 and 1. See
        :meth:`~kleros.layers.DistributionHead.fit_target_stats_`.
    min_positive : float, default=1e-6
        Floor of ``scale``, relative to ``target_scale``.

    Attributes
    ----------
    low, high : float or None
        The bounds.
    input_size : int
        Number of raw features the head expects, ``2 * prod(event_shape)``.

    Raises
    ------
    ValueError
        If both bounds are ``None``, a bound is not finite, or ``low >= high``.

    See Also
    --------
    IndependentCensoredNormal : Readings clipped at the bounds, with mass on them.

    Notes
    -----
    The support is ``[low, high]``. With :math:`\mu` = ``loc`` and :math:`\sigma` = ``scale``
    of the parent normal (``"real"`` and ``"positive"``, roles ``"location"`` and
    ``"scale"``), :math:`\alpha = (\text{low} - \mu)/\sigma`,
    :math:`\beta = (\text{high} - \mu)/\sigma` and :math:`Z = \Phi(\beta) - \Phi(\alpha)`,

    .. math::

        p(y) = \frac{\varphi((y - \mu)/\sigma)}{\sigma Z}, \qquad
        \text{mean} = \mu + \sigma \frac{\varphi(\alpha) - \varphi(\beta)}{Z},

    and the variance is
    :math:`\sigma^2 (1 + (\alpha\varphi(\alpha) - \beta\varphi(\beta))/Z -
    ((\varphi(\alpha) - \varphi(\beta))/Z)^2)`. ``loc`` is the mode only when it lies
    inside the bounds. :math:`Z` is computed in one of three forms (both bounds below the
    median, both above, or across it) so that it does not cancel; ``log Z`` uses
    ``log_ndtr`` on the training path. When the interval is narrower than half a standard
    deviation the closed forms subtract nearly equal values, so the mass, moments, cdf and
    quantiles use 5-point Gauss-Legendre quadrature on the interval instead. In float32,
    the moments and quantiles lose precision when the interval keeps less than about 0.1 %
    of the parent mass (the
    interval lies several standard deviations beyond ``loc``: ``loc + scale * z`` cancels),
    and :math:`Z` underflows below about :math:`10^{-38}`; use float64 inputs there.

    Quantiles have the closed form
    :math:`\mu + \sigma \Phi^{-1}(\Phi(\alpha) + q Z)`, evaluated with the ONNX-safe
    ``ndtri`` from both :math:`\Phi(\alpha) + qZ` and its complement
    :math:`\Phi(-\beta) + (1 - q) Z` ("erf" tier). ``transform_noise`` applies it to
    ``U(0, 1)`` noise; ``sample`` and ``rsample`` apply the same map with
    ``torch.special.ndtri``, which is differentiable. ``to_torch`` raises
    ``NotImplementedError``.

    Examples
    --------
    >>> import torch
    >>> import kleros
    >>> head = kleros.layers.IndependentTruncatedNormal(event_shape=1, low=0.0)
    >>> # raw is unconstrained; the head keeps scale > 0, and samples stay above low
    >>> params = head(torch.zeros(4, head.input_size))
    >>> bool((head.sample(params, (100,)) >= 0).all())
    True
    """

    def __init__(
        self,
        *,
        low: float | None = None,
        high: float | None = None,
        event_shape: int | Sequence[int] = (),
        target_loc: float | Tensor | None = None,
        target_scale: float | Tensor | None = None,
        min_positive: float = 1e-6,
    ) -> None:
        self._lo, self._hi = _bounds.check_bounds("IndependentTruncatedNormal", low, high)
        self.low, self.high = low, high
        super().__init__(
            event_shape=event_shape,
            target_loc=target_loc,
            target_scale=target_scale,
            min_positive=min_positive,
        )

    def _signature_kwargs(self) -> dict[str, object]:
        return {**super()._signature_kwargs(), "low": self.low, "high": self.high}

    def _alpha_beta(self, p: Params) -> tuple[Tensor, Tensor]:
        loc, scale = p["loc"], p["scale"]
        return (
            _bounds.standardised(loc, scale, self._lo),
            _bounds.standardised(loc, scale, self._hi),
        )

    def _log_mass(self, alpha: Tensor, beta: Tensor) -> Tensor:
        log_ndtr: Callable[[Tensor], Tensor] = torch.special.log_ndtr
        if self.low is None:
            return log_ndtr(beta)
        if self.high is None:
            return log_ndtr(-alpha)
        return _bounds.log_mass(alpha, beta)

    def _in_support(self, y: Tensor) -> Tensor:
        return torch.isfinite(y) & (y >= self._lo) & (y <= self._hi)

    def _log_prob(self, p: Params, y: Tensor) -> Tensor:
        alpha, beta = self._alpha_beta(p)
        z = (y - p["loc"]) / p["scale"]
        lp = _math.normal_log_pdf(z) - torch.log(p["scale"]) - self._log_mass(alpha, beta)
        inside = (y >= self._lo) & (y <= self._hi)
        return torch.where(inside, lp, torch.full_like(lp, -torch.inf))

    def _narrow(self, alpha: Tensor, beta: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Mask of narrow intervals, and ``alpha``, ``beta`` made harmless elsewhere."""
        narrow = (beta - alpha) < _bounds.NARROW  # False for an infinite bound
        a = torch.where(narrow, alpha, torch.zeros_like(alpha))
        return narrow, a, torch.where(narrow, beta, a + _bounds.NARROW)

    def _cdf(self, p: Params, y: Tensor) -> Tensor:
        alpha, beta = self._alpha_beta(p)
        z = (y.clamp(self._lo, self._hi) - p["loc"]) / p["scale"]
        wide = (_bounds.mass(alpha, z) / _bounds.mass(alpha, beta)).clamp(0.0, 1.0)
        narrow, a, b = self._narrow(alpha, beta)
        zn = torch.minimum(torch.maximum(torch.where(narrow, z, a), a), b)
        close = _bounds.integrate(_bounds.pdf, a, zn) / _bounds.integrate(_bounds.pdf, a, b)
        return torch.where(narrow, close.clamp(0.0, 1.0), wide)

    def _moments(self, p: Params) -> tuple[Tensor, Tensor]:
        alpha, beta = self._alpha_beta(p)
        z = _bounds.mass(alpha, beta)
        pa, pb = _bounds.pdf(alpha), _bounds.pdf(beta)
        # alpha * pdf(alpha) is 0 at an infinite bound.
        apa = torch.where(torch.isfinite(alpha), alpha * pa, torch.zeros_like(pa))
        bpb = torch.where(torch.isfinite(beta), beta * pb, torch.zeros_like(pb))
        shift = (pa - pb) / z
        var = 1 + (apa - bpb) / z - shift * shift
        narrow, a, b = self._narrow(alpha, beta)
        _, n_shift, n_var = _bounds.narrow_moments(a, b)
        shift = torch.where(narrow, n_shift, shift)
        var = torch.where(narrow, n_var, var)
        return p["loc"] + p["scale"] * shift, p["scale"] * torch.sqrt(var.clamp(min=0.0))

    def _mean(self, p: Params) -> Tensor:
        return self._moments(p)[0]

    def _stddev(self, p: Params) -> Tensor:
        return self._moments(p)[1]

    def _levels(self, p: Params, q: Tensor) -> tuple[Tensor, Tensor]:
        """Return ``Phi(alpha) + q Z`` and its complement, both sums of positive terms."""
        alpha, beta = (t[..., None] for t in self._alpha_beta(p))
        z = _bounds.mass(alpha, beta)
        return _math.ndtr(alpha) + q * z, _math.ndtr(-beta) + (1 - q) * z

    def _quantile_at(self, p: Params, q: Tensor) -> Tensor:
        lower, upper = self._levels(p, q)
        z = _math.ndtri(lower, upper)
        # Narrow intervals: bisect the quadrature cdf inside [alpha, beta] instead.
        alpha, beta = (t[..., None] + torch.zeros_like(q) for t in self._alpha_beta(p))
        narrow, a, b = self._narrow(alpha, beta)
        z = torch.where(narrow, _bounds.narrow_quantile(a, b, q), z)
        y = p["loc"][..., None] + p["scale"][..., None] * z
        return y.clamp(self._lo, self._hi)

    def _quantiles(self, p: Params, levels: list[float]) -> Tensor:
        ref = p["loc"]
        return self._quantile_at(p, torch.tensor(levels, dtype=ref.dtype, device=ref.device))

    def _safe_value(self, p: Params) -> Tensor:
        return p["loc"].clamp(self._lo, self._hi)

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
        return _math.levels_last(self._quantile_at, p, p["loc"], noise)

    def _sample_direct(
        self, p: Params, sample_shape: Sequence[int], generator: torch.Generator | None
    ) -> Tensor | None:
        p, batch = self._check_params(p)
        ref = p["loc"]
        shape = tuple(int(s) for s in sample_shape) + batch + self.event_shape
        u = _math.open_uniform(shape, ref.dtype, ref.device, generator)
        lower, upper = (t[..., 0] for t in self._levels(p, u[..., None]))
        # torch.special.ndtri is differentiable; use the smaller tail for accuracy, and give
        # the branch that is not selected a harmless input so its gradient stays finite.
        use_lower = lower <= upper
        half = torch.full_like(lower, 0.5)
        tiny = torch.finfo(lower.dtype).tiny
        lo_in = torch.where(use_lower, lower, half).clamp(min=tiny)
        up_in = torch.where(use_lower, half, upper).clamp(min=tiny)
        z = torch.where(use_lower, torch.special.ndtri(lo_in), -torch.special.ndtri(up_in))
        return (p["loc"] + p["scale"] * z).clamp(self._lo, self._hi)
