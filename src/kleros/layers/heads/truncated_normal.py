"""Truncated normal distribution head."""

import math
from collections.abc import Callable, Sequence

import torch
from torch import Tensor

from kleros import _math
from kleros._typing import Noise, Params
from kleros.layers.heads import _bounds
from kleros.layers.heads._location_scale import _LocationScaleHead

__all__ = ["IndependentTruncatedNormal"]


# Beyond FAR standard deviations from loc, quantiles next to a bound are offsets from it.
FAR = 20.0


def _log_mills_series(x: Tensor) -> Tensor:
    """``log(x * R(x))`` for ``x >= FAR``, ``R`` the normal Mills ratio, from its series."""
    r = 1 / (x * x)
    return _math.log1p(r * (-1 + r * (3 + r * (-15 + r * 105))))


def _tail_offset(a: Tensor, t: Tensor) -> Tensor:
    """Return ``d >= 0`` with ``log Phi(-(a + d)) - log Phi(-a) = t``, for ``a >= FAR``.

    With the Mills ratio ``R``, the left side is ``-a d - d^2 / 2 - log1p(d / a)`` plus the
    difference of :func:`_log_mills_series`, all of the size of the result. Newton's
    method from ``d = -t / a``, the exponential limit, converges in three steps.
    """
    d = -t / a
    for _ in range(3):
        x = a + d
        h = -d * (a + 0.5 * d) - _math.log1p(d / a) + _log_mills_series(x)
        h = h - _log_mills_series(a) - t
        d = (d + h / (x + 1 / x)).clamp(min=0.0)
    return d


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
        :meth:`~kleros.layers.DistributionHead.estimate_target_stats_`.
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
    ``log_ndtr`` on the training path. The cdf, moments and quantiles work with
    :math:`\log Z` and logs of tail probabilities from ONNX-safe functions, so an interval
    that keeps a vanishing share of the parent normal (:math:`\Phi(-40) \approx 10^{-350}`,
    below even float64) stays exact; :math:`Z` itself would underflow below about
    :math:`10^{-38}` in float32. When the density varies little over the interval (it is
    narrower than half a standard deviation, scaled by :math:`1 + |c|` with :math:`c` its
    point nearest 0), the closed forms subtract nearly equal values, so the cdf and
    quantiles use 5-point Gauss-Legendre quadrature of the density scaled to 1 at
    :math:`c` instead; the moments do so on every interval narrower than half a standard
    deviation, with four pieces. In float32, the moments lose precision when the interval
    keeps less than about 0.1 % of the parent mass (the interval lies several standard
    deviations beyond ``loc``, and ``loc + scale * shift`` cancels); use float64 inputs
    there.

    Quantiles have the closed form
    :math:`\mu + \sigma \Phi^{-1}(\Phi(\alpha) + q Z)`. Its level is formed in log space,
    as :math:`\log \Phi(\beta) + \log(q + (1 - q) \Phi(\alpha) / \Phi(\beta))` below the
    median and the mirror above it, and inverted by the ONNX-safe ``ndtri_log`` ("erf"
    tier). When a bound lies more than 20 standard deviations from ``loc``, the quantile
    is the bound plus ``scale`` times its distance from it, solved for by three Newton
    steps on the series of the Mills ratio: :math:`\mu + \sigma z` would cancel there,
    in float32 down to one ulp of ``loc``. ``transform_noise``, ``sample`` and
    ``rsample`` apply it to ``U(0, 1)`` noise; ``rsample`` differentiates through it.
    ``to_torch`` raises ``NotImplementedError``.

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
        log_ndtr: Callable[[Tensor], Tensor] = _math.log_ndtr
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

    def _narrow(
        self, alpha: Tensor, beta: Tensor, *, tail_aware: bool = True
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Mask of narrow intervals, and ``alpha``, ``beta`` made harmless elsewhere.

        For the cdf and quantiles (``tail_aware``), narrow means that the density varies
        little over the interval, so quadrature is exact to rounding: its width times
        ``1 + |c|``, with ``c`` the point nearest 0, is below ``NARROW``. A wider interval
        far in a tail uses the log-space closed forms, which do not cancel there. The
        moments use the width alone: their closed-form variance cancels on any narrow
        interval.
        """
        c = torch.minimum(torch.maximum(torch.zeros_like(alpha), alpha), beta)
        width = (beta - alpha) * (1 + c.abs()) if tail_aware else beta - alpha
        narrow = width < _bounds.NARROW  # False for an infinite bound
        a = torch.where(narrow, alpha, torch.zeros_like(alpha))
        return narrow, a, torch.where(narrow, beta, a + _bounds.NARROW)

    def _cdf(self, p: Params, y: Tensor) -> Tensor:
        alpha, beta = self._alpha_beta(p)
        z = (y.clamp(self._lo, self._hi) - p["loc"]) / p["scale"]
        # A ratio of masses in log space: both underflow when the interval is far in a tail.
        below = z <= alpha  # mass(alpha, alpha) = 0, whose log is -inf
        zw = torch.where(below, torch.maximum(alpha + 1, beta), z)
        log_ratio = _bounds.log_mass_safe(alpha, zw) - _bounds.log_mass_safe(alpha, beta)
        wide = torch.where(below, torch.zeros_like(z), torch.exp(log_ratio).clamp(0.0, 1.0))
        narrow, a, b = self._narrow(alpha, beta)
        zn = torch.minimum(torch.maximum(torch.where(narrow, z, a), a), b)
        f = _bounds.scaled_pdf(a, b)
        close = _bounds.integrate(f, a, zn) / _bounds.integrate(f, a, b)
        return torch.where(narrow, close.clamp(0.0, 1.0), wide)

    def _moments(self, p: Params) -> tuple[Tensor, Tensor]:
        alpha, beta = self._alpha_beta(p)
        # pdf / Z as exp(log pdf - log Z): both underflow far in a tail, their ratio does not.
        log_z = _bounds.log_mass_safe(alpha, beta)
        ra = torch.exp(_bounds.log_pdf(alpha) - log_z)
        rb = torch.exp(_bounds.log_pdf(beta) - log_z)
        # alpha * pdf(alpha) is 0 at an infinite bound.
        ara = torch.where(torch.isfinite(alpha), alpha * ra, torch.zeros_like(ra))
        brb = torch.where(torch.isfinite(beta), beta * rb, torch.zeros_like(rb))
        shift = ra - rb
        var = 1 + (ara - brb) - shift * shift
        narrow, a, b = self._narrow(alpha, beta, tail_aware=False)
        _, n_shift, n_var = _bounds.narrow_moments(a, b)
        shift = torch.where(narrow, n_shift, shift)
        var = torch.where(narrow, n_var, var)
        return p["loc"] + p["scale"] * shift, p["scale"] * torch.sqrt(var.clamp(min=0.0))

    def _mean(self, p: Params) -> Tensor:
        return self._moments(p)[0]

    def _stddev(self, p: Params) -> Tensor:
        return self._moments(p)[1]

    def _log_levels(self, p: Params, q: Tensor) -> tuple[Tensor, Tensor]:
        """Return the logs of ``Phi(alpha) + q Z`` and of ``Phi(-beta) + (1 - q) Z``.

        Below the median both bounds' masses can underflow, so the lower level is
        ``log Phi(beta) + log(q + (1 - q) exp(log Phi(alpha) - log Phi(beta)))``; above it,
        the mirror for the upper level. Across the median the plain sums stay above 0.19.
        """
        alpha, beta = (t[..., None] + torch.zeros_like(q) for t in self._alpha_beta(p))
        log_ndtr = _math.log_ndtr_safe
        below, above = beta <= 0, alpha >= 0
        al = torch.where(below, alpha, torch.full_like(alpha, -1.0))
        bl = torch.where(below, beta, torch.zeros_like(beta))
        lb = log_ndtr(bl)
        low_lower = lb + torch.log(q + (1 - q) * torch.exp(log_ndtr(al) - lb))
        au = torch.where(above, alpha, torch.zeros_like(alpha))
        bu = torch.where(above, beta, torch.ones_like(beta))
        la = log_ndtr(-au)
        high_upper = la + torch.log((1 - q) + q * torch.exp(log_ndtr(-bu) - la))
        am = torch.where(below | above, torch.full_like(alpha, -1.0), alpha)
        bm = torch.where(below | above, torch.ones_like(beta), beta)
        z = _bounds.mass(am, bm)
        mid_lower = torch.log(_math.ndtr(am) + q * z)
        mid_upper = torch.log(_math.ndtr(-bm) + (1 - q) * z)
        # The complement of the small level is 1 - exp(level), at least 0.5: log1p keeps it.
        low_upper = _math.log1p(-torch.exp(low_lower))
        high_lower = _math.log1p(-torch.exp(high_upper))
        lower = torch.where(below, low_lower, torch.where(above, high_lower, mid_lower))
        upper = torch.where(below, low_upper, torch.where(above, high_upper, mid_upper))
        return lower, upper

    def _quantile_at(self, p: Params, q: Tensor) -> Tensor:
        log_lower, log_upper = self._log_levels(p, q)
        z = _math.ndtri_log(log_lower, log_upper)
        # Narrow intervals: bisect the quadrature cdf inside [alpha, beta] instead.
        alpha, beta = (t[..., None] + torch.zeros_like(q) for t in self._alpha_beta(p))
        narrow, a, b = self._narrow(alpha, beta)
        z = torch.where(narrow, _bounds.narrow_quantile(a, b, q), z)
        scale = p["scale"][..., None]
        y = p["loc"][..., None] + scale * z
        # A bound far in the tail: loc + scale * z cancels, and z itself cannot hold its
        # small distance from the bound, so that distance is solved for directly.
        far_low, far_high = (alpha >= FAR) & ~narrow, (beta <= -FAR) & ~narrow
        safe = torch.full_like(alpha, FAR)
        a_low = torch.where(far_low, alpha, safe)
        b_low = torch.where(far_low, beta, torch.full_like(beta, math.inf))
        a_high = torch.where(far_high, -beta, safe)
        b_high = torch.where(far_high, -alpha, torch.full_like(alpha, math.inf))
        log_ndtr = _math.log_ndtr_safe
        # log of the level's share of the mass, counted from the near bound
        expm1, log1p = _math.expm1, _math.log1p
        t_low = log1p(q * expm1(log_ndtr(-b_low) - log_ndtr(-a_low)))
        t_high = log1p((1 - q) * expm1(log_ndtr(-b_high) - log_ndtr(-a_high)))
        d_low, d_high = _tail_offset(a_low, t_low), _tail_offset(a_high, t_high)
        y = torch.where(far_low, self._lo + scale * d_low, y)
        y = torch.where(far_high, self._hi - scale * d_high, y)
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
