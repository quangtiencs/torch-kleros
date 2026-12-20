"""Censored normal (Tobit) distribution head."""

import math
from collections.abc import Callable, Sequence
from statistics import NormalDist

import torch
from torch import Tensor

from kleros import _math
from kleros._typing import Noise, Params
from kleros.layers.heads import _bounds
from kleros.layers.heads._base import DistributionHead
from kleros.layers.heads._location_scale import _LocationScaleHead
from kleros.layers.heads.truncated_normal import _mills_many, _ratio, _upper_partial

__all__ = ["IndependentCensoredNormal"]


def _squared_cdf_excess(x: Tensor) -> Tensor:
    """Return the integral of ``Phi(t)^2`` up to ``x``, minus ``max(x, 0)``.

    The integral is ``x Phi(x)^2 + 2 Phi(x) pdf(x) - Phi(sqrt(2) x) / sqrt(pi)``; it grows
    as ``x``. Without that part the function is bounded, between ``-1 / sqrt(pi)`` and
    0.11, so that two values far above 0 subtract without losing the difference of their
    arguments, which the CRPS takes in original units instead.
    """
    tail = _math.ndtr(-x.abs())
    positive = x > 0
    cdf = torch.where(positive, 1 - tail, tail)
    square = torch.where(positive, -tail * (2 - tail), tail * tail)  # Phi^2 - [x > 0]
    return x * square + 2 * cdf * _bounds.pdf(x) - _math.ndtr(_math.SQRT_2 * x) / math.sqrt(math.pi)


def _survival_integral(c: Tensor, beta: Tensor, length: Tensor) -> Tensor:
    """Return ``int_c^beta Q(t) dt`` for ``c <= beta``, ``Q`` the normal survival function.

    ``length = beta - c`` from original units; ``beta`` may be infinite. By parts it is
    ``Q(c) (U + L Q(beta)/Q(c))`` with ``U`` of :func:`_upper_partial`, two positive
    terms, from ``c >= 0``; at or below the median the mirror ``L - int Phi`` keeps at
    least half of ``L``, and across it the two pieces from 0 (served).
    """
    zero, one = torch.zeros_like(c), torch.ones_like(c)

    def from_point(a: Tensor, w: Tensor) -> Tensor:
        # int_a^{a+w} Q / Q(a) for a >= 0, w possibly infinite.
        inf_w = torch.isinf(w)
        ws = torch.where(inf_w, one, w)
        (inv_a, _), (inv_b, _) = _mills_many(a, a + ws)
        r = torch.where(inf_w, zero, _ratio(a, ws, inv_a, inv_b))
        return _upper_partial(a, w) + torch.where(inf_w, zero, ws * r)

    log_ndtr = _math.log_ndtr_safe
    up = c >= 0
    below = (beta <= 0) & ~up
    across = ~(up | below)
    cu = torch.where(up, c, zero)
    upper = torch.exp(log_ndtr(-cu)) * from_point(cu, torch.where(up, length, one))
    bl = torch.where(below, -beta, zero)
    ll = torch.where(below, length, zero)
    lower = ll - torch.exp(log_ndtr(-bl)) * from_point(bl, ll)
    v = torch.where(across, -c, zero)
    bm = torch.where(across, beta, one)
    half = 0.5 * (from_point(zero, bm) - from_point(zero, v))
    middle = v + half
    return torch.where(up, upper, torch.where(below, lower, middle))


class IndependentCensoredNormal(_LocationScaleHead):
    r"""Censored normal (Tobit) head for readings clipped at ``low`` and ``high``.

    Maps the network output to the location and scale of a latent normal variable that is
    observed only through ``clip(y, low, high)``, for every element of the target. It suits
    sensors that saturate, scores with a floor or a ceiling, and demand capped by stock: a
    reading at a bound means "at or beyond the bound", which a normal head would treat as
    an exact value.

    Read more in the :ref:`User Guide <heads-censored-normal>`.

    Parameters
    ----------
    low, high : float, default=None
        Censoring bounds in original units; ``None`` means uncensored on that side. At least
        one is needed and ``low < high``.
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
    IndependentTruncatedNormal : Values that cannot leave the bounds, without atoms.
    IndependentNormal : No censoring.

    Notes
    -----
    The support is ``[low, high]`` with atoms at the bounds. With :math:`\mu` = ``loc``
    and :math:`\sigma` = ``scale`` of the latent normal (``"real"`` and ``"positive"``, roles
    ``"location"`` and ``"scale"``), :math:`\alpha = (\text{low} - \mu)/\sigma` and
    :math:`\beta = (\text{high} - \mu)/\sigma`, the likelihood mixes masses and a density:

    .. math::

        \log p(y) =
        \begin{cases}
            \log \Phi(\alpha) & y = \text{low} \\
            \log \Phi(-\beta) & y = \text{high} \\
            \log \varphi((y - \mu)/\sigma) - \log \sigma & \text{low} < y < \text{high}
        \end{cases}

    which is the standard Tobit likelihood. The comparison with the bounds is exact, so pass
    the clipped readings as they are. The cdf is :math:`\Phi((y - \mu)/\sigma)` on
    ``[low, high)`` and 1 from ``high``; quantiles are closed form,
    ``clip(loc + scale * z_q, low, high)``. The mean and the variance integrate the clipped
    variable; the variance is the centred second moment, the integral of
    :math:`(y - \text{mean})^2` over the interval plus each point mass at a bound times
    its squared distance to the mean, so no large moments cancel, and narrow intervals
    use Gauss-Legendre quadrature. Samples are ``clip(loc + scale * eps, low, high)``, so
    ``rsample`` is available. ``to_torch`` raises ``NotImplementedError``.

    :meth:`~kleros.layers.DistributionHead.crps` has a closed form [1]_: with :math:`F`
    the cdf of the latent normal, the integral of :math:`F^2` from ``low`` to :math:`y`
    plus that of :math:`(1 - F)^2` from :math:`y` to ``high``, each from
    :math:`\int_{-\infty}^{x} \Phi^2 = x \Phi(x)^2 + 2 \Phi(x) \varphi(x)
    - \Phi(\sqrt{2} x) / \sqrt{\pi}`. The library subtracts the bounded part of that
    integral only, and takes the rest as a difference in original units, so the score is
    never negative and keeps its accuracy when the latent normal is far beyond a bound.
    :class:`~kleros.losses.CRPSLoss` trains the head with it, as an alternative to the
    likelihood; the gradient of the score in ``y`` is bounded by 1.

    :meth:`~kleros.layers.DistributionHead.expected_excess` is
    :math:`\sigma \int_c^\beta Q(t) dt` with :math:`Q` the latent normal's survival
    function and :math:`c` the standardised :math:`\max(k, \text{low})`, plus
    ``low - k`` below ``low``: the atom at ``high`` adds nothing above it, and the one at
    ``low`` its distance. Above the median the integral is :math:`Q(c)` times two
    positive terms from the Mills ratio (the pieces of
    :class:`IndependentTruncatedNormal`), below it its mirror, so a threshold far in a
    tail keeps its relative accuracy. ``upper_cvar`` and ``lower_cvar`` are the quantile
    plus the excess over the tail mass (Rockafellar and Uryasev), the atoms included.
    The entropy does not exist: the distribution mixes atoms and a density.

    References
    ----------
    .. [1] Jordan, A., Krueger, F. and Lerch, S. (2019). Evaluating probabilistic
       forecasts with scoringRules. Journal of Statistical Software, 90(12), 1-37.
       :doi:`10.18637/jss.v090.i12`

    Examples
    --------
    >>> import torch
    >>> import kleros
    >>> head = kleros.layers.IndependentCensoredNormal(event_shape=1, low=0.0)
    >>> # raw is unconstrained; the head keeps scale > 0
    >>> params = head(torch.zeros(3, head.input_size))
    >>> head.log_prob(params, torch.tensor([[0.0], [0.5], [-1.0]]))
    tensor([[-0.6931],
            [-0.8126],
            [   -inf]])
    """

    has_crps = True
    has_cvar = True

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
        self._lo, self._hi = _bounds.check_bounds("IndependentCensoredNormal", low, high)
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

    def _in_support(self, y: Tensor) -> Tensor:
        return torch.isfinite(y) & (y >= self._lo) & (y <= self._hi)

    def _log_prob(self, p: Params, y: Tensor) -> Tensor:
        log_ndtr: Callable[[Tensor], Tensor] = _math.log_ndtr
        alpha, beta = self._alpha_beta(p)
        z = (y - p["loc"]) / p["scale"]
        lp = _math.normal_log_pdf(z) - torch.log(p["scale"])
        if self.low is not None:
            a = torch.where(torch.isfinite(alpha), alpha, torch.zeros_like(alpha))
            lp = torch.where(y == self._lo, log_ndtr(a), lp)
        if self.high is not None:
            b = torch.where(torch.isfinite(beta), beta, torch.zeros_like(beta))
            lp = torch.where(y == self._hi, log_ndtr(-b), lp)
        inside = (y >= self._lo) & (y <= self._hi)
        return torch.where(inside, lp, torch.full_like(lp, -torch.inf))

    def _cdf(self, p: Params, y: Tensor) -> Tensor:
        c = _math.ndtr((y - p["loc"]) / p["scale"])
        c = torch.where(y < self._lo, torch.zeros_like(c), c)
        return torch.where(y >= self._hi, torch.ones_like(c), c)

    def _cdf_below(self, p: Params, y: Tensor) -> Tensor:
        # Atoms at both bounds: P(Y < low) = 0, and P(Y < high) excludes the mass at high.
        c = _math.ndtr((y - p["loc"]) / p["scale"])
        c = torch.where(y <= self._lo, torch.zeros_like(c), c)
        return torch.where(y > self._hi, torch.ones_like(c), c)

    def _crps(self, p: Params, y: Tensor) -> Tensor:
        # The integral of F^2 from low to y, plus that of (1 - F)^2 from y to high, with F
        # the latent normal cdf. Each is a difference of the integral A of Phi^2 (or of
        # its mirror), and A(x) = max(x, 0) + R(x) with R bounded: the linear parts are
        # differences taken in original units, the rest is R(z) - R(alpha) below y and
        # R(-z) - R(-beta) above.
        loc, scale = p["loc"], p["scale"]
        inside = y.clamp(self._lo, self._hi)
        z = (inside - loc) / scale
        below, above = _squared_cdf_excess(z), _squared_cdf_excess(-z)
        rise_from, fall_from = loc, loc
        if self.low is not None:
            below = below - _squared_cdf_excess((self._lo - loc) / scale)
            rise_from = loc.clamp(min=self._lo)
        if self.high is not None:
            above = above - _squared_cdf_excess((loc - self._hi) / scale)
            fall_from = loc.clamp(max=self._hi)
        # Each integral is non-negative; rounding may leave one a few ulp below 0.
        lower = ((inside - rise_from).clamp(min=0) + scale * below).clamp(min=0)
        upper = ((fall_from - inside).clamp(min=0) + scale * above).clamp(min=0)
        # A target beyond a bound adds its distance to the bound.
        return lower + upper + (y - inside).abs()

    def _moments(self, p: Params) -> tuple[Tensor, Tensor]:
        loc, scale = p["loc"], p["scale"]
        alpha, beta = self._alpha_beta(p)
        pa, pb = _bounds.pdf(alpha), _bounds.pdf(beta)
        apa = torch.where(torch.isfinite(alpha), alpha * pa, torch.zeros_like(pa))
        bpb = torch.where(torch.isfinite(beta), beta * pb, torch.zeros_like(pb))
        # Interior integrals over [alpha, beta]: int pdf, int t pdf, int t^2 pdf.
        m0, m1 = _bounds.mass(alpha, beta), pa - pb
        m2 = m0 + apa - bpb
        narrow = (beta - alpha) < _bounds.NARROW
        a = torch.where(narrow, alpha, torch.zeros_like(alpha))
        b = torch.where(narrow, beta, a + _bounds.NARROW)
        m0 = torch.where(narrow, _bounds.integrate(_bounds.pdf, a, b), m0)
        m1 = torch.where(narrow, _bounds.integrate(lambda t: t * _bounds.pdf(t), a, b), m1)
        m2 = torch.where(narrow, _bounds.integrate(lambda t: t * t * _bounds.pdf(t), a, b), m2)
        mean = loc * m0 + scale * m1
        p_low = _math.ndtr(alpha) if self.low is not None else torch.zeros_like(loc)
        p_high = _math.ndtr(-beta) if self.high is not None else torch.zeros_like(loc)
        if self.low is not None:
            mean = mean + self._lo * p_low
        if self.high is not None:
            mean = mean + self._hi * p_high
        d = loc - mean
        var = d * d * m0 + 2 * scale * d * m1 + scale * scale * m2
        if self.low is not None:
            var = var + p_low * (self._lo - mean) ** 2
        if self.high is not None:
            var = var + p_high * (self._hi - mean) ** 2
        return mean, torch.sqrt(var.clamp(min=0.0))

    def _mean(self, p: Params) -> Tensor:
        return self._moments(p)[0]

    def _stddev(self, p: Params) -> Tensor:
        return self._moments(p)[1]

    def _excess_in(self, p: Params, k: Tensor, *, upper: bool) -> Tensor:
        """Return ``E[(Y - k)+]`` (``upper``) or ``E[(k - Y)+]``, the mirror.

        ``Y = clip(X, low, high)``: ``scale`` times the integral of the latent survival
        function from ``k`` to ``high``, plus ``low - k`` for a threshold below ``low``.
        """
        loc, scale = p["loc"], p["scale"]
        lo, hi = (self._lo, self._hi) if upper else (-self._hi, -self._lo)
        kk, mu = (k, loc) if upper else (-k, -loc)
        beta = _bounds.standardised(mu, scale, hi)
        c = torch.minimum((torch.maximum(kk, torch.full_like(kk, lo)) - mu) / scale, beta)
        if math.isfinite(hi):
            length = ((hi - torch.maximum(kk, torch.full_like(kk, lo))) / scale).clamp(min=0.0)
        else:  # a constant, not inf / scale, whose gradient in scale is nan
            length = torch.full_like(kk, math.inf)
        inside = scale * _survival_integral(c, beta, length)
        if math.isfinite(lo):
            inside = inside + torch.relu(lo - kk)
        return inside

    def _expected_excess(self, p: Params, k: Tensor) -> Tensor:
        return self._excess_in(p, k, upper=True)

    def _expected_deficit(self, p: Params, k: Tensor) -> Tensor:
        return self._excess_in(p, k, upper=False)

    def _tail_means(self, p: Params, levels: list[float], upper: bool) -> Tensor:
        return DistributionHead._tail_means(self, p, levels, upper)

    def _standard_quantiles(self, levels: list[float]) -> list[float]:
        return [NormalDist().inv_cdf(q) for q in levels]

    def _quantiles(self, p: Params, levels: list[float]) -> Tensor:
        return super()._quantiles(p, levels).clamp(self._lo, self._hi)

    def _safe_value(self, p: Params) -> Tensor:
        return p["loc"].clamp(self._lo, self._hi)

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
        return (p["loc"] + p["scale"] * noise).clamp(self._lo, self._hi)
