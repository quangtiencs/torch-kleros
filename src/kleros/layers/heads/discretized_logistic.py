"""Mixture of discretized logistic distributions on a range of integers."""

from collections.abc import Sequence

import torch
from torch import Tensor

from kleros import _math
from kleros._typing import Noise, Params
from kleros.layers.heads._base import DistributionHead, ParamSpec

__all__ = ["IndependentMixtureDiscretizedLogistic"]

# Up to this width of a cell in standard units, d = 1/scale, the log mass of an inner
# integer is log sigma(a) + log sigma(-b) + log expm1(d), whose terms never cancel there;
# above, the terms of size d would cancel, and the mass is taken from the side of the
# cell away from the peak (design 0036, D2).
PRODUCT_WIDTH = 1.0


def _log_sigmoid(x: Tensor) -> Tensor:
    """Return ``log sigmoid(x)`` with relative accuracy everywhere, ONNX-safe.

    ``x - log1p(e^x)`` below 0 and ``-log1p(e^-x)`` above, each branch on a clamped input.
    ``F.softplus`` returns ``x`` itself above 20, which drops up to 2e-9 in float64.
    """
    neg = torch.clamp(x, max=0.0)
    pos = torch.clamp(x, min=0.0)
    return torch.where(x < 0, neg - _math.log1p(torch.exp(neg)), -_math.log1p(torch.exp(-pos)))


def _softplus(x: Tensor) -> Tensor:
    """Return ``log(1 + e^x) = -log sigmoid(-x)``, as accurate as :func:`_log_sigmoid`."""
    return -_log_sigmoid(-x)


def log_cell_mass(a: Tensor, b: Tensor, d: Tensor) -> Tensor:
    """Return ``log(sigmoid(b) - sigmoid(a))`` for ``a < b``, with ``d = b - a``.

    ``a`` and ``b`` are the ends of an integer's cell, ``(k -+ 1/2 - loc) / scale``, and
    ``d = 1 / scale`` is passed exactly. Up to ``d = 1`` the identity
    ``sigmoid(b) - sigmoid(a) = sigmoid(a) sigmoid(-b) expm1(d)`` has no cancellation.
    Above, a cell above the peak (``a >= 0``) is ``sigmoid(-a) (1 - e^delta)`` with
    ``delta = -d + softplus(-a) - softplus(-b) <= log 2 - 1``, its mirror below, and a cell
    around the peak ``1 - sigmoid(a) - sigmoid(-b)``, whose two terms add up to at most
    0.77 there. Each branch gets inputs that keep it finite where it is not selected, so
    that no gradient of an unused branch is NaN. ONNX-safe.
    """
    narrow = d <= PRODUCT_WIDTH
    product = (
        _log_sigmoid(a)
        + _log_sigmoid(-b)
        + torch.log(_math.expm1(torch.clamp(d, max=PRODUCT_WIDTH)))
    )
    dw = torch.clamp(d, min=PRODUCT_WIDTH)
    au = torch.clamp(a, min=0.0)
    above = -_softplus(au) + _math.log1mexp(-dw + _softplus(-au) - _softplus(-(au + dw)))
    bl = torch.clamp(b, max=0.0)
    below = -_softplus(-bl) + _math.log1mexp(-dw + _softplus(bl) - _softplus(bl - dw))
    a_s = torch.clamp(a, max=0.0)
    b_s = torch.maximum(torch.clamp(b, min=0.0), a_s + PRODUCT_WIDTH)
    around = _math.log1p(-(torch.sigmoid(a_s) + torch.sigmoid(-b_s)))
    wide = torch.where(a >= 0, above, torch.where(b <= 0, below, around))
    return torch.where(narrow, product, wide)


def _check_bound(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        which = "smallest" if name == "low" else "largest"
        fix = (
            f"pass {name}={int(value)}"
            if isinstance(value, float) and value.is_integer()
            else f"pass the {which} value of the target as an int"
        )
        raise ValueError(
            f"IndependentMixtureDiscretizedLogistic needs an int {name}, the {which} "
            f"integer of the target, got {value!r}; {fix}"
        )
    return value


class IndependentMixtureDiscretizedLogistic(DistributionHead):
    r"""Mixture of discretized logistic distributions on the integers ``low, ..., high``.

    Maps the network output to the weights, locations and scales of ``K`` logistic
    components for every element of the target, whose values are the integers from
    ``low`` to ``high``. Each component puts on an integer the logistic mass of its unit
    cell, and the tails beyond the range on the end values: ratings, scores, a sensor
    with a fixed resolution, the intensity of a pixel [1]_.

    Read more in the :ref:`User Guide <heads-discretized-logistic>`.

    Parameters
    ----------
    num_components : int
        Number of components ``K >= 1``.
    low, high : int
        The smallest and the largest integer of the target, ``low < high``.
    event_shape : int or tuple of int, default=()
        Shape of one target. ``()`` means one scalar target per sample.
    target_loc, target_scale : float or Tensor of shape event_shape, default=None
        Standardisation statistics of ``loc`` and ``scale``. ``None`` means 0 and 1. See
        :meth:`~kleros.layers.DistributionHead.estimate_target_stats_`.
    min_positive : float, default=1e-6
        Floor of ``scale``, relative to ``target_scale``.

    Attributes
    ----------
    num_components : int
        Number of components.
    low, high : int
        The range of the target.
    input_size : int
        Number of raw features the head expects, ``3 * K * prod(event_shape)``.

    Raises
    ------
    ValueError
        If ``num_components < 1``, ``low`` or ``high`` is not an int, ``low >= high``,
        or another argument is invalid.

    See Also
    --------
    IndependentMixtureLogistic : The continuous mixture, for targets that are not rounded.
    IndependentOrdinalLogistic : Ordered classes without a distance between them.
    IndependentBetaBinomial : Successes out of a known number of trials.
    IndependentCategorical : Classes without an order.

    Notes
    -----
    With :math:`\sigma` the logistic function, the mass of an integer :math:`k` is

    .. math::

        P(k) = \sum_{m=1}^{K} \pi_m \left(
            \sigma\!\left(\frac{k + \frac12 - \mu_m}{s_m}\right)
            - \sigma\!\left(\frac{k - \frac12 - \mu_m}{s_m}\right)\right),
        \qquad \pi = \operatorname{softmax}(\text{logits}),

    for :math:`\text{low} < k < \text{high}`; the first term is 1 at ``high`` and the
    second 0 at ``low``, so that the end values take the tails. ``logits``
    (``"logits_softmax"``, no role), ``loc`` :math:`\mu_m` (``"real"``, role
    ``"location"``) and ``scale`` :math:`s_m` (``"positive"``, role ``"scale"``) have
    shape ``(*event_shape, K)``; ``loc`` and ``scale`` are in the units of the target,
    so the cells have width 1 whatever the statistics. Other values, non-integers among
    them, have ``log_prob = -inf``: it is a log mass, without the offset of
    standardisation (SPEC §7.8). Each cell's log mass is written so that no terms
    cancel: :math:`\log\sigma(a) + \log\sigma(-b) + \log(e^{1/s} - 1)` while
    :math:`1/s \le 1`, and above from the side of the cell away from the peak. Against
    mpmath its error is within 4e-7 (float32) and 1e-13 (float64) of
    :math:`\max(1, |\log P|)`, from the peak to the far tails.

    The cdf is :math:`F(k) = \sum_m \pi_m \sigma((k + \frac12 - \mu_m)/s_m)` at
    :math:`k = \lfloor y \rfloor` inside the range. Integer quantiles
    :math:`\min\{k : F(k) \ge q\}` count the cut points whose cdf is below ``q``: exact
    tier, no bisection, and never decreasing in ``q``. The mean is
    :math:`\text{low} + \sum_{k=\text{low}}^{\text{high}-1} (1 - F(k))`, with each
    survival term from :math:`\sigma(-x)`, and the standard deviation the centred sum
    :math:`\sqrt{\sum_k P(k)(k - \text{mean})^2}`. ``transform_noise`` maps
    :math:`u \sim U(0, 1)` to the quantile at ``u``; ``rsample`` does not exist, and
    ``to_torch`` raises ``NotImplementedError``.

    :meth:`~kleros.layers.DistributionHead.entropy`,
    :math:`-\sum_k P(k) \log P(k)`, and
    :meth:`~kleros.layers.DistributionHead.expected_excess`,
    :math:`\sum_k (k - t)^+ P(k)`, sum positive terms over the
    :math:`n = \text{high} - \text{low} + 1` values; the tail means are those of
    Rockafellar and Uryasev at the integer quantile.
    :meth:`~kleros.layers.DistributionHead.crps` is the ranked probability score
    :math:`\sum_{k=\text{low}}^{\text{high}-1} (F(k) - \mathbf{1}\{y \le k\})^2`,
    linear between integers, with :math:`1 - F` from :math:`\sigma(-x)` so that both
    tails keep their relative accuracy; beyond the range the distance to it is added.
    The cdf, quantiles, moments, entropy, tail risk and score evaluate every
    component on all :math:`n` values: their cost and their exported graph grow with
    :math:`nK`.

    References
    ----------
    .. [1] Salimans, T., Karpathy, A., Chen, X. and Kingma, D. P. (2017). PixelCNN++:
       improving the PixelCNN with discretized logistic mixture likelihood and other
       modifications. *International Conference on Learning Representations*.
       :arxiv:`1701.05517`

    Examples
    --------
    >>> import torch
    >>> import kleros
    >>> head = kleros.layers.IndependentMixtureDiscretizedLogistic(
    ...     num_components=2, low=1, high=5, target_loc=3.0
    ... )
    >>> head.input_size
    6
    >>> params = head(torch.zeros(4, head.input_size))
    >>> head.quantiles(params, (0.1, 0.5, 0.9))[0]
    tensor([1., 3., 5.])
    >>> round(float(head.log_prob(params, torch.full((4,), 5.0)).exp()[0]), 4)
    0.103
    """

    has_crps = True
    has_entropy = True
    has_cvar = True

    def __init__(
        self,
        *,
        num_components: int,
        low: int,
        high: int,
        event_shape: int | Sequence[int] = (),
        target_loc: float | Tensor | None = None,
        target_scale: float | Tensor | None = None,
        min_positive: float = 1e-6,
    ) -> None:
        name = type(self).__name__
        if (
            isinstance(num_components, bool)
            or not isinstance(num_components, int)
            or num_components < 1
        ):
            raise ValueError(f"{name} needs an int num_components >= 1, got {num_components!r}")
        low, high = _check_bound("low", low), _check_bound("high", high)
        if not low < high:
            raise ValueError(
                f"{name} needs low < high, got low={low}, high={high}; a target with one "
                "value needs no head"
            )
        self.num_components = num_components
        self.low, self.high = low, high
        # Floats for comparisons with y (the tests of bounded heads read them too).
        self._lo, self._hi = float(low), float(high)
        super().__init__(
            event_shape=event_shape,
            target_loc=target_loc,
            target_scale=target_scale,
            min_positive=min_positive,
        )

    def param_specs(self) -> dict[str, ParamSpec]:
        """Declare ``logits``, ``loc`` and ``scale``, each of shape ``(*event_shape, K)``.

        The raw layout lists all logits, then all locations, then all scales, each
        flattened row-major with the component index varying fastest, as for
        :class:`IndependentMixtureLogistic`.

        Returns
        -------
        dict of str to ParamSpec
            The three distribution parameters, in raw-layout order.

        See Also
        --------
        DistributionHead.param_specs : The contract of this method.

        Examples
        --------
        >>> import kleros
        >>> head = kleros.layers.IndependentMixtureDiscretizedLogistic(
        ...     num_components=2, low=0, high=10
        ... )
        >>> {name: spec.shape for name, spec in head.param_specs().items()}
        {'logits': (2,), 'loc': (2,), 'scale': (2,)}
        """
        shape = self.event_shape + (self.num_components,)
        return {
            "logits": ParamSpec(shape, "logits_softmax"),
            "loc": ParamSpec(shape, "real", role="location"),
            "scale": ParamSpec(shape, "positive", role="scale"),
        }

    def _signature_kwargs(self) -> dict[str, object]:
        return {
            **super()._signature_kwargs(),
            "num_components": self.num_components,
            "low": self.low,
            "high": self.high,
        }

    # ------------------------------------------------------------------ support and mass

    def _in_support(self, y: Tensor) -> Tensor:
        return torch.isfinite(y) & (y == torch.floor(y)) & (y >= self._lo) & (y <= self._hi)

    def _component_log_mass(self, p: Params, k: Tensor) -> Tensor:
        """Return the log mass of each component at integers ``k`` in the range.

        ``k`` has the shape of ``loc`` with any trailing axes of its own: ``[..., K, n]``
        for the table, ``[..., K]`` at the targets.
        """
        extra = k.ndim - p["loc"].ndim
        index = (...,) + (None,) * extra
        loc, scale = p["loc"][index], p["scale"][index]
        a = (k - 0.5 - loc) / scale
        b = (k + 0.5 - loc) / scale
        inner = log_cell_mass(a, b, 1 / scale)
        lp = torch.where(k <= self._lo, _log_sigmoid(b), inner)
        return torch.where(k >= self._hi, _log_sigmoid(-a), lp)

    def _log_prob(self, p: Params, y: Tensor) -> Tensor:
        valid = self._in_support(y)
        k = torch.where(valid, y, torch.full_like(y, self._lo))
        comp = self._component_log_mass(p, k[..., None].expand_as(p["loc"]))
        lp = torch.logsumexp(torch.log_softmax(p["logits"], -1) + comp, -1)
        return torch.where(valid, lp, torch.full_like(lp, -torch.inf))

    def _values(self, ref: Tensor, last: bool = True) -> Tensor:
        """Return the integers ``low, ..., high`` (``high - 1`` without ``last``)."""
        end = self.high + 1 if last else self.high
        return torch.arange(self.low, end, dtype=ref.dtype, device=ref.device)

    def _log_masses(self, p: Params) -> tuple[Tensor, Tensor]:
        """Return the log masses over ``low, ..., high``, ``[..., *E, n]``, and the values."""
        j = self._values(p["loc"])
        comp = self._component_log_mass(p, j.expand(*p["loc"].shape, -1))
        log_w = torch.log_softmax(p["logits"], -1)[..., None]
        return torch.logsumexp(log_w + comp, -2), j

    def _masses(self, p: Params) -> tuple[Tensor, Tensor]:
        log_mass, j = self._log_masses(p)
        return torch.exp(log_mass), j

    def _cut_points(self, p: Params, x: Tensor) -> tuple[Tensor, Tensor]:
        """Return ``F`` and ``1 - F`` at the cut points ``x + 1/2``, ``x`` in a trailing axis.

        ``x`` is ``[..., *E, n]`` (or ``[n]``); both results have its shape. Each from its
        own sigmoid, so that both tails keep their relative accuracy.
        """
        w = torch.softmax(p["logits"], -1)[..., None]
        z = (x[..., None, :] + 0.5 - p["loc"][..., None]) / p["scale"][..., None]
        return (w * torch.sigmoid(z)).sum(-2), (w * torch.sigmoid(-z)).sum(-2)

    # ------------------------------------------------------------------ cdf and quantiles

    def _cdf(self, p: Params, y: Tensor) -> Tensor:
        k = torch.floor(y)
        inside = torch.clamp(k, self._lo, self._hi - 1)
        cdf, _ = self._cut_points(p, inside[..., None])
        value = cdf[..., 0]
        value = torch.where(k < self._lo, torch.zeros_like(value), value)
        return torch.where(k >= self._hi, torch.ones_like(value), value)

    def _cdf_below(self, p: Params, y: Tensor) -> Tensor:
        # Integer support: P(Y < y) = P(Y <= ceil(y) - 1).
        return self._cdf(p, torch.ceil(y) - 1)

    def _quantile_at(self, p: Params, q: Tensor) -> Tensor:
        """Return the integer quantiles at levels ``q``, ``[..., *E, L]``.

        The cdf at the cut points never decreases in float, because each sigmoid's
        argument does not, so the count of cut points below ``q`` is the quantile of the
        head's own cdf.
        """
        cdf, _ = self._cut_points(p, self._values(p["loc"], last=False))  # [..., *E, n - 1]
        count = (cdf[..., None, :] < q[..., :, None]).sum(-1).to(cdf.dtype)
        return self._lo + count

    def _quantiles(self, p: Params, levels: list[float]) -> Tensor:
        ref = p["loc"]
        return self._quantile_at(p, torch.tensor(levels, dtype=ref.dtype, device=ref.device))

    # ------------------------------------------------------------------ summaries

    def _mean(self, p: Params) -> Tensor:
        # low + sum_k P(Y > k), positive terms.
        _, sf = self._cut_points(p, self._values(p["loc"], last=False))
        return self._lo + sf.sum(-1)

    def _stddev(self, p: Params) -> Tensor:
        mass, j = self._masses(p)
        mean = self._mean(p)[..., None]
        return torch.sqrt((mass * (j - mean) ** 2).sum(-1))

    def _entropy(self, p: Params) -> Tensor:
        # -sum_k P(k) log P(k): positive terms, the log mass from its own form.
        log_mass, _ = self._log_masses(p)
        return -(torch.exp(log_mass) * log_mass).sum(-1)

    def _excess(self, mass: Tensor, j: Tensor, k: Tensor, upper: bool) -> Tensor:
        """Return ``sum_j (j - k)+ P(j)`` (or ``(k - j)+``) for ``k`` with trailing level axes."""
        extra = k.ndim - (mass.ndim - 1)
        index = (...,) + (None,) * extra + (slice(None),)
        gap = j - k[..., None] if upper else k[..., None] - j
        return (torch.relu(gap) * mass[index]).sum(-1)

    def _expected_excess(self, p: Params, k: Tensor) -> Tensor:
        mass, j = self._masses(p)
        return self._excess(mass, j, k, upper=True)

    def _expected_deficit(self, p: Params, k: Tensor) -> Tensor:
        mass, j = self._masses(p)
        return self._excess(mass, j, k, upper=False)

    def _tail_means(self, p: Params, levels: list[float], upper: bool) -> Tensor:
        # Rockafellar and Uryasev at the integer quantile, which is exact.
        q = self._quantiles(p, levels)
        mass, j = self._masses(p)
        inv = [1 / (1 - lv) if upper else 1 / lv for lv in levels]
        weight = torch.tensor(inv, dtype=q.dtype, device=q.device)
        part = self._excess(mass, j, q, upper)
        return q + part * weight if upper else q - part * weight

    def _crps(self, p: Params, y: Tensor) -> Tensor:
        # The ranked probability score over the cut points, F^2 below y and (1 - F)^2
        # above, each from its own sigmoid; the cell of y is split at y (linear between
        # integers), and a target beyond the range adds its distance to it (SPEC §9.5).
        cdf, sf = self._cut_points(p, self._values(p["loc"], last=False))
        j = self._values(p["loc"], last=False)
        yc = torch.clamp(y, self._lo, self._hi)
        m = torch.floor(yc)[..., None]
        t = (yc[..., None] - m).expand_as(cdf)
        below = torch.where(
            j < m, torch.ones_like(cdf), torch.where(j == m, t, torch.zeros_like(cdf))
        )
        terms = below * cdf * cdf + (1 - below) * sf * sf
        return terms.sum(-1) + (y - yc).abs()

    def _safe_value(self, p: Params) -> Tensor:
        mean = (torch.softmax(p["logits"], -1) * p["loc"]).sum(-1)
        return torch.clamp(torch.round(mean), self._lo, self._hi)

    # ------------------------------------------------------------------ sampling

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
        return _math.levels_last(self._quantile_at, p, p["loc"][..., 0], noise)
