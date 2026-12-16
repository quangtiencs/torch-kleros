"""Alpha-stable distribution head with learned alpha and beta (design 0028)."""

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Self

import torch
from torch import Tensor, nn

from kleros import _math
from kleros._typing import Noise, Params
from kleros.layers.heads import _stable
from kleros.layers.heads._base import ParamSpec, _expand_per_element, _observed_quantiles
from kleros.layers.heads._location_scale import _LocationScaleHead

__all__ = ["IndependentStable"]

# alpha = ALPHA_MIN + (2 - ALPHA_MIN) sigmoid(theta). At ALPHA_MIN, float32 draws reach 7e21
# and the 1e-4 quantile 4e14; at alpha = 0.1 float32 draws overflow (D3).
ALPHA_MIN = 0.25
ALPHA_START = 1.5
# estimate_alpha_beta_ keeps alpha and |beta| this far inside their bounds, where the links
# still have a gradient.
_INSIDE = 1e-3
# McCulloch's quantile ratios need the 5 % and 95 % quantiles of every element.
MIN_VALUES = 20


def alpha_from_raw(theta: Tensor) -> Tensor:
    """Return ``alpha`` in ``(ALPHA_MIN, 2)`` from the head's weight ``theta``."""
    return ALPHA_MIN + (2 - ALPHA_MIN) * torch.sigmoid(theta)


def raw_from_alpha(alpha: Tensor) -> Tensor:
    """Return the weight ``theta`` with ``alpha_from_raw(theta) == alpha``."""
    return torch.logit((alpha - ALPHA_MIN) / (2 - ALPHA_MIN))


class IndependentStable(_LocationScaleHead):
    r"""Alpha-stable distribution head with learned tail index and skewness.

    Maps the network output to the location and scale of an independent
    :math:`\alpha`-stable distribution for every element of the target, and learns its
    tail index :math:`\alpha` and skewness :math:`\beta`: two
    :term:`distribution parameters <distribution parameters>` of the head itself, one of
    each per element of the target, shared by every row and trained with the network.
    Stable laws are the limits of sums of independent terms, so they model aggregated
    shocks: returns, noise with impulses, heavy-tailed measurement errors. They contain the
    normal (:math:`\alpha = 2`), Cauchy (:math:`\alpha = 1`, :math:`\beta = 0`) and Lévy
    (:math:`\alpha = 1/2`, :math:`\beta = 1`) distributions.

    Read more in the :ref:`User Guide <heads-stable>`.

    Parameters
    ----------
    event_shape : int or tuple of int, default=()
        Shape of one target. ``()`` means one scalar target per sample.
    target_loc, target_scale : float or Tensor of shape event_shape, default=None
        Standardisation statistics. ``None`` means 0 and 1. See
        :meth:`estimate_target_stats_`, which uses the median and half the interquartile
        range, with or without ``robust=True``: the mean and the variance need not exist.
    min_positive : float, default=1e-6
        Floor of ``scale``, relative to ``target_scale``.

    Attributes
    ----------
    alpha_raw, beta_raw : torch.nn.Parameter of shape event_shape
        Unconstrained weights of :math:`\alpha` and :math:`\beta`; see Notes. They start
        at :math:`\alpha = 1.5` and :math:`\beta = 0`, or at the values of
        :meth:`estimate_alpha_beta_`.
    alpha : Tensor of shape event_shape
        Current tail index, :math:`1/4 < \alpha < 2`, differentiable in ``alpha_raw``.
    beta : Tensor of shape event_shape
        Current skewness, :math:`-1 < \beta < 1`, differentiable in ``beta_raw``.
    input_size : int
        Number of raw features the head expects, ``2 * prod(event_shape)``.

    Raises
    ------
    ValueError
        If an argument is invalid, for example ``min_positive <= 0``.

    See Also
    --------
    IndependentStudentTLearnedDf : Learned power tails with a mean and a variance.
    IndependentCauchy : The fixed case :math:`\alpha = 1`, :math:`\beta = 0`.
    IndependentLevy : The fixed case :math:`\alpha = 1/2`, :math:`\beta = 1`, location 0.
    IndependentNormal : The limit :math:`\alpha = 2`.

    Notes
    -----
    The distribution is defined by its characteristic function, in Nolan's S0
    parameterisation [1]_: for :math:`\alpha \ne 1`,

    .. math::

        \log \mathbb{E}\, e^{itY} = i\mu t - |\sigma t|^\alpha \left(1 + i\beta
        \tan\frac{\pi\alpha}{2} \operatorname{sign}(t)
        \left(|\sigma t|^{1-\alpha} - 1\right)\right)

    and its limit for :math:`\alpha = 1`,
    :math:`i\mu t - |\sigma t|(1 + i\beta \tfrac{2}{\pi}\operatorname{sign}(t)
    \log|\sigma t|)`, with :math:`\mu` = ``loc`` (``"real"``, role ``"location"``) and
    :math:`\sigma` = ``scale`` (``"positive"``, role ``"scale"``) from raw, and
    :math:`\alpha` = ``alpha`` (``"positive"``) and :math:`\beta` = ``beta``
    (``"real"``) from the head's weights (``source="head"``, no role):

    .. math::

        \alpha = \tfrac14 + \tfrac74 \operatorname{sigmoid}(\theta_\alpha), \qquad
        \beta = \tanh(\theta_\beta).

    S0 is a location-scale family that is continuous in :math:`\alpha` and
    :math:`\beta`, so that standardisation is affine and gradients exist through
    :math:`\alpha = 1`; S1, the parameterisation of ``scipy.stats.levy_stable`` by
    default, moves its mode by :math:`\beta\sigma\tan(\pi\alpha/2)`, which diverges at
    :math:`\alpha = 1`. :math:`\beta > 0` puts the heavier tail on the right; the tails
    decay as :math:`|y|^{-1-\alpha}`, except the light one of :math:`|\beta| = 1`,
    :math:`\alpha < 1`, which ends at a bound.

    There is no closed form of the density. ``log_prob`` and ``cdf`` compute Nolan's
    integral over an angle [2]_, rewritten so that it is continuous through
    :math:`\alpha = 1` and keeps its digits near :math:`\alpha = 2`, with Gauss–Legendre
    nodes (8 in float32, 16 in float64) on 20 pieces, split where its integrand crosses
    10 levels, found by 40 steps of bisection, and at 9 fixed points. Near the Cauchy
    distribution, where :math:`\rho = |\alpha - 1 + 2i\beta/\pi|` is below
    :math:`10^{-2}` in float32 and :math:`3 \cdot 10^{-4}` in float64 (:math:`10^{-4}`
    for the cdf), a second-order expansion around it replaces the integral.

    For :math:`|\beta| \le 0.99` and :math:`|z| \le 10^3`, against mpmath, the absolute
    error of the log density is below :math:`3 \cdot 10^{-11}` in float64 and the
    relative error of the smaller tail of the cdf below :math:`4 \cdot 10^{-11}`. In
    float32 they are :math:`2 \cdot 10^{-7}` and :math:`10^{-7}` in the median and
    :math:`1.5 \cdot 10^{-6}` and :math:`7 \cdot 10^{-7}` at the 99th percentile, and at
    most :math:`6 \cdot 10^{-5}` and :math:`5 \cdot 10^{-6}` near :math:`\alpha = 1`
    (design 0028). The light tail of :math:`|\beta| = 1` beyond its mode is less accurate.
    Gradients in ``loc``, ``scale``, :math:`\alpha` and :math:`\beta` come from autograd
    through the nodes. One evaluation costs about 30 µs per element in float32 and 90 µs
    in float64 on one CPU thread, and the backward pass keeps about 40 KB per element in
    float32.

    ``mean`` and ``stddev`` are not served: the variance does not exist for
    :math:`\alpha < 2`, nor the mean for :math:`\alpha \le 1`, and the summaries of a head
    cannot depend on its weights. The default summaries are the quantiles ``p50`` and
    ``p90`` only. Quantiles are ``loc + scale * z_q`` with ``z_q`` from a float64
    bisection of the cdf in Python for the head's current :math:`\alpha` and
    :math:`\beta`, one per level and element, cached; they have no gradient in
    :math:`\alpha` or :math:`\beta`. The exporters freeze both, so the exported graph holds
    ``z_q`` as a constant and only arithmetic. ``sample`` and ``rsample`` use the
    Chambers–Mallows–Stuck method [3]_ [4]_ in a form without the cancellation of S0 near
    :math:`\alpha = 1`, so samples have a gradient in every distribution parameter;
    :meth:`~kleros.layers.DistributionHead.base_noise` draws standard S0 noise for the
    head's current :math:`\alpha` and :math:`\beta`. The entropy, the tail risk and the
    CRPS have no closed form, and there is no KL divergence. No extra is needed.

    :meth:`estimate_alpha_beta_` starts :math:`\alpha` and :math:`\beta` at McCulloch's
    quantile estimates [5]_ from training targets.

    References
    ----------
    .. [1] Nolan, J. P. (2020). Univariate stable distributions: models for heavy tailed
       data. Springer. :doi:`10.1007/978-3-030-52915-4`
    .. [2] Nolan, J. P. (1997). Numerical calculation of stable densities and distribution
       functions. Communications in Statistics. Stochastic Models, 13(4), 759-774.
       :doi:`10.1080/15326349708807450`
    .. [3] Chambers, J. M., Mallows, C. L. and Stuck, B. W. (1976). A method for
       simulating stable random variables. Journal of the American Statistical
       Association, 71(354), 340-344. :doi:`10.1080/01621459.1976.10480344`
    .. [4] Weron, R. (1996). On the Chambers-Mallows-Stuck method for simulating skewed
       stable random variables. Statistics & Probability Letters, 28(2), 165-171.
       :doi:`10.1016/0167-7152(95)00113-1`
    .. [5] McCulloch, J. H. (1986). Simple consistent estimators of stable distribution
       parameters. Communications in Statistics. Simulation and Computation, 15(4),
       1109-1136. :doi:`10.1080/03610918608812563`

    Examples
    --------
    >>> import torch
    >>> import kleros
    >>> head = kleros.layers.IndependentStable(event_shape=1)
    >>> head.input_size
    2
    >>> head.alpha.detach(), head.beta.detach()
    (tensor([1.5000]), tensor([0.]))
    >>> params = head(torch.zeros(8, head.input_size))
    >>> sorted(params)
    ['alpha', 'beta', 'loc', 'scale']
    >>> head.log_prob(params, torch.zeros(8, 1)).shape
    torch.Size([8, 1])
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
        start = torch.full(self.event_shape, ALPHA_START, dtype=torch.float64)
        self.alpha_raw = nn.Parameter(raw_from_alpha(start).to(torch.get_default_dtype()))
        self.beta_raw = nn.Parameter(torch.zeros(self.event_shape))
        # Python values of alpha and beta while an exporter runs; None outside.
        self._frozen: tuple[list[float], list[float]] | None = None

    def param_specs(self) -> dict[str, ParamSpec]:
        """Declare ``loc`` and ``scale`` (from raw) and ``alpha`` and ``beta`` (the head's).

        ``loc`` is ``"real"`` with role ``"location"`` and ``scale`` is ``"positive"`` with
        role ``"scale"``, both of shape ``event_shape``; the raw layout lists all
        locations, then all scales. ``alpha`` (``"positive"``) and ``beta`` (``"real"``),
        both of shape ``event_shape``, have ``source="head"``: the head's own weights, the
        same for every row.

        Returns
        -------
        dict of str to ParamSpec
            The four distribution parameters.

        See Also
        --------
        DistributionHead.param_specs : The contract of this method.

        Examples
        --------
        >>> import kleros
        >>> list(kleros.layers.IndependentStable().param_specs())
        ['loc', 'scale', 'alpha', 'beta']
        """
        e = self.event_shape
        return {
            "loc": ParamSpec(e, "real", role="location"),
            "scale": ParamSpec(e, "positive", role="scale"),
            "alpha": ParamSpec(e, "positive", source="head"),
            "beta": ParamSpec(e, "real", source="head"),
        }

    @property
    def alpha(self) -> Tensor:
        r"""Tail index of every element, a tensor of shape ``event_shape``.

        It carries the gradient of ``alpha_raw``; ``params["alpha"]`` holds the same
        values, expanded to every row. The tails decay as :math:`|y|^{-1-\alpha}`;
        :math:`\alpha = 2` is the normal distribution.

        Returns
        -------
        Tensor of shape event_shape
            :math:`\alpha`, between 1/4 and 2; see the Notes of the class for the link.

        See Also
        --------
        estimate_alpha_beta_ : Start it from training targets.

        Examples
        --------
        >>> import kleros
        >>> kleros.layers.IndependentStable(event_shape=2).alpha.detach()
        tensor([1.5000, 1.5000])
        """
        return alpha_from_raw(self.alpha_raw)

    @property
    def beta(self) -> Tensor:
        r"""Skewness of every element, a tensor of shape ``event_shape``.

        It carries the gradient of ``beta_raw``; ``params["beta"]`` holds the same values,
        expanded to every row. :math:`\beta > 0` puts the heavier tail on the right.

        Returns
        -------
        Tensor of shape event_shape
            :math:`\beta = \tanh(\theta_\beta)`, between -1 and 1.

        See Also
        --------
        estimate_alpha_beta_ : Start it from training targets.

        Examples
        --------
        >>> import kleros
        >>> kleros.layers.IndependentStable(event_shape=2).beta.detach()
        tensor([0., 0.])
        """
        return torch.tanh(self.beta_raw)

    def supported_summaries(self) -> tuple[str, ...]:
        """Return no summaries: the variance never exists, and the mean only for alpha > 1.

        Quantiles, including the median ``p50``, exist and are served instead.

        Returns
        -------
        tuple of str
            The empty tuple.

        See Also
        --------
        DistributionHead.supported_summaries : The contract of this method.

        Examples
        --------
        >>> import kleros
        >>> kleros.layers.IndependentStable().supported_summaries()
        ()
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
        >>> kleros.layers.IndependentStable().default_summaries()
        ()
        """
        return ()

    def _unit_params(self, raw: Tensor) -> Params:
        unit = super()._unit_params(raw)
        rows = raw.shape[:-1]
        alpha, beta = self.alpha.to(raw.dtype), self.beta.to(raw.dtype)
        unit["alpha"] = alpha.expand(rows + alpha.shape)
        unit["beta"] = beta.expand(rows + beta.shape)
        return unit

    # ------------------------------------------------------------------ statistics

    def _target_moments(self, y64: Tensor, observed: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        # The median and half the interquartile range, which is the S0 scale times 0.954
        # for the normal, 1 for Cauchy and 2.54 for alpha = 1/4 (beta = 0): the mean and
        # the standard deviation need not exist.
        observed = observed & self._stats_mask(y64)
        dims = tuple(range(y64.ndim - len(self.event_shape)))
        n = observed.sum(dims)
        if bool((n < 2).any()):  # estimate_target_stats_ raises on n next
            return n, torch.zeros_like(y64[(0,) * len(dims)]), torch.ones_like(n, dtype=y64.dtype)
        q25, q50, q75 = _observed_quantiles(y64, observed, self.event_shape, (0.25, 0.5, 0.75))
        return n, q50, (q75 - q25) / 2

    def _robust_moments(self, y64: Tensor, observed: Tensor) -> tuple[Tensor, Tensor]:
        # The statistics are robust already: robust=True changes nothing.
        _, loc, scale = self._target_moments(y64, observed)
        return loc, scale

    @torch.no_grad()
    def estimate_alpha_beta_(self, y: Tensor, mask: Tensor | None = None) -> Self:
        r"""Set :math:`\alpha` and :math:`\beta` from training targets, by McCulloch's method.

        McCulloch's estimator [1]_ reads :math:`\alpha` from
        :math:`\nu_\alpha = (q_{.95} - q_{.05}) / (q_{.75} - q_{.25})` and :math:`\beta`
        from :math:`\nu_\beta = (q_{.95} + q_{.05} - 2q_{.5}) / (q_{.95} - q_{.05})`, the
        sample quantiles of every element, through a table of both ratios on a grid of
        :math:`(\alpha, \beta)`. The table comes from the head's own quantiles, the first
        time it is needed (a few seconds), and is inverted by linear interpolation. Both
        ratios are unchanged by the location and the scale, so standardisation does not
        matter. The estimates are a start for training, which then maximises the
        likelihood: they are consistent but less efficient. They are kept
        :math:`10^{-3}` inside :math:`1/4 < \alpha < 2` and :math:`|\beta| < 1`, where the
        links still have a gradient. Near :math:`\alpha = 2` the ratios hardly depend on
        :math:`\beta`, so that its estimate is noise there.

        Parameters
        ----------
        y : Tensor of shape (*N, *event_shape)
            Training targets in original units.
        mask : Tensor of shape (*N,) or (*N, *event_shape), dtype=bool, default=None
            ``True`` marks observed entries. ``None`` means all observed; NaNs are ignored.

        Returns
        -------
        Self
            The head, so that calls chain.

        Raises
        ------
        TypeError
            If ``mask`` is not bool.
        ValueError
            If the shapes do not match, an observed value is infinite, an element has fewer
            than 20 observed values, or its interquartile range is 0.

        See Also
        --------
        estimate_target_stats_ : Set the standardisation, from the same kind of statistics.

        References
        ----------
        .. [1] McCulloch, J. H. (1986). Simple consistent estimators of stable
           distribution parameters. Communications in Statistics. Simulation and
           Computation, 15(4), 1109-1136. :doi:`10.1080/03610918608812563`

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> head = kleros.layers.IndependentStable(event_shape=1)
        >>> p = head(torch.zeros(1, 2))
        >>> p["alpha"], p["beta"] = torch.tensor([[1.2]]), torch.tensor([[0.5]])
        >>> y = head.sample(p, (4000,), generator=torch.Generator().manual_seed(0))
        >>> head = head.estimate_alpha_beta_(y.reshape(4000, 1))
        >>> round(head.alpha.item(), 1), round(head.beta.item(), 1)
        (1.2, 0.5)
        """
        name = type(self).__name__
        e = len(self.event_shape)
        if y.ndim <= e or tuple(y.shape[y.ndim - e :]) != self.event_shape:
            raise ValueError(
                f"{name}.estimate_alpha_beta_ expects y of shape [N..., *event_shape] with "
                f"event_shape {self.event_shape} and at least one sample dim, got "
                f"{tuple(y.shape)}"
            )
        y64 = y.detach().to(torch.float64)
        observed = ~torch.isnan(y64)
        if mask is not None:
            observed = observed & _expand_per_element(mask, tuple(y.shape), e, "mask")
        if bool((observed & torch.isinf(y64)).any()):
            raise ValueError(
                f"{name}.estimate_alpha_beta_ found infinite observed values; mask them, or "
                "replace them with NaN"
            )
        y64 = torch.where(observed, y64, torch.zeros_like(y64))
        dims = tuple(range(y64.ndim - e))
        n = observed.sum(dims)
        if bool((n < MIN_VALUES).any()):
            raise ValueError(
                f"{name}.estimate_alpha_beta_ needs at least {MIN_VALUES} observed values per "
                f"element for the 5 % and 95 % quantiles, got {int(n.min())}; pass more "
                "targets, or keep the start alpha = 1.5, beta = 0"
            )
        q05, q25, q50, q75, q95 = _observed_quantiles(
            y64, observed, self.event_shape, _stable._MC_LEVELS
        )
        iqr = q75 - q25
        if bool((iqr <= 0).any()):
            raise ValueError(
                f"{name}.estimate_alpha_beta_ found an element whose interquartile range is "
                "0 (half its values or more are equal); it cannot measure alpha there"
            )
        nu_a = ((q95 - q05) / iqr).flatten().tolist()
        nu_b = ((q95 + q05 - 2 * q50) / (q95 - q05)).flatten().tolist()
        pairs = [_stable.mcculloch(a, b, ALPHA_MIN) for a, b in zip(nu_a, nu_b, strict=True)]
        lo, hi = ALPHA_MIN + _INSIDE, 2 - _INSIDE
        alpha = torch.tensor([min(max(a, lo), hi) for a, _ in pairs], dtype=torch.float64)
        beta = torch.tensor([max(-1 + _INSIDE, min(1 - _INSIDE, b)) for _, b in pairs])
        self.alpha_raw.copy_(raw_from_alpha(alpha).reshape(self.event_shape))
        self.beta_raw.copy_(torch.atanh(beta.double()).reshape(self.event_shape))
        return self

    # ------------------------------------------------------------------ density

    def _log_prob(self, p: Params, y: Tensor) -> Tensor:
        scale = p["scale"]
        z = (y - p["loc"]) / scale
        return _stable.standard_log_prob(p["alpha"], p["beta"], z) - torch.log(scale)

    def _cdf(self, p: Params, y: Tensor) -> Tensor:
        z = (y - p["loc"]) / p["scale"]
        return _stable.standard_tails(p["alpha"], p["beta"], z)[0]

    # ------------------------------------------------------------------ quantiles

    def _shape_values(self) -> tuple[list[float], list[float]]:
        """Return ``alpha`` and ``beta`` as Python floats, frozen while an exporter runs."""
        if self._frozen is not None:
            return self._frozen
        alpha: list[float] = self.alpha.detach().double().cpu().flatten().tolist()
        beta: list[float] = self.beta.detach().double().cpu().flatten().tolist()
        return alpha, beta

    def _quantiles(self, p: Params, levels: list[float]) -> Tensor:
        loc = p["loc"]
        alpha, beta = self._shape_values()
        z = _stable.standard_quantiles_many(alpha, beta, levels)
        zq = torch.tensor(z, dtype=loc.dtype, device=loc.device)
        zq = zq.reshape(self.event_shape + (len(levels),))
        return loc[..., None] + p["scale"][..., None] * zq

    @contextmanager
    def _export_constants(self) -> Iterator[None]:
        """Use the current ``alpha`` and ``beta`` as Python floats inside the block.

        The exporters enter it: the quantiles of an exported graph are then
        ``loc + scale * z_q`` with a constant ``z_q``, and the noise of ``base_noise`` is
        that of the frozen values.
        """
        with torch.no_grad():
            self._frozen = (
                self.alpha.detach().double().cpu().flatten().tolist(),
                self.beta.detach().double().cpu().flatten().tolist(),
            )
        try:
            yield
        finally:
            self._frozen = None

    # ------------------------------------------------------------------ sampling

    @staticmethod
    def _uniform_and_exponential(
        shape: tuple[int, ...],
        dtype: torch.dtype,
        device: torch.device,
        generator: torch.Generator | None,
    ) -> tuple[Tensor, Tensor]:
        u = _math.open_uniform(shape, dtype, device, generator)
        w = -torch.log(_math.open_uniform(shape, dtype, device, generator))
        return u, w

    def _draw_noise(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        device: torch.device,
        generator: torch.Generator | None,
    ) -> Noise:
        # Standard S0 draws for the head's current alpha and beta: noise depends on no value
        # of p, as for fixed values.
        alpha, beta = self._shape_values()
        e = self.event_shape
        a = torch.tensor(alpha, dtype=dtype, device=device).reshape(e).expand(shape)
        b = torch.tensor(beta, dtype=dtype, device=device).reshape(e).expand(shape)
        u, w = self._uniform_and_exponential(shape, dtype, device, generator)
        return _math.clamp_finite(_stable.standard_sample(a, b, u, w))

    def _sample_direct(
        self, p: Params, sample_shape: Sequence[int], generator: torch.Generator | None
    ) -> Tensor | None:
        # The sampler is a smooth function of alpha and beta: samples have their gradient.
        p, batch = self._check_params(p)
        loc = p["loc"]
        shape = tuple(int(s) for s in sample_shape) + batch + self.event_shape
        u, w = self._uniform_and_exponential(shape, loc.dtype, loc.device, generator)
        z = _stable.standard_sample(p["alpha"].expand(shape), p["beta"].expand(shape), u, w)
        return _math.clamp_finite(loc + p["scale"] * z)

    def _safe_value(self, p: Params) -> Tensor:
        # loc is inside the support for every alpha and beta, also at its bound for
        # |beta| = 1 and alpha < 1, which lies at loc - beta scale tan(pi alpha / 2).
        return p["loc"]
