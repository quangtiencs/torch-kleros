"""Histogram distribution head: a density that is constant within each of fixed bins."""

import math
from collections.abc import Sequence
from typing import Literal, NamedTuple, Self

import torch
from torch import Tensor, nn

from kleros import _math
from kleros._typing import Noise, Params
from kleros.layers.heads._base import (
    DistributionHead,
    ParamSpec,
    _dtype_of,
    _expand_per_element,
    _observed_quantiles,
    _shape_str,
)

__all__ = ["IndependentHistogram"]

_SMOOTHINGS = ("gaussian", "two_hot", "none")
_SPACINGS = ("uniform", "quantile")
_TAILS = (None, "gpd")
# Share of the range of the training targets added on each side by bounds="auto".
_AUTO_MARGIN = 0.05
# The quantiles of the training targets that robust=True takes as bounds (design 0017,
# follow-up): the rarest 1 % of targets lies outside and is clamped in training.
_ROBUST_LEVELS = (0.005, 0.995)
# The shape of a tail lies in [0, 0.75] (design 0032, D4): the mean, the CRPS and the
# CVaR need xi < 1, and the fit from a few dozen targets is noisy.
_TAIL_SHAPE_MAX = 0.75
# With fewer training targets beyond an inner edge, a tail is exponential with half its
# mass within one outer bin width (design 0032, D5).
_TAIL_MIN_POINTS = 10


class _Grid(NamedTuple):
    """The bins of a head in a compute dtype: edges, widths and the two tails."""

    edges: Tensor  # (..., K + 1)
    widths: Tensor  # (..., K)
    scale: Tensor | None  # (..., 2): left, right
    shape: Tensor | None  # (..., 2)


def _uniform_edges(low: Tensor, high: Tensor, num_bins: int) -> Tensor:
    """Return ``num_bins`` equal bins between ``low`` and ``high``, in float64."""
    steps = torch.arange(num_bins + 1, dtype=torch.float64) / num_bins
    low, high = low.double(), high.double()
    return low[..., None] + (high - low)[..., None] * steps


def _upgrade_bounds(
    module: nn.Module,
    state_dict: dict[str, Tensor],
    prefix: str,
    *args: object,
) -> None:
    """Turn the ``low`` and ``high`` of a checkpoint from before design 0032 into edges."""
    assert isinstance(module, IndependentHistogram)
    low, high, edges = prefix + "low", prefix + "high", prefix + "edges"
    if low in state_dict and high in state_dict and edges not in state_dict:
        lo, hi = state_dict.pop(low), state_dict.pop(high)
        state_dict[edges] = _uniform_edges(lo, hi, module.num_bins).to(torch.float32)


def _edges_loaded(module: nn.Module, incompatible_keys: object) -> None:
    """Mark bounds="auto" as set once a state dict with finite edges is loaded."""
    assert isinstance(module, IndependentHistogram)
    if module._auto:
        module._ready = module._finite_buffers()


# ---------------------------------------------------------------- tails
# A tail is the generalised Pareto distribution of the distance d >= 0 beyond an inner
# edge, with scale s > 0 and shape xi in [0, 0.75]; xi = 0 is the exponential.


def _tail_log1p(d: Tensor, s: Tensor, xi: Tensor) -> Tensor:
    """Return ``L = log(1 + xi d / s) / xi``, with its limit ``d / s`` at ``xi = 0``."""
    z = d / s
    infinite = torch.isinf(z)
    zf = torch.where(infinite, torch.zeros_like(z), z)
    positive = xi > 0
    safe = torch.where(positive, xi, torch.ones_like(xi))
    out = torch.where(positive, _math.log1p(safe * zf) / safe, zf)
    return torch.where(infinite, torch.full_like(out, torch.inf), out)


def _tail_log_pdf(d: Tensor, s: Tensor, xi: Tensor) -> Tensor:
    return -torch.log(s) - (1 + xi) * _tail_log1p(d, s, xi)


def _tail_sf(d: Tensor, s: Tensor, xi: Tensor) -> Tensor:
    return torch.exp(-_tail_log1p(d, s, xi))


def _tail_isf(r: Tensor, s: Tensor, xi: Tensor) -> Tensor:
    """Return the distance whose survival is ``r`` in ``(0, 1]``: ``s (r^-xi - 1) / xi``."""
    log_r = torch.log(r)
    positive = xi > 0
    safe = torch.where(positive, xi, torch.ones_like(xi))
    return torch.where(positive, s * _math.expm1(-safe * log_r) / safe, -s * log_r)


def _tail_mean(s: Tensor, xi: Tensor) -> Tensor:
    return s / (1 - xi)


def _tail_var(s: Tensor, xi: Tensor) -> Tensor:
    finite = xi < 0.5
    denom = torch.where(finite, (1 - xi) ** 2 * (1 - 2 * xi), torch.ones_like(xi))
    return torch.where(finite, s * s / denom, torch.full_like(s, torch.inf))


def _tail_excess(x: Tensor, s: Tensor, xi: Tensor) -> Tensor:
    """Return ``E[(D - x)+]`` for ``x >= 0``: ``s / (1 - xi) S(x)^(1 - xi)``."""
    return s / (1 - xi) * torch.exp(-(1 - xi) * _tail_log1p(x, s, xi))


def _tail_min_mean(x: Tensor, s: Tensor, xi: Tensor) -> Tensor:
    """Return ``E[min(D, x)]`` for ``x >= 0``: ``s / (1 - xi) (1 - S(x)^(1 - xi))``."""
    return -s / (1 - xi) * _math.expm1(-(1 - xi) * _tail_log1p(x, s, xi))


def _fit_gpd(d: Tensor, fallback: float) -> tuple[float, float]:
    """Return ``(scale, shape)`` of a tail fitted to the positive distances ``d``.

    The estimator of Zhang and Stephens (2009): the profile likelihood averaged over a
    fixed grid of ``theta = -xi / scale``, weighted by itself; no iteration. A shape below
    0 becomes the exponential fit, one above 0.75 is clamped and the scale refitted by
    maximum likelihood. With fewer than 10 distances, the exponential of scale
    ``fallback``.
    """
    x = torch.sort(d.double()).values
    n = x.numel()
    if n < _TAIL_MIN_POINTS:
        return fallback, 0.0
    m = 30 + int(math.sqrt(n))
    j = torch.arange(1, m + 1, dtype=torch.float64)
    quarter = x[int(n / 4 + 0.5) - 1]
    theta = 1 / x[-1] + (1 - torch.sqrt(m / (j - 0.5))) / (3 * quarter)
    k = torch.log1p(-theta[:, None] * x[None, :]).mean(1)
    log_lik = n * (torch.log(-theta / k) - k - 1)
    ok = torch.isfinite(log_lik)
    weight = torch.softmax(torch.where(ok, log_lik, -torch.inf), 0)
    theta_hat = float((torch.where(ok, theta, 0.0) * weight).sum())
    xi = float(torch.log1p(-theta_hat * x).mean()) if theta_hat != 0 else 0.0
    if not (math.isfinite(xi) and xi > 0):
        return float(x.mean()), 0.0
    if xi <= _TAIL_SHAPE_MAX:
        return -xi / theta_hat, xi
    # The scale at the clamped shape: the root of the score in log s, by bisection; the
    # score sum(xi x / (s + xi x)) - n xi / (1 + xi) decreases in s.
    xi = _TAIL_SHAPE_MAX
    lo, hi = math.log(float(x[0])) - 20, math.log(float(x[-1])) + 20
    for _ in range(200):
        mid = (lo + hi) / 2
        s = math.exp(mid)
        score = float((xi * x / (s + xi * x)).sum()) - n * xi / (1 + xi)
        lo, hi = (mid, hi) if score > 0 else (lo, mid)
    return math.exp((lo + hi) / 2), xi


class IndependentHistogram(DistributionHead):
    r"""Histogram distribution head: a density that is constant within fixed bins.

    Maps the network output to the probabilities of ``num_bins`` bins for every element
    of the target. The prediction is a histogram: regression trained as classification.
    The softmax represents several modes and any skew without a choice of family, and
    the cross-entropy has bounded gradients, which keeps training stable when the targets
    are noisy or move during training, for example targets computed from the model's own
    predictions. The bins are equal, or narrow where the training targets are dense
    (``spacing="quantile"``); the outer two can open into tails, so that the support is
    the whole real line (``tails="gpd"``).

    Read more in the :ref:`User Guide <heads-histogram>`.

    Parameters
    ----------
    bounds : "auto" or tuple of (float or Tensor of shape event_shape), default=None
        Range ``(low, high)`` of the bins, in original units. ``"auto"`` sets the bins
        from the training targets in :meth:`estimate_target_stats_`. ``None`` raises: the
        range must be chosen.
    num_bins : int, default=64
        Number of bins :math:`K \ge 2`.
    event_shape : int or tuple of int, default=()
        Shape of one target. ``()`` means one scalar target per sample.
    spacing : {"uniform", "quantile"}, default="uniform"
        ``"uniform"``: :math:`K` equal bins between the bounds. ``"quantile"``: the inner
        edges are the :math:`j / K` quantiles of the training targets, so that every bin
        holds the same share of them; needs ``bounds="auto"``.
    tails : {None, "gpd"}, default=None
        ``None``: the support is ``[low, high]``. ``"gpd"``: the first and the last bin
        become tails beyond the inner edges, each a generalised Pareto distribution whose
        shape and scale :meth:`estimate_target_stats_` fits to the training targets; the
        support is the real line. See Notes.
    target_smoothing : {"gaussian", "two_hot", "none"}, default="gaussian"
        Target of the cross-entropy in :meth:`train_nll`. ``"gaussian"`` spreads ``y`` as
        a normal distribution over the bins, ``"two_hot"`` over the two bins whose centres
        surround it, ``"none"`` puts it in its own bin (the likelihood). See Notes.
    smoothing_width : float, default=0.75
        Standard deviation of the ``"gaussian"`` target, in bin widths.

    Attributes
    ----------
    input_size : int
        Number of raw features the head expects, ``K * prod(event_shape)``.
    num_bins : int
        Number of bins :math:`K`.
    spacing : str
        How the edges are placed.
    tails : str or None
        The tails, or ``None``.
    target_smoothing : str
        Target of the cross-entropy.
    smoothing_width : float
        Standard deviation of the ``"gaussian"`` target, in bin widths.
    edges : Tensor of shape (*event_shape, K + 1)
        Edges of the bins, a float32 buffer. NaN until :meth:`estimate_target_stats_`
        sets them when ``bounds="auto"``.
    low, high : Tensor of shape event_shape
        The outer edges, ``edges[..., 0]`` and ``edges[..., -1]``.
    tail_scale, tail_shape : Tensor of shape (*event_shape, 2)
        Scale :math:`\sigma` and shape :math:`\xi` of the left and the right tail,
        float32 buffers; only with ``tails="gpd"``.

    Raises
    ------
    ValueError
        If ``bounds`` is ``None``, a string other than ``"auto"``, not a pair, of the
        wrong shape, not finite or with ``high <= low``; if ``num_bins < 2``, ``spacing``,
        ``tails`` or ``target_smoothing`` is unknown, ``spacing="quantile"`` comes with
        fixed bounds, ``smoothing_width`` is not finite and positive, or ``event_shape``
        is invalid.

    See Also
    --------
    IndependentSplineQuantile : No fixed range; trained with the CRPS.
    IndependentMixtureNormal : Multimodal with a smooth density and unbounded support.
    IndependentCategorical : Class labels without order.

    Notes
    -----
    With edges :math:`b_0 < \dots < b_K`, widths :math:`w_k = b_{k+1} - b_k` and
    probabilities :math:`\pi = \operatorname{softmax}(\ell)`, the density of one element
    is

    .. math::

        p(y) = \frac{\pi_k}{w_k} \quad \text{for } b_k \le y < b_{k+1},

    and 0 outside :math:`[b_0, b_K]`, where ``log_prob`` is ``-inf``. With
    ``tails="gpd"`` the first and the last bin are replaced by tails, as in the output
    distribution of TabPFN [3]_, whose tails are half-normal: below :math:`b_1` and above
    :math:`b_{K-1}`

    .. math::

        p(y) = \pi_0 \, g_0(b_1 - y), \qquad p(y) = \pi_{K-1} \, g_1(y - b_{K-1}),
        \qquad g(d) = \frac{1}{\sigma}
        \left(1 + \frac{\xi d}{\sigma}\right)^{-1 - 1/\xi},

    a generalised Pareto density of the distance beyond the inner edge [4]_ (the
    exponential at :math:`\xi = 0`), so the support is the real line and ``log_prob`` is
    finite everywhere. Only the tail mass :math:`\pi` depends on the input; the shape
    :math:`\xi \in [0, 0.75]` and the scale :math:`\sigma` of each tail are fitted once
    to the training targets beyond its edge (``tail_shape``, ``tail_scale``), by the
    estimator of Zhang and Stephens [5]_. With fixed bounds, or fewer than 10 targets
    beyond an edge, a tail is exponential with half its mass within one width of its
    outer bin, :math:`\sigma = w / \log 2`.

    The distribution parameter is ``logits`` :math:`= \ell`, of shape
    ``(*event_shape, K)`` (``"logits_softmax"``, no role); the head has no
    standardisation, because the edges fix the units. The cdf is linear within each bin
    and :math:`\pi_0 S(b_1 - y)` in a tail, :math:`S` the survival function of the tail;
    the quantiles are its inverse, in closed form ("exact" tier), and cannot cross. The
    mean always exists. The standard deviation exists without tails and for
    :math:`\xi < 1/2`; it is ``inf`` otherwise. :meth:`crps` is closed form: a sum of
    non-negative terms bin by bin, and for each tail
    :math:`\pi^2 \sigma / (2 - \xi) + d - 2 \pi \, \mathbb{E}\min(D, d)`, with :math:`d`
    the distance of :math:`y` beyond the inner edge (0 on its other side).
    :meth:`kl_divergence` is closed form between two parameter sets of this head. Samples
    take the quantile of a uniform; ``rsample`` does not exist, because the bin is a
    discrete choice.

    :meth:`train_nll`, which :class:`~kleros.losses.NLLLoss` minimises, is the
    cross-entropy :math:`-\sum_k t_k \log \pi_k` with a target :math:`t` over the bins,
    plus :math:`\log w_k` of the bin of :math:`y` (minus the log density of the tail in a
    tail), so that ``"none"`` gives :math:`-\log p(y)`, the likelihood, which is proper.
    ``"two_hot"`` [1]_ and ``"gaussian"`` [1]_ [2]_ smooth :math:`y` over neighbouring
    bins, in bin units: the position of :math:`y` is linear within each bin, so the
    smoothing follows the local width. With tails, the mass beyond the inner edges goes
    to the tails. Smoothing acts as a regulariser: on supervised tasks the Gaussian target
    at 0.75 bin widths lowered the test NLL on four of six (design 0017), and on eight of
    nine with quantile edges and tails (design 0032). Its cost is a predictive
    distribution wider by about the smoothing: with sharp data or corrupted targets the
    90 % intervals covered 99.7 to 100 % of the test rows. Use ``"none"`` when calibrated
    intervals matter more than stable training. ``log_prob`` is always the exact density
    of the histogram.

    Without tails, targets outside ``[low, high]`` are clamped to the nearest bound by
    :meth:`train_nll`, so they count in the outer bins; the loss warns once, on its first
    batch, with their number. Limits: without tails the support is ``[low, high]``; the
    density cannot be narrower than one bin, so with noise far below the bin width the
    head is less accurate than a family; ``proj`` has ``K`` outputs per element; the
    shape of a tail describes all training targets, not the targets given the input.

    :meth:`~kleros.layers.DistributionHead.entropy` is
    :math:`-\sum_k \pi_k \log \pi_k + \sum_k \pi_k h_k` from ``log_softmax``, with
    :math:`h_k = \log w_k` for a bin and :math:`\log \sigma + \xi + 1` for a tail.
    :meth:`~kleros.layers.DistributionHead.expected_excess` sums the bins, each a uniform
    piece: bin :math:`i` adds :math:`\pi_i ((b_i - k)_+ + w_i (1 - t_i)^2 / 2)`,
    :math:`t_i` the share of the bin below the threshold; the right tail adds
    :math:`\pi_{K-1} ((b_{K-1} - k)_+ + \mathbb{E}(D - (k - b_{K-1})_+)_+)` and the left
    tail :math:`\pi_0 (x - \mathbb{E}\min(D, x))`, :math:`x = (b_1 - k)_+`: non-negative
    terms; the deficit is the mirror. ``upper_cvar`` and ``lower_cvar`` are the quantile
    plus the excess over the tail mass (Rockafellar and Uryasev).

    References
    ----------
    .. [1] J. Farebrother et al., "Stop regressing: training value functions via
       classification for scalable deep RL", ICML 2024. :arxiv:`2403.03950`
    .. [2] E. Imani and M. White, "Improving regression performance with distributional
       losses", ICML 2018. :arxiv:`1806.04613`
    .. [3] N. Hollmann et al., "Accurate predictions on small data with a tabular
       foundation model", Nature 637, 319-326, 2025.
       :doi:`10.1038/s41586-024-08328-6`
    .. [4] J. Pickands, "Statistical inference using extreme order statistics", The
       Annals of Statistics 3(1), 119-131, 1975. :doi:`10.1214/aos/1176343003`
    .. [5] J. Zhang and M. A. Stephens, "A new and efficient estimation method for the
       generalized Pareto distribution", Technometrics 51(3), 316-325, 2009.
       :doi:`10.1198/tech.2009.08017`

    Examples
    --------
    >>> import torch
    >>> import kleros
    >>> head = kleros.layers.IndependentHistogram(bounds=(-2.0, 2.0), num_bins=8)
    >>> head.input_size
    8
    >>> # raw is unconstrained; the head applies the softmax over the bins
    >>> params = head(torch.zeros(4, head.input_size))
    >>> head.mean(params), head.quantiles(params, (0.25, 0.75))[0]
    (tensor([0., 0., 0., 0.]), tensor([-1.,  1.]))
    >>> loss_fn = kleros.losses.NLLLoss(head)
    >>> loss_fn(params, torch.tensor([0.3, -1.2, 0.0, 1.9])).shape
    torch.Size([])

    With ``bounds="auto"`` the range comes from the training targets:

    >>> head = kleros.layers.IndependentHistogram(bounds="auto", num_bins=8)
    >>> head = head.estimate_target_stats_(torch.tensor([0.0, 10.0]))
    >>> head.low, head.high
    (tensor(-0.5000), tensor(10.5000))

    Quantile edges and tails, for heavy-tailed targets; the density is finite far beyond
    the training targets:

    >>> _ = torch.manual_seed(0)
    >>> y_train = torch.distributions.StudentT(2.0).sample((4000,))
    >>> head = kleros.layers.IndependentHistogram(
    ...     bounds="auto", spacing="quantile", tails="gpd"
    ... )
    >>> head = head.estimate_target_stats_(y_train)
    >>> params = head(torch.zeros(1, head.input_size))
    >>> bool(torch.isfinite(head.log_prob(params, torch.tensor([1e6]))))
    True
    """

    has_kl = True
    has_crps = True
    has_entropy = True
    has_cvar = True

    edges: Tensor
    tail_scale: Tensor
    tail_shape: Tensor

    def __init__(
        self,
        *,
        bounds: Literal["auto"] | tuple[float | Tensor, float | Tensor] | None = None,
        num_bins: int = 64,
        event_shape: int | Sequence[int] = (),
        spacing: Literal["uniform", "quantile"] = "uniform",
        tails: Literal["gpd"] | None = None,
        target_smoothing: Literal["gaussian", "two_hot", "none"] = "gaussian",
        smoothing_width: float = 0.75,
    ) -> None:
        name = type(self).__name__
        if isinstance(num_bins, bool) or not isinstance(num_bins, int) or num_bins < 2:
            raise ValueError(f"{name} needs an int num_bins >= 2, got {num_bins!r}")
        if spacing not in _SPACINGS:
            raise ValueError(f"{name} takes spacing in {_SPACINGS}, got {spacing!r}")
        if tails not in _TAILS:
            raise ValueError(f"{name} takes tails in {_TAILS}, got {tails!r}")
        if target_smoothing not in _SMOOTHINGS:
            raise ValueError(
                f"{name} takes target_smoothing in {_SMOOTHINGS}, got {target_smoothing!r}"
            )
        width = float(smoothing_width)
        if not (math.isfinite(width) and width > 0):
            raise ValueError(
                f"{name} needs a finite smoothing_width > 0 (in bin widths), got "
                f"{smoothing_width!r}"
            )
        self.num_bins = num_bins
        self.spacing = spacing
        self.tails = tails
        self.target_smoothing = target_smoothing
        self.smoothing_width = width
        super().__init__(event_shape=event_shape)
        self._auto = isinstance(bounds, str) and bounds == "auto"
        if spacing == "quantile" and not self._auto:
            raise ValueError(
                f"{name}(spacing='quantile') takes its edges from the training targets: "
                "pass bounds='auto' and call estimate_target_stats_(y_train), or use "
                "spacing='uniform' with fixed bounds"
            )
        if self._auto:
            edges = torch.full((*self.event_shape, num_bins + 1), math.nan, dtype=torch.float32)
        else:
            low, high = self._check_bounds(bounds)
            edges = _uniform_edges(low, high, num_bins).to(torch.float32)
        self.register_buffer("edges", edges)
        if tails is not None:
            # Exponential tails with half their mass within one outer bin (design 0032,
            # D5), until estimate_target_stats_ fits them.
            outer = torch.stack(
                [edges[..., 1] - edges[..., 0], edges[..., -1] - edges[..., -2]], -1
            )
            self.register_buffer("tail_scale", (outer.double() / math.log(2)).float())
            self.register_buffer("tail_shape", torch.zeros_like(outer))
        self._ready = not self._auto
        self.register_load_state_dict_pre_hook(_upgrade_bounds)  # type: ignore[no-untyped-call]
        self.register_load_state_dict_post_hook(_edges_loaded)  # type: ignore[no-untyped-call]

    def _check_bounds(self, bounds: object) -> tuple[Tensor, Tensor]:
        name = type(self).__name__
        fix = (
            "pass bounds=(low, high), the range of the targets in original units, or "
            "bounds='auto' and call estimate_target_stats_(y_train)"
        )
        if bounds is None:
            raise ValueError(f"{name} needs bounds: {fix}")
        if isinstance(bounds, str):
            raise ValueError(f"{name} takes bounds='auto' or a pair, got {bounds!r}; {fix}")
        if not isinstance(bounds, tuple | list) or len(bounds) != 2:
            raise ValueError(f"{name} takes bounds=(low, high), a pair, got {bounds!r}")
        out = []
        for label, value in zip(("low", "high"), bounds, strict=True):
            t = torch.as_tensor(value, dtype=torch.float64).detach().cpu()
            if t.shape != () and tuple(t.shape) != self.event_shape:
                raise ValueError(
                    f"{name} bound {label} must be a scalar or exactly event_shape "
                    f"{self.event_shape}, got shape {tuple(t.shape)}"
                )
            if not bool(torch.isfinite(t).all()):
                raise ValueError(f"{name} bound {label} must be finite, got {value!r}")
            out.append(t.expand(self.event_shape).to(torch.float32).clone())
        if not bool((out[1] > out[0]).all()):
            raise ValueError(
                f"{name} needs high > low in bounds=(low, high), got {bounds!r}; swap them"
            )
        return out[0], out[1]

    def param_specs(self) -> dict[str, ParamSpec]:
        """Declare ``logits``, of shape ``(*event_shape, num_bins)``.

        The raw layout lists the logits row-major, with the bin index varying fastest.
        ``logits`` has no role, so the head owns no standardisation buffers.

        Returns
        -------
        dict of str to ParamSpec
            The one distribution parameter.

        See Also
        --------
        DistributionHead.param_specs : The contract of this method.

        Examples
        --------
        >>> import kleros
        >>> kleros.layers.IndependentHistogram(bounds=(0.0, 1.0), num_bins=4).param_specs()
        {'logits': ParamSpec(shape=(4,), constraint='logits_softmax', role=None)}
        """
        return {"logits": ParamSpec(self.event_shape + (self.num_bins,), "logits_softmax")}

    @property
    def low(self) -> Tensor:
        """Lower outer edge of the bins, ``edges[..., 0]``, of shape ``event_shape``.

        The lower bound of the support without tails. With ``tails="gpd"`` the support
        is the real line, the first bin is a tail below ``edges[..., 1]``, and ``low`` only sets
        the scale of the exponential tail used without enough training targets. NaN
        until :meth:`estimate_target_stats_` sets it when ``bounds="auto"``.

        See Also
        --------
        high : The upper outer edge.

        Examples
        --------
        >>> import kleros
        >>> kleros.layers.IndependentHistogram(bounds=(-1.0, 3.0)).low
        tensor(-1.)
        """
        return self.edges[..., 0]

    @property
    def high(self) -> Tensor:
        """Upper outer edge of the bins, ``edges[..., -1]``, of shape ``event_shape``.

        The upper bound of the support without tails. With ``tails="gpd"`` the support
        is the real line, the last bin is a tail above ``edges[..., -2]``, and ``high`` only sets
        the scale of the exponential tail used without enough training targets. NaN
        until :meth:`estimate_target_stats_` sets it when ``bounds="auto"``.

        See Also
        --------
        low : The lower outer edge.

        Examples
        --------
        >>> import kleros
        >>> kleros.layers.IndependentHistogram(bounds=(-1.0, 3.0)).high
        tensor(3.)
        """
        return self.edges[..., -1]

    def _finite_buffers(self) -> bool:
        ok = torch.isfinite(self.edges).all()
        if self.tails is not None:
            ok = ok & torch.isfinite(self.tail_scale).all() & torch.isfinite(self.tail_shape).all()
        return bool(ok)

    def _bounds_repr(self) -> object:
        if self._auto and (not self._ready or self.spacing == "quantile"):
            return "auto"
        low, high = self.low.double().flatten(), self.high.double().flatten()
        if bool((low == low[0]).all() & (high == high[0]).all()):
            return (float(low[0]), float(high[0]))
        return (self.low.tolist(), self.high.tolist())

    def _signature_kwargs(self) -> dict[str, object]:
        kwargs: dict[str, object] = {
            **super()._signature_kwargs(),
            "bounds": self._bounds_repr(),
            "num_bins": self.num_bins,
        }
        if self.spacing != "uniform":
            kwargs["spacing"] = self.spacing
        if self.tails is not None:
            kwargs["tails"] = self.tails
        return kwargs

    def _constructor_kwargs(self) -> dict[str, object]:
        bounds = self._bounds_repr()
        return {
            "event_shape": list(self.event_shape),
            "bounds": list(bounds) if isinstance(bounds, tuple) else bounds,
            "num_bins": self.num_bins,
            "spacing": self.spacing,
            "tails": self.tails,
            "target_smoothing": self.target_smoothing,
            "smoothing_width": self.smoothing_width,
        }

    # ------------------------------------------------------------------ bins

    def _require_bounds(self) -> None:
        if not self._ready:
            raise RuntimeError(
                f"{type(self).__name__}(bounds='auto') has no bounds yet: call "
                "head.estimate_target_stats_(y_train) first, or pass bounds=(low, high)"
            )

    def _unit_params(self, raw: Tensor) -> Params:
        self._require_bounds()
        return super()._unit_params(raw)

    def _check_params(self, p: Params) -> tuple[Params, tuple[int, ...]]:
        self._require_bounds()
        return super()._check_params(p)

    def _grid(self, like: Tensor, levels: bool = False) -> _Grid:
        """Return the bins in the dtype of ``like``; ``levels`` adds an axis before the bins."""
        e = self.edges.to(dtype=like.dtype, device=like.device)
        scale = shape = None
        if self.tails is not None:
            scale = self.tail_scale.to(e)
            shape = self.tail_shape.to(e)
        if levels:
            e = e[..., None, :]
            if scale is not None and shape is not None:
                scale, shape = scale[..., None, :], shape[..., None, :]
        return _Grid(e, e[..., 1:] - e[..., :-1], scale, shape)

    def _locate(self, y: Tensor, edges: Tensor) -> Tensor:
        """Return the bin of ``y`` (int64): the number of inner edges at or below it."""
        return (y[..., None] >= edges[..., 1:-1]).sum(-1)

    @staticmethod
    def _take(values: Tensor, index: Tensor) -> Tensor:
        """Gather ``values[..., index]`` with ``values`` broadcast to the shape of ``index``."""
        full = values.expand(index.shape + values.shape[-1:])
        return full.gather(-1, index[..., None])[..., 0]

    def _tails(self, g: _Grid) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        assert g.scale is not None and g.shape is not None
        return g.scale[..., 0], g.shape[..., 0], g.scale[..., 1], g.shape[..., 1]

    def _distances(self, g: _Grid, y: Tensor) -> tuple[Tensor, Tensor]:
        """Return the distances of ``y`` below ``b_1`` and above ``b_{K-1}``, 0 elsewhere."""
        left = (g.edges[..., 1] - y).clamp(min=0)
        right = (y - g.edges[..., -2]).clamp(min=0)
        return left, right

    # ------------------------------------------------------------------ statistics

    @torch.no_grad()
    def estimate_target_stats_(
        self, y: Tensor, mask: Tensor | None = None, *, robust: bool = False
    ) -> Self:
        """Set the edges and tails of ``bounds="auto"`` from training targets.

        Every element gets the range of its observed targets, widened by 5 % on each
        side, so that targets slightly beyond the training range keep a finite density.
        With ``robust=True`` it gets instead the 0.5 % and 99.5 % quantiles of its
        observed targets, so that a few extreme targets cannot spread the bins over
        values that are almost never seen. ``spacing="uniform"`` cuts that range into
        equal bins; ``spacing="quantile"`` puts the inner edges at the :math:`j / K`
        quantiles of the observed targets. With ``tails="gpd"``, each tail is then fitted
        to the observed targets beyond its inner edge (see Notes of the class). Masked
        entries and NaNs are ignored.

        Read more in the :ref:`User Guide <heads-histogram>`.

        Parameters
        ----------
        y : Tensor of shape (*N, *event_shape)
            Training targets in original units.
        mask : Tensor of shape (*N,) or (*N, *event_shape), dtype=bool, default=None
            ``True`` marks observed entries. ``None`` means all observed.
        robust : bool, default=False
            ``False`` spans every observed target. ``True`` takes the 0.5 % and 99.5 %
            quantiles, linear between order statistics as :func:`numpy.quantile`; the
            rarest 1 % of the training targets then lies outside the bounds, where
            training without tails clamps it and ``log_prob`` is ``-inf``. Prefer it for
            heavy-tailed targets without tails.

        Returns
        -------
        Self
            The head, so that calls chain.

        Raises
        ------
        TypeError
            If the head was built with fixed bounds, or ``mask`` is not bool.
        ValueError
            If the shapes do not match, an observed value is infinite, an element has no
            observed value or zero spread, or two quantile edges of an element coincide
            (repeated target values).

        See Also
        --------
        kleros.losses.NLLLoss : Trains the head; warns about targets outside the bounds.

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> head = kleros.layers.IndependentHistogram(bounds="auto", event_shape=2)
        >>> y = torch.tensor([[0.0, -1.0], [2.0, 1.0]])
        >>> head = head.estimate_target_stats_(y)
        >>> head.low, head.high
        (tensor([-0.1000, -1.1000]), tensor([2.1000, 1.1000]))
        >>> y = torch.cat([torch.linspace(-1.0, 1.0, 999), torch.tensor([50.0])])
        >>> head = kleros.layers.IndependentHistogram(bounds="auto")
        >>> head = head.estimate_target_stats_(y, robust=True)
        >>> round(head.low.item(), 3), round(head.high.item(), 3)
        (-0.99, 0.992)
        >>> head = kleros.layers.IndependentHistogram(
        ...     bounds="auto", num_bins=4, spacing="quantile"
        ... )
        >>> head.estimate_target_stats_(torch.arange(9.0) ** 2).edges
        tensor([-3.2000,  4.0000, 16.0000, 36.0000, 67.2000])
        """
        name = type(self).__name__
        if not self._auto:
            raise TypeError(
                f"{name} was built with fixed bounds {self._bounds_repr()}, so it has no target "
                "stats to estimate; build it with bounds='auto' to set them from the data"
            )
        e = len(self.event_shape)
        if y.ndim <= e or tuple(y.shape[y.ndim - e :]) != self.event_shape:
            raise ValueError(
                f"{name}.estimate_target_stats_ expects y of shape [N..., *event_shape] with "
                f"event_shape {self.event_shape} and at least one sample dim, got "
                f"{_shape_str(y.shape)}"
            )
        y64 = y.detach().to(torch.float64)
        observed = ~torch.isnan(y64)
        if mask is not None:
            observed = observed & _expand_per_element(mask, tuple(y.shape), e, "mask")
        if bool((observed & torch.isinf(y64)).any()):
            raise ValueError(
                f"{name}.estimate_target_stats_ found infinite observed targets; check y, or "
                "mask those entries"
            )
        dims = tuple(range(y64.ndim - e))
        n = observed.sum(dims)
        if bool((n < 1).any()):
            raise ValueError(
                f"{name}.estimate_target_stats_ needs observed targets with a range per "
                "element, got an element with no observed value; pass bounds=(low, high) "
                "to the constructor instead"
            )
        if robust:
            lo, hi = _observed_quantiles(y64, observed, self.event_shape, _ROBUST_LEVELS)
            pad = torch.zeros_like(lo)
        else:
            lo = torch.where(observed, y64, torch.inf).amin(dims)
            hi = torch.where(observed, y64, -torch.inf).amax(dims)
            pad = _AUTO_MARGIN * (hi - lo)
        if not bool((hi > lo).all()):
            extra = ", or use robust=False" if robust else ""
            raise ValueError(
                f"{name}.estimate_target_stats_ needs observed targets with a range per "
                "element, got an element with zero spread; pass bounds=(low, high) to the "
                f"constructor instead{extra}"
            )
        k = self.num_bins
        if self.spacing == "uniform":
            edges = _uniform_edges(lo - pad, hi + pad, k)
        else:
            levels = [j / k for j in range(1, k)]
            inner = _observed_quantiles(y64, observed, self.event_shape, levels)
            edges = torch.stack([lo - pad, *inner, hi + pad], -1)
        edges32 = edges.to(torch.float32)
        widths = edges32[..., 1:] - edges32[..., :-1]
        if not bool((widths > 0).all()):
            bad = torch.nonzero(~(widths > 0).all(-1).reshape(-1)).flatten().tolist()
            raise ValueError(
                f"{name}.estimate_target_stats_ found coinciding edges at flat element {bad} "
                f"with spacing={self.spacing!r}: the training targets repeat values (counts, "
                "a censoring point), so a bin would have zero width. Use spacing='uniform', "
                "fewer bins, or robust=False"
            )
        if self.tails is not None:
            self._fit_tails(y64, observed, edges32.double())
        self.edges.copy_(edges32)
        self._ready = True
        return self

    def _fit_tails(self, y64: Tensor, observed: Tensor, edges: Tensor) -> None:
        """Fit both tails of every element to the observed targets beyond its inner edges."""
        size = math.prod(self.event_shape)
        flat_y = y64.reshape(-1, size)
        flat_obs = observed.reshape(-1, size)
        flat_e = edges.reshape(size, -1)
        scale = torch.empty(size, 2, dtype=torch.float64)
        shape = torch.empty(size, 2, dtype=torch.float64)
        for i in range(size):
            v = flat_y[:, i][flat_obs[:, i]]
            b = flat_e[i]
            sides = ((b[1] - v)[v < b[1]], b[1] - b[0]), ((v - b[-2])[v > b[-2]], b[-1] - b[-2])
            for side, (d, outer) in enumerate(sides):
                s, xi = _fit_gpd(d, float(outer) / math.log(2))
                scale[i, side], shape[i, side] = s, xi
        self.tail_scale.copy_(scale.reshape(self.tail_scale.shape))
        self.tail_shape.copy_(shape.reshape(self.tail_shape.shape))

    # ------------------------------------------------------------------ training

    def train_nll(self, p: Params, y: Tensor) -> Tensor:
        """Compute the per-element training loss: the cross-entropy of a smoothed target.

        The target over the bins follows ``target_smoothing``; ``log w`` of the bin of
        ``y`` is added (minus the log density of the tail, in a tail), so that with
        ``"none"`` the loss equals ``-log_prob``. Without tails, targets outside
        ``[low, high]`` are clamped to the nearest bound first.
        :class:`~kleros.losses.NLLLoss` sums it over event dims.

        Parameters
        ----------
        p : dict of str to Tensor
            Distribution parameters returned by the head.
        y : Tensor of shape (*batch_shape, *event_shape)
            Targets in original units.

        Returns
        -------
        Tensor of shape (*batch_shape, *event_shape)
            Loss per element.

        See Also
        --------
        log_prob : The exact log density, for evaluation and serving.
        kleros.losses.NLLLoss : The training loss.

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> head = kleros.layers.IndependentHistogram(bounds=(0.0, 4.0), num_bins=4)
        >>> params = head(torch.zeros(1, 4))
        >>> round(float(head.train_nll(params, torch.tensor([1.5]))), 4)  # log 4
        1.3863
        """
        p, batch = self._check_params(p)
        y = self._check_y(y, batch, _dtype_of(p), "train_nll")
        return self._train_nll(p, y)

    def _train_nll(self, p: Params, y: Tensor) -> Tensor:
        k = self.num_bins
        g = self._grid(y)
        lsm = torch.log_softmax(p["logits"], -1)
        if self.tails is None:
            y = torch.minimum(torch.maximum(y, g.edges[..., 0]), g.edges[..., -1])
        j = self._locate(y, g.edges)
        start = self._take(g.edges[..., :-1], j)
        width = self._take(g.widths, j)
        # Position in bin units: linear within each bin, extended linearly outside.
        u = j.to(y.dtype) + (y - start) / width
        if self.target_smoothing == "none":
            ce = -lsm.gather(-1, j[..., None])[..., 0]
        elif self.target_smoothing == "two_hot":
            v = (u - 0.5).clamp(0, k - 1)  # position among the bin centres
            i = v.floor().clamp(max=k - 2)
            frac = v - i
            i = i.long()[..., None]
            ce = -((1 - frac) * lsm.gather(-1, i)[..., 0] + frac * lsm.gather(-1, i + 1)[..., 0])
        else:
            grid = torch.arange(k + 1, dtype=y.dtype, device=y.device)
            cdf = _math.ndtr((grid - u[..., None]) / self.smoothing_width)
            if self.tails is not None:  # the tails take all the mass beyond the inner edges
                cdf = torch.cat(
                    [torch.zeros_like(cdf[..., :1]), cdf[..., 1:-1], torch.ones_like(cdf[..., :1])],
                    -1,
                )
            mass = cdf[..., 1:] - cdf[..., :-1]
            target = mass / mass.sum(-1, keepdim=True)
            ce = -(target * lsm).sum(-1)
        unit = torch.log(width)
        if self.tails is not None:
            sl, xl, sr, xr = self._tails(g)
            dl, dr = self._distances(g, y)
            unit = torch.where(j == 0, -_tail_log_pdf(dl, sl, xl), unit)
            unit = torch.where(j == k - 1, -_tail_log_pdf(dr, sr, xr), unit)
        return ce + unit

    def _loss_warnings(self, p: Params, y: Tensor, observed: Tensor) -> list[str]:
        if self.tails is not None:
            return []
        low, high = self.low.to(y), self.high.to(y)
        outside = observed & ((y < low) | (y > high))
        count = int(outside.sum())
        if count == 0:
            return []
        return [
            f"{count} of {int(observed.sum())} observed targets of this batch lie outside the "
            f"bounds {self._bounds_repr()} of {type(self).__name__}: train_nll clamps them to "
            "the nearest bound, and log_prob gives them -inf. Widen bounds if they are not "
            "outliers, or use tails='gpd'"
        ]

    # ------------------------------------------------------------------ distribution

    def _log_prob(self, p: Params, y: Tensor) -> Tensor:
        k = self.num_bins
        g = self._grid(p["logits"])
        lsm = torch.log_softmax(p["logits"], -1)
        j = self._locate(y, g.edges)
        lp = self._take(lsm, j) - self._take(torch.log(g.widths), j)
        if self.tails is None:
            inside = (y >= g.edges[..., 0]) & (y <= g.edges[..., -1])
            return torch.where(inside, lp, torch.full_like(lp, -torch.inf))
        sl, xl, sr, xr = self._tails(g)
        dl, dr = self._distances(g, y)
        lp = torch.where(j == 0, lsm[..., 0] + _tail_log_pdf(dl, sl, xl), lp)
        return torch.where(j == k - 1, lsm[..., -1] + _tail_log_pdf(dr, sr, xr), lp)

    def _cdf(self, p: Params, y: Tensor) -> Tensor:
        k = self.num_bins
        g = self._grid(p["logits"])
        probs = torch.softmax(p["logits"], -1)
        below = torch.cumsum(probs, -1) - probs  # mass of the bins before each bin
        j = self._locate(y, g.edges)
        yf = torch.where(torch.isfinite(y), y, torch.zeros_like(y))
        frac = ((yf - self._take(g.edges[..., :-1], j)) / self._take(g.widths, j)).clamp(0, 1)
        c = self._take(below, j) + self._take(probs, j) * frac
        if self.tails is None:
            c = torch.where(y >= g.edges[..., -1], torch.ones_like(c), c)
            return torch.where(y <= g.edges[..., 0], torch.zeros_like(c), c)
        sl, xl, sr, xr = self._tails(g)
        dl, dr = self._distances(g, y)
        c = torch.where(j == 0, probs[..., 0] * _tail_sf(dl, sl, xl), c)
        return torch.where(j == k - 1, 1 - probs[..., -1] * _tail_sf(dr, sr, xr), c)

    def _moments(self, p: Params) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Return the probabilities, the centre and variance of each bin, and a reference.

        The centres are relative to the middle edge, so that the mean and the variance
        keep their accuracy far from 0. A tail's centre is its inner edge plus or minus
        the mean distance, its variance that of the distance.
        """
        g = self._grid(p["logits"])
        probs = torch.softmax(p["logits"], -1)
        ref = g.edges[..., self.num_bins // 2]
        centres = (g.edges[..., :-1] - ref[..., None]) + g.widths / 2
        var = g.widths * g.widths / 12
        if self.tails is not None:
            sl, xl, sr, xr = self._tails(g)
            left = (g.edges[..., 1] - ref) - _tail_mean(sl, xl)
            right = (g.edges[..., -2] - ref) + _tail_mean(sr, xr)
            centres = torch.cat([left[..., None], centres[..., 1:-1], right[..., None]], -1)
            var = torch.cat(
                [_tail_var(sl, xl)[..., None], var[..., 1:-1], _tail_var(sr, xr)[..., None]], -1
            )
        return probs, centres, var, ref

    def _mean(self, p: Params) -> Tensor:
        probs, centres, _, ref = self._moments(p)
        return ref + (probs * centres).sum(-1)

    def _stddev(self, p: Params) -> Tensor:
        probs, centres, var, _ = self._moments(p)
        m = (probs * centres).sum(-1, keepdim=True)
        return torch.sqrt((probs * ((centres - m) ** 2 + var)).sum(-1))

    def _inverse(self, p: Params, u: Tensor) -> Tensor:
        """Return the quantile at level ``u`` (a tensor broadcasting with the elements)."""
        k = self.num_bins
        g = self._grid(p["logits"])
        probs = torch.softmax(p["logits"], -1)
        # Samples have leading sample dims: give the bins the shape of u for gather.
        shape = torch.broadcast_shapes(u.shape, probs.shape[:-1])  # type: ignore[no-untyped-call]
        probs = probs.expand(shape + probs.shape[-1:])
        upper = torch.cumsum(probs, -1)
        # The first bin whose upper cdf reaches u; float rounding cannot pass the last.
        j = (upper < u[..., None]).sum(-1).clamp(max=k - 1)
        index = j[..., None]
        mass = probs.gather(-1, index)[..., 0]
        start = upper.gather(-1, index)[..., 0] - mass
        tiny = torch.finfo(mass.dtype).tiny
        frac = ((u - start) / mass.clamp(min=tiny)).clamp(0, 1)
        x = self._take(g.edges[..., :-1], j) + self._take(g.widths, j) * frac
        if self.tails is None:
            return x
        sl, xl, sr, xr = self._tails(g)
        r_left = (u / probs[..., 0].clamp(min=tiny)).clamp(min=tiny, max=1.0)
        r_right = ((1 - u) / probs[..., -1].clamp(min=tiny)).clamp(min=tiny, max=1.0)
        x = torch.where(j == 0, g.edges[..., 1] - _tail_isf(r_left, sl, xl), x)
        return torch.where(j == k - 1, g.edges[..., -2] + _tail_isf(r_right, sr, xr), x)

    def _quantiles(self, p: Params, levels: list[float]) -> Tensor:
        logits = p["logits"]
        out = []
        for q in levels:
            u = torch.full(logits.shape[:-1], q, dtype=logits.dtype, device=logits.device)
            out.append(self._inverse(p, u))
        return torch.stack(out, -1)

    def _inner_mask(self, like: Tensor) -> Tensor:
        """Return the bins that are bins, not tails: all without tails."""
        k = self.num_bins
        flags = [1.0] * k if self.tails is None else [0.0] + [1.0] * (k - 2) + [0.0]
        return torch.tensor(flags, dtype=like.dtype, device=like.device)

    def _crps(self, p: Params, y: Tensor) -> Tensor:
        g = self._grid(p["logits"])
        probs = torch.softmax(p["logits"], -1)
        below = torch.cumsum(probs, -1) - probs  # F at the left edge of each bin
        # 1 - F at the right edge, summed from the top: accurate where F is near 1.
        above = torch.flip(torch.cumsum(torch.flip(probs, (-1,)), -1), (-1,)) - probs
        # Each bin is split at y clamped into it: F^2 to the left, (1 - F)^2 to the right.
        yf = torch.where(torch.isfinite(y), y, torch.zeros_like(y))[..., None]
        t = ((yf - g.edges[..., :-1]) / g.widths).clamp(0, 1)
        f = below + probs * t
        r = above + probs * (1 - t)  # 1 - F at the split
        left = t * (below * below + below * f + f * f)
        right = (1 - t) * (r * r + r * above + above * above)
        inner = (g.widths * (left + right) * self._inner_mask(probs)).sum(-1) / 3
        if self.tails is None:
            outside = (g.edges[..., 0] - y).clamp(min=0) + (y - g.edges[..., -1]).clamp(min=0)
            return inner + outside
        sl, xl, sr, xr = self._tails(g)
        dl, dr = self._distances(g, y)
        p0, pk = probs[..., 0], probs[..., -1]
        tail_left = p0 * p0 * sl / (2 - xl) + dl - 2 * p0 * _tail_min_mean(dl, sl, xl)
        tail_right = pk * pk * sr / (2 - xr) + dr - 2 * pk * _tail_min_mean(dr, sr, xr)
        return inner + tail_left + tail_right

    def _entropy(self, p: Params) -> Tensor:
        g = self._grid(p["logits"])
        log_probs = torch.log_softmax(p["logits"], -1)
        h = torch.log(g.widths)
        if self.tails is not None:
            sl, xl, sr, xr = self._tails(g)
            hl, hr = torch.log(sl) + xl + 1, torch.log(sr) + xr + 1
            h = torch.cat([hl[..., None], h[..., 1:-1], hr[..., None]], -1)
        probs = torch.exp(log_probs)
        return -(probs * log_probs).sum(-1) + (probs * h).sum(-1)

    def _bin_excess(self, logits: Tensor, k: Tensor, upper: bool, levels: bool = False) -> Tensor:
        """Return ``E[(Y - k)+]`` (``upper``) or ``E[(k - Y)+]``; ``logits`` end with the bins.

        Bin ``i`` adds ``pi_i ((b_i - k)+ + w_i (1 - t)^2 / 2)`` above ``k`` and
        ``pi_i ((k - b_{i+1})+ + w_i t^2 / 2)`` below it, ``t = clamp((k - b_i) / w_i, 0,
        1)``; a tail adds the excess or the deficit of its distance: positive terms, no
        difference of the mean and a tail. ``levels``: ``k`` ends with an axis of levels,
        which the edges lack.
        """
        g = self._grid(logits, levels)
        probs = torch.softmax(logits, -1)
        a, w = g.edges[..., :-1], g.widths
        kk = k[..., None]
        t = ((kk - a) / w).clamp(0.0, 1.0)
        if upper:
            part = (a - kk).clamp(min=0.0) + 0.5 * w * (1 - t) ** 2
        else:
            part = (kk - (a + w)).clamp(min=0.0) + 0.5 * w * t * t
        total = (probs * part * self._inner_mask(probs)).sum(-1)
        if self.tails is None:
            return total
        sl, xl, sr, xr = self._tails(g)
        e1, ek = g.edges[..., 1], g.edges[..., -2]
        xl_dist, xr_dist = (e1 - k).clamp(min=0.0), (k - ek).clamp(min=0.0)
        if upper:
            left = xl_dist - _tail_min_mean(xl_dist, sl, xl)
            right = (ek - k).clamp(min=0.0) + _tail_excess(xr_dist, sr, xr)
        else:
            left = (k - e1).clamp(min=0.0) + _tail_excess(xl_dist, sl, xl)
            right = xr_dist - _tail_min_mean(xr_dist, sr, xr)
        return total + probs[..., 0] * left + probs[..., -1] * right

    def _expected_excess(self, p: Params, k: Tensor) -> Tensor:
        return self._bin_excess(p["logits"], k, upper=True)

    def _expected_deficit(self, p: Params, k: Tensor) -> Tensor:
        return self._bin_excess(p["logits"], k, upper=False)

    def _tail_means(self, p: Params, levels: list[float], upper: bool) -> Tensor:
        # Rockafellar and Uryasev at the quantile, with the bins kept on the last axis.
        q = self._quantiles(p, levels)
        logits = p["logits"][..., None, :]
        inv = [1 / (1 - lv) if upper else 1 / lv for lv in levels]
        mass = torch.tensor(inv, dtype=q.dtype, device=q.device)
        if upper:
            return q + self._bin_excess(logits, q, upper=True, levels=True) * mass
        return q - self._bin_excess(logits, q, upper=False, levels=True) * mass

    def _safe_value(self, p: Params) -> Tensor:
        g = self._grid(p["logits"])
        middle = (g.edges[..., 0] + g.edges[..., -1]) / 2
        return torch.zeros_like(p["logits"][..., 0]) + middle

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
        return self._inverse(p, noise)

    def _to_support(self, y: Tensor) -> Tensor:
        if not y.is_floating_point():
            return y
        if self.tails is not None:
            return super()._to_support(y)
        low, high = self.low.to(y), self.high.to(y)
        return torch.minimum(torch.maximum(y, low), high)

    def _kl(self, p: Params, q: Params) -> Tensor:
        # The same bins and tails: the KL of the bin probabilities (the widths cancel).
        log_p = torch.log_softmax(p["logits"], -1)
        log_q = torch.log_softmax(q["logits"], -1)
        return (torch.exp(log_p) * (log_p - log_q)).sum(-1)
