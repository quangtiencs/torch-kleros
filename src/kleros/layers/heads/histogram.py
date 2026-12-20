"""Histogram distribution head: a density that is constant within each of fixed bins."""

import math
from collections.abc import Sequence
from typing import Literal, Self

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
# Share of the range of the training targets added on each side by bounds="auto".
_AUTO_MARGIN = 0.05
# The quantiles of the training targets that robust=True takes as bounds (design 0017,
# follow-up): the rarest 1 % of targets lies outside and is clamped in training.
_ROBUST_LEVELS = (0.005, 0.995)


def _bounds_loaded(module: nn.Module, incompatible_keys: object) -> None:
    """Mark bounds="auto" as set once a state dict with finite bounds is loaded."""
    assert isinstance(module, IndependentHistogram)
    if module._auto:
        module._ready = bool(torch.isfinite(module.low).all() & torch.isfinite(module.high).all())


class IndependentHistogram(DistributionHead):
    r"""Histogram distribution head: a density that is constant within fixed bins.

    Maps the network output to the probabilities of ``num_bins`` equal bins that span a
    fixed range, for every element of the target. The prediction is a histogram:
    regression trained as classification. The softmax represents several modes and any
    skew without a choice of family, and the cross-entropy has bounded gradients, which
    keeps training stable when the targets are noisy or move during training, for
    example targets computed from the model's own predictions.

    Read more in the :ref:`User Guide <heads-histogram>`.

    Parameters
    ----------
    bounds : "auto" or tuple of (float or Tensor of shape event_shape), default=None
        Range ``(low, high)`` of the bins, in original units. ``"auto"`` sets it from
        the training targets in :meth:`estimate_target_stats_`. ``None`` raises: the range
        must be chosen.
    num_bins : int, default=64
        Number of equal bins :math:`K \ge 2`.
    event_shape : int or tuple of int, default=()
        Shape of one target. ``()`` means one scalar target per sample.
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
    target_smoothing : str
        Target of the cross-entropy.
    smoothing_width : float
        Standard deviation of the ``"gaussian"`` target, in bin widths.
    low, high : Tensor of shape event_shape
        Bounds of the bins, float32 buffers. NaN until :meth:`estimate_target_stats_`
        sets them when ``bounds="auto"``.

    Raises
    ------
    ValueError
        If ``bounds`` is ``None``, a string other than ``"auto"``, not a pair, of the
        wrong shape, not finite or with ``high <= low``; if ``num_bins < 2``,
        ``target_smoothing`` is unknown, ``smoothing_width`` is not finite and positive,
        or ``event_shape`` is invalid.

    See Also
    --------
    IndependentSplineQuantile : No fixed range; trained with the CRPS.
    IndependentMixtureNormal : Multimodal with a smooth density and unbounded support.
    IndependentCategorical : Class labels without order.

    Notes
    -----
    With bounds :math:`[l, h]`, bin width :math:`w = (h - l) / K` and probabilities
    :math:`\pi = \operatorname{softmax}(\ell)`, the density of one element is

    .. math::

        p(y) = \frac{\pi_k}{w} \quad \text{for } l + k w \le y < l + (k + 1) w,

    and 0 outside :math:`[l, h]`, where ``log_prob`` is ``-inf``. The distribution
    parameter is ``logits`` :math:`= \ell`, of shape ``(*event_shape, K)``
    (``"logits_softmax"``, no role); the head has no standardisation, because the bounds
    fix the units. The cdf is linear within each bin; the quantiles are its inverse, in
    closed form ("exact" tier), and cannot cross. The mean and the standard deviation
    always exist, the latter computed around the mean. :meth:`crps` is closed form, a
    sum of non-negative terms bin by bin; :meth:`kl_divergence` is closed form between
    two parameter sets of this head. Samples draw a bin, then a uniform point in it;
    ``rsample`` does not exist, because the bin is a discrete choice.

    :meth:`train_nll`, which :class:`~kleros.losses.NLLLoss` minimises, is the
    cross-entropy :math:`-\sum_k t_k \log \pi_k + \log w` with a target :math:`t` over
    the bins: ``"none"`` gives :math:`-\log p(y)`, the likelihood, which is proper.
    ``"two_hot"`` [1]_ and ``"gaussian"`` [1]_ [2]_ smooth :math:`y` over neighbouring
    bins. Smoothing acts as a regulariser: on supervised tasks the Gaussian target at
    0.75 bin widths lowered the test NLL on four of six (design 0017). Its cost is a
    predictive distribution wider by about the smoothing: with sharp data or corrupted
    targets the 90 % intervals covered 99.7 to 100 % of the test rows. Use ``"none"``
    when calibrated intervals matter more than stable training. ``log_prob`` is always
    the exact density of the histogram.

    Targets outside ``[low, high]`` are clamped to the nearest bound by
    :meth:`train_nll`, so they count in the outer bins; the loss warns once, on its
    first batch, with their number. Limits: the support is ``[low, high]``; the density
    cannot be narrower than one bin, so with noise far below the bin width the head is
    less accurate than a family; ``proj`` has ``K`` outputs per element.

    :meth:`~kleros.layers.DistributionHead.entropy` is
    :math:`-\sum_k \pi_k \log \pi_k + \log w` from ``log_softmax``.
    :meth:`~kleros.layers.DistributionHead.expected_excess` sums the bins, each a uniform
    piece: in bin units :math:`u`, bin :math:`i` adds
    :math:`w \pi_i ((i - u)_+ + (1 - t_i)^2 / 2)`, :math:`t_i` the share of the bin below
    the threshold, non-negative terms; the deficit is the mirror. ``upper_cvar`` and
    ``lower_cvar`` are the quantile plus the excess over the tail mass (Rockafellar and
    Uryasev).

    References
    ----------
    .. [1] J. Farebrother et al., "Stop regressing: training value functions via
       classification for scalable deep RL", ICML 2024. :arxiv:`2403.03950`
    .. [2] E. Imani and M. White, "Improving regression performance with distributional
       losses", ICML 2018. :arxiv:`1806.04613`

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
    """

    has_kl = True
    has_crps = True
    has_entropy = True
    has_cvar = True

    low: Tensor
    high: Tensor

    def __init__(
        self,
        *,
        bounds: Literal["auto"] | tuple[float | Tensor, float | Tensor] | None = None,
        num_bins: int = 64,
        event_shape: int | Sequence[int] = (),
        target_smoothing: Literal["gaussian", "two_hot", "none"] = "gaussian",
        smoothing_width: float = 0.75,
    ) -> None:
        name = type(self).__name__
        if isinstance(num_bins, bool) or not isinstance(num_bins, int) or num_bins < 2:
            raise ValueError(f"{name} needs an int num_bins >= 2, got {num_bins!r}")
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
        self.target_smoothing = target_smoothing
        self.smoothing_width = width
        super().__init__(event_shape=event_shape)
        self._auto = isinstance(bounds, str) and bounds == "auto"
        if self._auto:
            nan = torch.full(self.event_shape, math.nan, dtype=torch.float32)
            low, high = nan, nan.clone()
        else:
            low, high = self._check_bounds(bounds)
        self.register_buffer("low", low)
        self.register_buffer("high", high)
        self._ready = not self._auto
        self.register_load_state_dict_post_hook(_bounds_loaded)  # type: ignore[no-untyped-call]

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

    def _bounds_repr(self) -> object:
        if self._auto and not self._ready:
            return "auto"
        low, high = self.low.double().flatten(), self.high.double().flatten()
        if bool((low == low[0]).all() & (high == high[0]).all()):
            return (float(low[0]), float(high[0]))
        return (self.low.tolist(), self.high.tolist())

    def _signature_kwargs(self) -> dict[str, object]:
        return {
            **super()._signature_kwargs(),
            "bounds": self._bounds_repr(),
            "num_bins": self.num_bins,
        }

    def _constructor_kwargs(self) -> dict[str, object]:
        bounds = self._bounds_repr()
        return {
            "event_shape": list(self.event_shape),
            "bounds": list(bounds) if isinstance(bounds, tuple) else bounds,
            "num_bins": self.num_bins,
            "target_smoothing": self.target_smoothing,
            "smoothing_width": self.smoothing_width,
        }

    # ------------------------------------------------------------------ bounds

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

    def _grid(self, like: Tensor) -> tuple[Tensor, Tensor]:
        """Return ``low`` and the bin width, shape ``event_shape``, in the dtype of ``like``."""
        low = self.low.to(dtype=like.dtype, device=like.device)
        high = self.high.to(dtype=like.dtype, device=like.device)
        return low, (high - low) / self.num_bins

    @torch.no_grad()
    def estimate_target_stats_(
        self, y: Tensor, mask: Tensor | None = None, *, robust: bool = False
    ) -> Self:
        """Set the bounds of ``bounds="auto"`` from training targets.

        Every element gets the range of its observed targets, widened by 5 % on each
        side, so that targets slightly beyond the training range keep a finite density.
        With ``robust=True`` it gets instead the 0.5 % and 99.5 % quantiles of its
        observed targets, so that a few extreme targets cannot spread the bins over
        values that are almost never seen. Masked entries and NaNs are ignored.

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
            training clamps it and ``log_prob`` is ``-inf``. Prefer it for heavy-tailed
            targets.

        Returns
        -------
        Self
            The head, so that calls chain.

        Raises
        ------
        TypeError
            If the head was built with fixed bounds, or ``mask`` is not bool.
        ValueError
            If the shapes do not match, an observed value is infinite, or an element has no
            observed value or zero spread.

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
        self.low.copy_((lo - pad).to(self.low.dtype))
        self.high.copy_((hi + pad).to(self.high.dtype))
        self._ready = True
        return self

    # ------------------------------------------------------------------ training

    def train_nll(self, p: Params, y: Tensor) -> Tensor:
        """Compute the per-element training loss: the cross-entropy of a smoothed target.

        The target over the bins follows ``target_smoothing``; ``log w`` is added, so that
        with ``"none"`` the loss equals ``-log_prob``. Targets outside ``[low, high]`` are
        clamped to the nearest bound first. :class:`~kleros.losses.NLLLoss` sums it over
        event dims.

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
        low, w = self._grid(y)
        lsm = torch.log_softmax(p["logits"], -1)
        # Position in bin units, inside [0, K]: out-of-range targets count at a bound.
        u = ((y - low) / w).clamp(0, k)
        if self.target_smoothing == "none":
            j = u.floor().clamp(max=k - 1).long()
            ce = -lsm.gather(-1, j[..., None])[..., 0]
        elif self.target_smoothing == "two_hot":
            v = (u - 0.5).clamp(0, k - 1)  # position among the bin centres
            j = v.floor().clamp(max=k - 2)
            frac = v - j
            j = j.long()[..., None]
            ce = -((1 - frac) * lsm.gather(-1, j)[..., 0] + frac * lsm.gather(-1, j + 1)[..., 0])
        else:
            edges = torch.arange(k + 1, dtype=y.dtype, device=y.device)
            cdf = _math.ndtr((edges - u[..., None]) / self.smoothing_width)
            mass = cdf[..., 1:] - cdf[..., :-1]
            target = mass / mass.sum(-1, keepdim=True)
            ce = -(target * lsm).sum(-1)
        return ce + torch.log(w)

    def _loss_warnings(self, p: Params, y: Tensor, observed: Tensor) -> list[str]:
        low, high = self.low.to(y), self.high.to(y)
        outside = observed & ((y < low) | (y > high))
        count = int(outside.sum())
        if count == 0:
            return []
        return [
            f"{count} of {int(observed.sum())} observed targets of this batch lie outside the "
            f"bounds {self._bounds_repr()} of {type(self).__name__}: train_nll clamps them to "
            "the nearest bound, and log_prob gives them -inf. Widen bounds if they are not "
            "outliers"
        ]

    # ------------------------------------------------------------------ distribution

    def _position(self, p: Params, y: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Return ``y`` in bin units, its bin index (int64) and the share of the bin below."""
        low, w = self._grid(p["logits"])
        u = (y - low) / w
        finite = torch.where(torch.isfinite(u), u, torch.zeros_like(u))
        j = finite.floor().clamp(0, self.num_bins - 1)
        return u, j.long(), (finite - j).clamp(0, 1)

    def _log_prob(self, p: Params, y: Tensor) -> Tensor:
        low, w = self._grid(p["logits"])
        high = self.high.to(low)
        _, j, _ = self._position(p, y)
        lp = torch.log_softmax(p["logits"], -1).gather(-1, j[..., None])[..., 0] - torch.log(w)
        inside = (y >= low) & (y <= high)
        return torch.where(inside, lp, torch.full_like(lp, -torch.inf))

    def _cdf(self, p: Params, y: Tensor) -> Tensor:
        u, j, frac = self._position(p, y)
        probs = torch.softmax(p["logits"], -1)
        below = torch.cumsum(probs, -1) - probs  # mass of the bins before each bin
        index = j[..., None]
        c = below.gather(-1, index)[..., 0] + probs.gather(-1, index)[..., 0] * frac
        c = torch.where(u >= self.num_bins, torch.ones_like(c), c)
        return torch.where(u <= 0, torch.zeros_like(c), c)

    def _centres(self, like: Tensor) -> Tensor:
        return torch.arange(self.num_bins, dtype=like.dtype, device=like.device) + 0.5

    def _mean(self, p: Params) -> Tensor:
        low, w = self._grid(p["logits"])
        probs = torch.softmax(p["logits"], -1)
        return low + w * (probs * self._centres(probs)).sum(-1)

    def _stddev(self, p: Params) -> Tensor:
        _, w = self._grid(p["logits"])
        probs = torch.softmax(p["logits"], -1)
        centres = self._centres(probs)
        m = (probs * centres).sum(-1, keepdim=True)
        # Around the mean, in bin units, plus the variance 1/12 within a bin.
        var = (probs * (centres - m) ** 2).sum(-1) + 1 / 12
        return w * torch.sqrt(var)

    def _inverse(self, p: Params, u: Tensor) -> Tensor:
        """Return the quantile at level ``u`` (a tensor broadcasting with the elements)."""
        low, w = self._grid(p["logits"])
        probs = torch.softmax(p["logits"], -1)
        # Samples have leading sample dims: give the bins the shape of u for gather.
        shape = torch.broadcast_shapes(u.shape, probs.shape[:-1])  # type: ignore[no-untyped-call]
        probs = probs.expand(shape + probs.shape[-1:])
        upper = torch.cumsum(probs, -1)
        # The first bin whose upper cdf reaches u; float rounding cannot pass the last.
        j = (upper < u[..., None]).sum(-1).clamp(max=self.num_bins - 1)
        index = j[..., None]
        mass = probs.gather(-1, index)[..., 0]
        start = upper.gather(-1, index)[..., 0] - mass
        tiny = torch.finfo(mass.dtype).tiny
        frac = ((u - start) / mass.clamp(min=tiny)).clamp(0, 1)
        return low + w * (j.to(u.dtype) + frac)

    def _quantiles(self, p: Params, levels: list[float]) -> Tensor:
        logits = p["logits"]
        out = []
        for q in levels:
            u = torch.full(logits.shape[:-1], q, dtype=logits.dtype, device=logits.device)
            out.append(self._inverse(p, u))
        return torch.stack(out, -1)

    def _crps(self, p: Params, y: Tensor) -> Tensor:
        k = self.num_bins
        _, w = self._grid(p["logits"])
        u, _, _ = self._position(p, y)
        probs = torch.softmax(p["logits"], -1)
        below = torch.cumsum(probs, -1) - probs  # F at the left edge of each bin
        # 1 - F at the right edge, summed from the top: accurate where F is near 1.
        above = torch.flip(torch.cumsum(torch.flip(probs, (-1,)), -1), (-1,)) - probs
        start = torch.arange(k, dtype=probs.dtype, device=probs.device)
        # Each bin is split at y clamped into it: F^2 to the left, (1 - F)^2 to the right.
        uu = torch.where(torch.isfinite(u), u, torch.zeros_like(u))[..., None]
        t = (uu - start).clamp(0, 1)
        f = below + probs * t
        g = above + probs * (1 - t)  # 1 - F at the split
        left = t * (below * below + below * f + f * f)
        right = (1 - t) * (g * g + g * above + above * above)
        inner = (left + right).sum(-1) / 3
        outside = (-u).clamp(min=0) + (u - k).clamp(min=0)
        return w * (inner + outside)

    def _entropy(self, p: Params) -> Tensor:
        _, w = self._grid(p["logits"])
        log_probs = torch.log_softmax(p["logits"], -1)
        return -(torch.exp(log_probs) * log_probs).sum(-1) + torch.log(w)

    def _bin_excess(self, logits: Tensor, k: Tensor, upper: bool, levels: bool = False) -> Tensor:
        """Return ``E[(Y - k)+]`` (``upper``) or ``E[(k - Y)+]``; ``logits`` end with the bins.

        In bin units ``u``, bin ``i`` adds ``pi_i ((i - u)+ + (1 - t)^2 / 2)`` above ``u``
        and ``pi_i ((u - i - 1)+ + t^2 / 2)`` below it, ``t = clamp(u - i, 0, 1)``: positive
        terms, no difference of the mean and a tail. ``levels``: ``k`` ends with an axis
        of levels, which the bounds lack.
        """
        low, w = self._grid(logits)
        if levels:
            low, w = low[..., None], w[..., None]
        probs = torch.softmax(logits, -1)
        u = ((k - low) / w)[..., None]
        start = torch.arange(self.num_bins, dtype=probs.dtype, device=probs.device)
        t = (u - start).clamp(0.0, 1.0)
        if upper:
            part = (start - u).clamp(min=0.0) + 0.5 * (1 - t) ** 2
        else:
            part = (u - start - 1).clamp(min=0.0) + 0.5 * t * t
        return w * (probs * part).sum(-1)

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
        low, w = self._grid(p["logits"])
        return torch.zeros_like(p["logits"][..., 0]) + (low + w * (self.num_bins / 2))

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
        low, high = self.low.to(y), self.high.to(y)
        return torch.minimum(torch.maximum(y, low), high)

    def _kl(self, p: Params, q: Params) -> Tensor:
        # The same bins: the KL of the bin probabilities (the widths cancel).
        log_p = torch.log_softmax(p["logits"], -1)
        log_q = torch.log_softmax(q["logits"], -1)
        return (torch.exp(log_p) * (log_p - log_q)).sum(-1)
