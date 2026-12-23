"""Spline quantile function head: a piecewise-linear quantile function with two tails."""

import math
from collections.abc import Sequence

import torch
from torch import Tensor

from kleros import _math
from kleros._typing import Noise, Params
from kleros.layers.heads._base import DistributionHead, ParamSpec
from kleros.layers.heads.discrete_laplace import expm1_plus

__all__ = ["IndependentSplineQuantile"]

_DEFAULT_KNOTS = 19


def _as_levels(
    num_knots: int | None,
    levels: Sequence[float] | None,
    name: str = "IndependentSplineQuantile",
    min_levels: int = 2,
) -> tuple[float, ...]:
    """Return the validated levels of the knots, from ``num_knots`` or ``levels``."""
    if levels is None:
        k = _DEFAULT_KNOTS if num_knots is None else num_knots
        if isinstance(k, bool) or not isinstance(k, int) or k < 3 or k % 2 == 0:
            raise ValueError(
                f"{name} needs an odd int num_knots >= 3, so that the median is a knot, got "
                f"{num_knots!r}; for other levels pass levels=, e.g. levels=(0.1, 0.5, 0.9)"
            )
        return tuple(i / (k + 1) for i in range(1, k + 1))
    if isinstance(levels, str | Tensor) or not isinstance(levels, Sequence):
        raise TypeError(
            f"{name} takes levels as a sequence of floats, e.g. levels=(0.1, 0.5, 0.9), got "
            f"{type(levels).__name__}"
        )
    out = tuple(float(a) for a in levels)
    if num_knots is not None and num_knots != len(out):
        raise ValueError(
            f"{name} got num_knots={num_knots!r} and {len(out)} levels; pass one of them, or "
            f"num_knots={len(out)}"
        )
    increasing = all(a < b for a, b in zip(out[:-1], out[1:], strict=True))
    if len(out) < min_levels or not (0.0 < out[0] and out[-1] < 1.0) or not increasing:
        raise ValueError(
            f"{name} needs at least {min_levels} levels, strictly increasing and inside "
            f"(0, 1), got {list(out)}"
        )
    return out


class IndependentSplineQuantile(DistributionHead):
    r"""Spline quantile function head: a piecewise-linear quantile function with two tails.

    Maps the network output to the quantiles of every element of the target at fixed
    levels, the knots, and to the scale of an exponential tail on each side. Between two
    knots the quantile function is linear. No family is assumed, so the head fits skewed,
    heavy-tailed and multimodal targets alike, and its quantiles, cdf, mean, standard
    deviation and samples stay closed form. It is trained with
    :class:`~kleros.losses.CRPSLoss`, not with the likelihood.

    Read more in the :ref:`User Guide <heads-spline-quantile>`.

    Parameters
    ----------
    event_shape : int or tuple of int, default=()
        Shape of one target. ``()`` means one scalar target per sample.
    num_knots : int, default=None
        Number of knots :math:`K`, odd and at least 3, at the levels
        :math:`i / (K + 1)`: the same probability in every piece and in each tail.
        ``None`` means 19, or the number of ``levels`` when those are passed.
    levels : sequence of float, default=None
        Levels of the knots, at least 2, strictly increasing and inside (0, 1). ``None``
        means the levels of ``num_knots``.
    target_loc, target_scale : float or Tensor of shape event_shape, default=None
        Standardisation statistics. ``None`` means 0 and 1. See
        :meth:`~kleros.layers.DistributionHead.estimate_target_stats_`.
    min_positive : float, default=1e-6
        Floor of every gap and of both tail scales, relative to ``target_scale``.

    Attributes
    ----------
    input_size : int
        Number of raw features the head expects, ``(K + 2) * prod(event_shape)``.
    levels : tuple of float
        Levels of the knots.
    num_knots : int
        Number of knots :math:`K`.
    loc_level : float
        The level whose quantile is ``loc``: the level nearest to 0.5 (the lower one of a
        tie), which is 0.5 for the default levels.

    Raises
    ------
    TypeError
        If ``levels`` is not a sequence of floats.
    ValueError
        If ``num_knots`` is not an odd int of at least 3, ``levels`` are fewer than 2, not
        increasing or outside (0, 1), ``num_knots`` contradicts ``levels``, or
        ``event_shape``, ``min_positive`` or the statistics are invalid.

    See Also
    --------
    kleros.losses.CRPSLoss : The loss that trains this head.
    IndependentJohnsonSU : A family with skewness and tail weight, four raw values.
    IndependentMixtureNormal : Multimodal with a smooth density; quantiles by bisection.

    Notes
    -----
    With levels :math:`a_1 < \dots < a_K`, knots :math:`k_1 < \dots < k_K` and tail scales
    :math:`s_l, s_r`, the quantile function of one element is

    .. math::

        Q(a) = \begin{cases}
            k_1 + s_l \log(a / a_1) & a < a_1 \\
            k_i + (k_{i+1} - k_i) \dfrac{a - a_i}{a_{i+1} - a_i}
                & a_i \le a \le a_{i+1} \\
            k_K - s_r \log\dfrac{1 - a}{1 - a_K} & a > a_K
        \end{cases}

    This is the spline quantile function of [1]_ with fixed levels and exponential tails,
    the incremental form of [2]_ with one linear piece per interval. The distribution
    parameters are ``loc`` (``"real"``, role ``"location"``), the knot at ``loc_level``;
    ``gaps`` of shape ``(*event_shape, K - 1)`` (``"positive"``, role ``"scale"``), the
    differences :math:`k_{i+1} - k_i`; and ``left_scale`` :math:`= s_l` and
    ``right_scale`` :math:`= s_r` (``"positive"``, role ``"scale"``). The knots are
    ``head.quantiles(params, head.levels)``. Every formula works with ``y - loc`` and
    with sums of the gaps, never with differences of knots, which cancel in float32.

    The density is a step function: :math:`(a_{i+1} - a_i) / (k_{i+1} - k_i)` between two
    knots and exponential beyond the outer ones, positive on the real line. Maximum
    likelihood does not train it: the gradient of one term only narrows the piece that
    holds the target. :class:`~kleros.losses.NLLLoss` therefore raises ``TypeError``, and
    the head trains with the continuous ranked probability score [3]_, which
    :meth:`~kleros.layers.DistributionHead.crps` gives in closed form as a sum of
    non-negative terms. ``log_prob`` and ``nll`` remain for evaluation on held-out data.

    Quantiles are closed form, of the "exact" tier, and cannot cross: the piece of a
    served level is found when the graph is built. The mean is ``loc`` plus a weighted sum
    of the gaps and the tail scales, and the standard deviation a sum of non-negative
    terms around the mean; both always exist. Samples are :math:`Q(u)` of a uniform
    :math:`u`, so ``rsample`` is available. ``to_torch`` and ``kl_divergence`` raise
    ``NotImplementedError``.

    Limits: a family that fits the data is at least as accurate with fewer raw values; a
    jump of the quantile function is spread over one piece; beyond the outer levels the
    tails are exponential, so a power law is underestimated far out.

    :meth:`~kleros.layers.DistributionHead.entropy` is
    :math:`\sum_i w_i \log(g_i / w_i) + a (1 + \log(s_l / a)) + b (1 + \log(s_r / b))`
    with :math:`w_i` the level width and :math:`g_i` the gap of a piece and :math:`a`,
    :math:`b` the masses of the tails. :meth:`~kleros.layers.DistributionHead.expected_excess`
    sums the pieces: a uniform piece of mass :math:`w` over :math:`[o, o + g]` adds
    :math:`w ((o - r)_+ + g (1 - t)^2 / 2)`, :math:`t` the share below
    :math:`r = k - \mathrm{loc}`, the right tail
    :math:`b ((o_K - r)_+ + s_r e^{-(r - o_K)_+ / s_r})` and the left one
    :math:`a s_l (e^{-x} - 1 + x)` with :math:`x = (o_1 - r)_+ / s_l`; the deficit is the
    mirror. ``upper_cvar`` and ``lower_cvar`` are the closed-form quantile plus the
    excess over the tail mass (Rockafellar and Uryasev).

    References
    ----------
    .. [1] J. Gasthaus, K. Benidis, Y. Wang, S. S. Rangapuram, D. Salinas, V. Flunkert and
       T. Januschowski, "Probabilistic forecasting with spline quantile function RNNs",
       AISTATS 2019, PMLR 89, 1901-1910.
    .. [2] Y. Park, D. Maddix, F.-X. Aubet, K. Kan, J. Gasthaus and Y. Wang, "Learning
       quantile functions without quantile crossing for distribution-free time series
       forecasting", AISTATS 2022. :arxiv:`2111.06581`
    .. [3] T. Gneiting and A. E. Raftery, "Strictly proper scoring rules, prediction, and
       estimation", Journal of the American Statistical Association 102(477), 359-378,
       2007. :doi:`10.1198/016214506000001437`

    Examples
    --------
    >>> import torch
    >>> import kleros
    >>> head = kleros.layers.IndependentSplineQuantile(event_shape=1, num_knots=5)
    >>> head.input_size
    7
    >>> # raw is unconstrained; the head applies each constraint, e.g. gaps > 0
    >>> params = head(torch.zeros(8, head.input_size))
    >>> {name: tuple(value.shape) for name, value in params.items()}
    {'loc': (8, 1), 'gaps': (8, 1, 4), 'left_scale': (8, 1), 'right_scale': (8, 1)}
    >>> head.quantiles(params, (0.1, 0.5, 0.9)).shape
    torch.Size([8, 1, 3])
    >>> loss_fn = kleros.losses.CRPSLoss(head)
    >>> loss_fn(params, torch.zeros(8, 1)).shape
    torch.Size([])
    """

    has_rsample = True
    has_crps = True
    has_cvar = True
    has_entropy = True
    _nll_error = (
        "has a piecewise-constant density, which maximum likelihood does not train (the "
        "gradient only narrows the piece that holds y); train it with "
        "kleros.losses.CRPSLoss(head)"
    )

    def __init__(
        self,
        *,
        event_shape: int | Sequence[int] = (),
        num_knots: int | None = None,
        levels: Sequence[float] | None = None,
        target_loc: float | Tensor | None = None,
        target_scale: float | Tensor | None = None,
        min_positive: float = 1e-6,
    ) -> None:
        self.levels: tuple[float, ...] = _as_levels(num_knots, levels)
        self.num_knots = len(self.levels)
        self._default_levels = levels is None
        self._anchor = min(range(self.num_knots), key=lambda i: abs(self.levels[i] - 0.5))
        super().__init__(
            event_shape=event_shape,
            target_loc=target_loc,
            target_scale=target_scale,
            min_positive=min_positive,
        )

    @property
    def loc_level(self) -> float:
        """Level whose quantile is ``loc``.

        The level nearest to 0.5, the lower one of a tie. The gaps are summed outwards
        from this knot, so the knots near the centre of the distribution keep the
        precision of ``loc``.

        Returns
        -------
        float
            One of ``levels``; 0.5 for the levels of ``num_knots``.

        See Also
        --------
        DistributionHead.quantile : ``quantile(params, head.loc_level)`` is ``loc``.

        Examples
        --------
        >>> import kleros
        >>> kleros.layers.IndependentSplineQuantile().loc_level
        0.5
        >>> kleros.layers.IndependentSplineQuantile(levels=(0.1, 0.4, 0.9)).loc_level
        0.4
        """
        return self.levels[self._anchor]

    def param_specs(self) -> dict[str, ParamSpec]:
        """Declare ``loc``, ``gaps``, ``left_scale`` and ``right_scale``.

        ``gaps`` has shape ``(*event_shape, K - 1)``, the others ``event_shape``. The raw
        layout lists all locations, then all gaps, flattened row-major with the piece index
        varying fastest, then the left and the right tail scales.

        Returns
        -------
        dict of str to ParamSpec
            The four distribution parameters, in raw-layout order.

        See Also
        --------
        DistributionHead.param_specs : The contract of this method.

        Examples
        --------
        >>> import kleros
        >>> head = kleros.layers.IndependentSplineQuantile(num_knots=5)
        >>> {name: spec.shape for name, spec in head.param_specs().items()}
        {'loc': (), 'gaps': (4,), 'left_scale': (), 'right_scale': ()}
        """
        e = self.event_shape
        return {
            "loc": ParamSpec(e, "real", role="location"),
            "gaps": ParamSpec(e + (self.num_knots - 1,), "positive", role="scale"),
            "left_scale": ParamSpec(e, "positive", role="scale"),
            "right_scale": ParamSpec(e, "positive", role="scale"),
        }

    def _signature_kwargs(self) -> dict[str, object]:
        kwargs = super()._signature_kwargs()
        if self._default_levels:
            return {**kwargs, "num_knots": self.num_knots}
        return {**kwargs, "levels": self.levels}

    def _constructor_kwargs(self) -> dict[str, object]:
        kwargs = super()._constructor_kwargs()
        if not self._default_levels:
            kwargs["levels"] = list(self.levels)  # metadata is JSON: no tuples
        return kwargs

    def _widths(self, like: Tensor) -> tuple[Tensor, Tensor]:
        """Return the lower level and the width in level of every piece, as constants."""
        lower = torch.tensor(self.levels[:-1], dtype=like.dtype, device=like.device)
        widths = [b - a for a, b in zip(self.levels[:-1], self.levels[1:], strict=True)]
        return lower, torch.tensor(widths, dtype=like.dtype, device=like.device)

    def _offsets(self, gaps: Tensor) -> Tensor:
        """Return the knots minus ``loc``: sums of the gaps, outwards from the anchor."""
        m = self._anchor
        parts = [torch.zeros_like(gaps[..., :1])]
        if m > 0:
            parts.insert(0, -torch.cumsum(gaps[..., :m].flip(-1), -1).flip(-1))
        if m < self.num_knots - 1:
            parts.append(torch.cumsum(gaps[..., m:], -1))
        return torch.cat(parts, -1)

    def _shares(self, p: Params, y: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Return the share of every piece below ``y``, and ``y`` beyond each outer knot."""
        offsets = self._offsets(p["gaps"])
        r = y - p["loc"]
        t = ((r[..., None] - offsets[..., :-1]) / p["gaps"]).clamp(0, 1)
        return t, r - offsets[..., 0], r - offsets[..., -1]

    def _log_prob(self, p: Params, y: Tensor) -> Tensor:
        gaps, s_l, s_r = p["gaps"], p["left_scale"], p["right_scale"]
        offsets = self._offsets(gaps)
        r = y - p["loc"]
        _, widths = self._widths(gaps)
        a1, bk = self.levels[0], 1 - self.levels[-1]
        left = math.log(a1) - torch.log(s_l) + (r - offsets[..., 0]).clamp(max=0) / s_l
        right = math.log(bk) - torch.log(s_r) - (r - offsets[..., -1]).clamp(min=0) / s_r
        table = torch.cat(
            [left[..., None], torch.log(widths) - torch.log(gaps), right[..., None]], -1
        )
        # The number of knots at or below y is the index of its piece; 0 and K are the tails.
        index = (r[..., None] >= offsets).sum(-1, keepdim=True)
        return table.gather(-1, index)[..., 0]

    def _cdf(self, p: Params, y: Tensor) -> Tensor:
        t, below, above = self._shares(p, y)
        _, widths = self._widths(t)
        a1, bk = self.levels[0], 1 - self.levels[-1]
        left = a1 * torch.exp(below.clamp(max=0) / p["left_scale"])
        right = -bk * _math.expm1(-above.clamp(min=0) / p["right_scale"])
        return left + (widths * t).sum(-1) + right

    def _mean_offset(self, p: Params, offsets: Tensor) -> Tensor:
        """Return the mean minus ``loc``."""
        _, widths = self._widths(offsets)
        a1, bk = self.levels[0], 1 - self.levels[-1]
        mid = (widths * (offsets[..., :-1] + p["gaps"] / 2)).sum(-1)
        left = a1 * (offsets[..., 0] - p["left_scale"])
        return left + mid + bk * (offsets[..., -1] + p["right_scale"])

    def _mean(self, p: Params) -> Tensor:
        return p["loc"] + self._mean_offset(p, self._offsets(p["gaps"]))

    def _stddev(self, p: Params) -> Tensor:
        gaps, s_l, s_r = p["gaps"], p["left_scale"], p["right_scale"]
        offsets = self._offsets(gaps)
        m = self._mean_offset(p, offsets)
        _, widths = self._widths(gaps)
        a1, bk = self.levels[0], 1 - self.levels[-1]
        # Both ends of every piece and both tails, around the mean: no E[y^2] - mean^2.
        u = offsets[..., :-1] - m[..., None]
        v = u + gaps
        mid = (widths * (u * u + u * v + v * v) / 3).sum(-1)
        left = a1 * ((offsets[..., 0] - s_l - m) ** 2 + s_l * s_l)
        right = bk * ((offsets[..., -1] + s_r - m) ** 2 + s_r * s_r)
        return torch.sqrt(left + mid + right)

    def _quantiles(self, p: Params, levels: list[float]) -> Tensor:
        gaps = p["gaps"]
        offsets = self._offsets(gaps)
        knots, k = self.levels, self.num_knots
        out = []
        for q in levels:
            # The piece of a served level is known here, so the graph holds no comparison.
            if q < knots[0]:
                value = offsets[..., 0] + p["left_scale"] * math.log(q / knots[0])
            elif q > knots[-1]:
                tail = math.log1p(-q) - math.log1p(-knots[-1])
                value = offsets[..., -1] - p["right_scale"] * tail
            else:
                i = max(j for j in range(k - 1) if knots[j] <= q)
                share = (q - knots[i]) / (knots[i + 1] - knots[i])
                # From the knot nearer to loc, and never beyond the other one: the sum
                # of the gaps that gave its offset may round differently (torch.cumsum
                # accumulates in float64), and levels on both sides of a knot must not cross.
                lo, hi = offsets[..., i], offsets[..., i + 1]
                if i < self._anchor:
                    value = torch.maximum(hi - gaps[..., i] * (1 - share), lo)
                else:
                    value = torch.minimum(lo + gaps[..., i] * share, hi)
            out.append(p["loc"] + value)
        return torch.stack(out, -1)

    def _crps(self, p: Params, y: Tensor) -> Tensor:
        gaps, s_l, s_r = p["gaps"], p["left_scale"], p["right_scale"]
        t, below, above = self._shares(p, y)
        lower, widths = self._widths(gaps)
        upper = lower + widths
        a1, bk = self.levels[0], 1 - self.levels[-1]
        # A piece is split at y clamped into it: F^2 below the split, (1 - F)^2 above.
        f = lower + widths * t
        g = 1 - f
        under = t * (lower * lower + lower * f + f * f)
        over = (1 - t) * (g * g + g * (1 - upper) + (1 - upper) ** 2)
        mid = (gaps * (under + over)).sum(-1) / 3
        d_l, d_r = (-below).clamp(min=0), above.clamp(min=0)
        left = a1 * a1 * s_l / 2 + d_l + 2 * a1 * s_l * _math.expm1(-d_l / s_l)
        right = bk * bk * s_r / 2 + d_r + 2 * bk * s_r * _math.expm1(-d_r / s_r)
        return left + mid + right

    def _entropy(self, p: Params) -> Tensor:
        # Uniform pieces of mass w over g, exponential tails of mass a and b over scales s:
        # sum w log(g / w) + a (1 + log(s_l / a)) + b (1 + log(s_r / b)).
        _, widths = self._widths(p["gaps"])
        a1, bk = self.levels[0], 1 - self.levels[-1]
        mid = (widths * (torch.log(p["gaps"]) - torch.log(widths))).sum(-1)
        left = a1 * (1 + torch.log(p["left_scale"]) - math.log(a1))
        right = bk * (1 + torch.log(p["right_scale"]) - math.log(bk))
        return left + mid + right

    def _piece_excess(self, p: Params, k: Tensor, upper: bool) -> Tensor:
        """Return ``E[(Y - k)+]`` (``upper``) or ``E[(k - Y)+]`` piece by piece.

        A piece of mass ``w`` over ``[o_i, o_i + g_i]`` adds ``w ((o_i - r)+ +
        g_i (1 - t)^2 / 2)`` above ``r = k - loc``, ``t`` the share of the piece below
        ``r``; the right tail adds ``b ((o_K - r)+ + s_r e^(-(r - o_K)+ / s_r))`` and the
        left one ``a s_l E((o_1 - r)+ / s_l)`` with ``E(x) = e^-x - 1 + x``. The deficit is
        the mirror. Every term is non-negative.
        """
        gaps, s_l, s_r = p["gaps"], p["left_scale"], p["right_scale"]
        offsets = self._offsets(gaps)
        _, widths = self._widths(gaps)
        a1, bk = self.levels[0], 1 - self.levels[-1]
        r = k - p["loc"]
        t = ((r[..., None] - offsets[..., :-1]) / gaps).clamp(0, 1)
        lo, hi = offsets[..., 0], offsets[..., -1]
        if upper:
            mid = (offsets[..., :-1] - r[..., None]).clamp(min=0) + gaps * (1 - t) ** 2 / 2
            right = bk * ((hi - r).clamp(min=0) + s_r * torch.exp(-(r - hi).clamp(min=0) / s_r))
            left = a1 * s_l * expm1_plus((lo - r).clamp(min=0) / s_l)
        else:
            mid = (r[..., None] - offsets[..., 1:]).clamp(min=0) + gaps * t * t / 2
            left = a1 * ((r - lo).clamp(min=0) + s_l * torch.exp(-(lo - r).clamp(min=0) / s_l))
            right = bk * s_r * expm1_plus((r - hi).clamp(min=0) / s_r)
        return left + (widths * mid).sum(-1) + right

    def _expected_excess(self, p: Params, k: Tensor) -> Tensor:
        return self._piece_excess(p, k, upper=True)

    def _expected_deficit(self, p: Params, k: Tensor) -> Tensor:
        return self._piece_excess(p, k, upper=False)

    def _tail_means(self, p: Params, levels: list[float], upper: bool) -> Tensor:
        # Rockafellar and Uryasev at the closed-form quantile, the gaps on the last axis.
        q = self._quantiles(p, levels)
        expand = {n: v[..., None] for n, v in p.items() if n != "gaps"}
        expand["gaps"] = p["gaps"][..., None, :]
        inv = [1 / (1 - lv) if upper else 1 / lv for lv in levels]
        mass = torch.tensor(inv, dtype=q.dtype, device=q.device)
        if upper:
            return q + self._piece_excess(expand, q, upper=True) * mass
        return q - self._piece_excess(expand, q, upper=False) * mass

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
        gaps = p["gaps"]
        offsets = self._offsets(gaps)
        lower, widths = self._widths(gaps)
        a1, bk = self.levels[0], 1 - self.levels[-1]
        # Q(u) without a branch: every piece adds its clamped share, a tail its logarithm.
        t = ((noise[..., None] - lower) / widths).clamp(0, 1)
        left = p["left_scale"] * torch.log(noise.clamp(max=a1) / a1)
        right = p["right_scale"] * torch.log((1 - noise).clamp(max=bk) / bk)
        return p["loc"] + offsets[..., 0] + (gaps * t).sum(-1) + left - right
