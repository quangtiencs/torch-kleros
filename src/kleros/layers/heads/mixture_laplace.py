"""Mixture of Laplace distributions per element."""

from collections.abc import Sequence

import torch
from torch import Tensor

from kleros._typing import Params
from kleros.layers.heads._location_scale import _LocationScaleHead
from kleros.layers.heads._mixture import _MixtureHead
from kleros.layers.heads.laplace import IndependentLaplace

__all__ = ["IndependentMixtureLaplace"]

# psi(u) = (1 - exp(-u)) / u: the series below the switch, where the quotient's gradient
# cancels; its truncation is below 0.1^13 / 14! = 1e-24.
_PSI_SWITCH = 0.1
_PSI_TERMS = 12


def _one_minus_exp(x: Tensor) -> Tensor:
    """Return ``1 - exp(-x)`` for ``x >= 0`` with the gradient ``exp(-x)`` everywhere.

    ``-expm1(-x)`` below 1 and ``1 - exp(-x)`` above: torch differentiates ``expm1`` as
    ``expm1(x) + 1``, which is 0 once ``expm1(-x)`` rounds to -1.
    """
    small = x < 1
    xs = torch.where(small, x, torch.zeros_like(x))
    xl = torch.where(small, torch.ones_like(x), x)
    return torch.where(small, -torch.expm1(-xs), 1 - torch.exp(-xl))


def _psi(u: Tensor) -> Tensor:
    """Return ``(1 - exp(-u)) / u`` for ``u >= 0``: 1 at 0, decreasing, ``~1/u`` beyond."""
    small = u < _PSI_SWITCH
    us = torch.where(small, u, torch.zeros_like(u))
    ul = torch.where(small, torch.ones_like(u), u)
    # 1 - u/2 (1 - u/3 (1 - u/4 (...))): Horner in the ratio of successive coefficients.
    series = torch.ones_like(u)
    for k in range(_PSI_TERMS, 0, -1):
        series = 1 - us / (k + 1) * series
    return torch.where(small, series, _one_minus_exp(ul) / ul)


def _pair_excess(a: Tensor, b1: Tensor, b2: Tensor) -> tuple[Tensor, Tensor]:
    """Return ``E|X_1 - X_2| - a`` of two Laplace components, and its correction term.

    ``a = |loc_1 - loc_2|``, ``b1 >= b2`` the scales, ``r = b2 / b1``,
    ``u = a (b1 - b2) / (b1 b2)``. The excess is ``b1 exp(-a/b1) + c`` with the
    correction ``c = exp(-a/b1) r^2 (b1 + a psi(u)) / (1 + r)``: non-negative terms and
    no division by ``b1 - b2``; at ``b1 = b2 = b`` the excess is ``exp(-a/b)(3b + a)/2``.
    """
    r = b2 / b1
    u = (a / b2) * ((b1 - b2) / b1)
    decay = torch.exp(-a / b1)
    correction = decay * r * r * (b1 + a * _psi(u)) / (1 + r)
    return b1 * decay + correction, correction


def _far_target(
    y: Tensor, mean: Tensor, gini: Tensor, plus2: Tensor, minus2: Tensor, grouped: Tensor
) -> Tensor:
    """Return the score with ``y`` outside the weighted sums for a target beyond the mixture.

    ``E|X - y| = (y - E X) + 2 E(X - y)_+``, so ``CRPS = (y - mean) - gini / 2 +
    2 E(X - y)_+`` (``plus2``), and its mirror below (``minus2``); ``gini`` is
    ``E|X - X'|``. In the pair sum the gradient in the logits is a difference of terms of
    the size of ``|y - loc|``. Taken where ``|y - mean|`` exceeds ``gini`` (the score is
    then above ``|y - mean| / 2``) and ``(|y| + |mean|) / 8`` (the rounding of
    ``y - mean`` stays below 16 eps of the score); ``grouped`` elsewhere.
    """
    above = (y - mean) - 0.5 * gini + plus2
    below = (mean - y) - 0.5 * gini + minus2
    gap = torch.maximum(gini, (y.abs() + mean.abs()) / 8)
    return torch.where(y - mean > gap, above, torch.where(mean - y > gap, below, grouped))


def _pairs(k: int, device: torch.device) -> tuple[Tensor, Tensor]:
    """Return the indices ``i <= j`` of the ``K (K + 1) / 2`` component pairs."""
    index = torch.triu_indices(k, k, device=device)
    return index[0], index[1]


class IndependentMixtureLaplace(_MixtureHead):
    r"""Mixture of Laplace distributions, one mixture per target element.

    Maps the network output to the weights, locations and scales of ``K`` Laplace
    components for every element of the target. Its components have exponential tails,
    so it fits multimodal targets whose modes carry outliers.

    Read more in the :ref:`User Guide <heads-mixture-normal>`.

    Parameters
    ----------
    num_components : int
        Number of components ``K >= 1``.
    event_shape : int or tuple of int, default=()
        Shape of one target. ``()`` means one scalar target per sample.
    target_loc, target_scale : float or Tensor of shape event_shape, default=None
        Standardisation statistics. ``None`` means 0 and 1. See
        :meth:`~kleros.layers.DistributionHead.estimate_target_stats_`.
    min_positive : float, default=1e-6
        Floor of ``scale``, relative to ``target_scale``.
    bisection_steps : int, default=30
        Bisection iterations of the quantiles, unrolled in exported graphs.

    Attributes
    ----------
    num_components : int
        Number of components.
    bisection_steps : int
        Bisection iterations of the quantiles.
    input_size : int
        Number of raw features the head expects, ``3 * K * prod(event_shape)``.

    Raises
    ------
    ValueError
        If ``num_components < 1``, ``bisection_steps < 1``, or another argument
        is invalid.

    See Also
    --------
    IndependentMixtureNormal : Normal components.
    IndependentLaplace : One component; closed-form quantiles.

    Notes
    -----
    The density of one element is

    .. math::

        p(y) = \sum_{k=1}^{K} \pi_k \, f(y \mid \mu_k, \sigma_k),
        \qquad \pi = \operatorname{softmax}(\text{logits})

    with :math:`f` the Laplace density of :class:`IndependentLaplace`, ``logits``
    (``"logits_softmax"``, no role), ``loc`` :math:`\mu_k` (``"real"``, role
    ``"location"``) and ``scale`` :math:`\sigma_k` (``"positive"``, role ``"scale"``),
    each of shape ``(*event_shape, K)``. It is a mixture per element, not over the whole
    target vector. The mean is :math:`\sum_k \pi_k \mu_k`; each component has variance
    :math:`2 \sigma_k^2`. The standard deviation uses the centred form
    :math:`\sqrt{\sum_k \pi_k (s_k^2 + (m_k - \text{mean})^2)}` with the component means
    :math:`m_k` and standard deviations :math:`s_k`.

    Quantiles bisect the ONNX-safe cdf for ``bisection_steps`` steps between the exact
    bracket ``min_k`` and ``max_k`` of the component quantiles; they meet the "erf" tier
    :math:`|F(Q(q)) - q| \le 10^{-5}`. Every step adds one cdf evaluation to an exported
    graph. In float64, two safeguarded Newton steps follow the bisection, which brings
    the level error from up to 3e-5 (components far apart) to about 1e-12; float32 is at
    its rounding after the bisection and skips them. ``rsample`` does not exist, because
    the component choice is discrete.

    :meth:`~kleros.layers.DistributionHead.crps` has a closed form: the sum
    :math:`\sum_i \pi_i \mathrm{E}|X_i - y| - \frac12 \sum_{i,j} \pi_i \pi_j
    \mathrm{E}|X_i - X_j|` [1]_ grouped by pairs of components,

    .. math::

        \mathrm{CRPS} = \frac12 \sum_{i, j} \pi_i \pi_j B_{ij}, \qquad
        B_{ij} = 2 \, \mathrm{E}[(\min(X_i, X_j) - y)_+ + (y - \max(X_i, X_j))_+]
               \ge 0.

    With the component of larger scale numbered 1, :math:`a = |\mu_1 - \mu_2|`,
    :math:`d_k = |y - \mu_k|`, :math:`r = \sigma_2 / \sigma_1` and
    :math:`\psi(u) = (1 - e^{-u}) / u`,

    .. math::

        B_{ij} = 2 \max(0, \min(\mu_1, \mu_2) - y, y - \max(\mu_1, \mu_2))
            + \sigma_2 e^{-d_2 / \sigma_2}
            + \sigma_1 (e^{-d_1 / \sigma_1} - e^{-a / \sigma_1})
            - e^{-a / \sigma_1} \frac{r^2}{1 + r}
              \Bigl(\sigma_1 + a \, \psi\Bigl(\frac{a (\sigma_1 - \sigma_2)}
              {\sigma_1 \sigma_2}\Bigr)\Bigr),

    which has no term of the size of the locations and no division by
    :math:`\sigma_1 - \sigma_2`. For a target beyond the mixture the score is
    written with ``y`` outside the weighted sums, which keeps the gradient in
    ``logits`` accurate. In float32 its error is below 1e-6 of the score (or of
    1e-3 of the smallest scale, where the score is smaller), with components that
    coincide to 1e-6 of a scale, scales in a ratio of 1e6, locations at 250000 and
    targets up to 1000 scales away; the ungrouped sum loses up to 3e-3 there. The
    cost is :math:`K (K + 1) / 2` pair terms, about 10 times the NLL at ``K = 3``.
    :class:`~kleros.losses.CRPSLoss` trains the head with it, as an alternative to
    the likelihood; the gradient of the score in ``y`` is bounded by 1.

    :meth:`~kleros.layers.DistributionHead.expected_excess` is the weighted sum of the
    components' own closed forms, non-negative terms. ``upper_cvar`` and ``lower_cvar``
    apply Rockafellar and Uryasev at the bisected quantile: an error of the quantile
    enters to second order.

    References
    ----------
    .. [1] Grimit, E. P., Gneiting, T., Berrocal, V. J. and Johnson, N. A. (2006). The
       continuous ranked probability score for circular variables and its application
       to mesoscale forecast ensemble verification. Quarterly Journal of the Royal
       Meteorological Society, 132(621C), 2925-2942. :doi:`10.1256/qj.05.235`

    Examples
    --------
    >>> import torch
    >>> import kleros
    >>> head = kleros.layers.IndependentMixtureLaplace(num_components=3, event_shape=1)
    >>> head.input_size
    9
    >>> # raw is unconstrained; the head applies each constraint, e.g. scale > 0
    >>> params = head(torch.zeros(4, head.input_size))
    >>> head.quantiles(params, (0.1, 0.9)).shape
    torch.Size([4, 1, 2])
    """

    has_crps = True

    def __init__(
        self,
        *,
        num_components: int,
        event_shape: int | Sequence[int] = (),
        target_loc: float | Tensor | None = None,
        target_scale: float | Tensor | None = None,
        min_positive: float = 1e-6,
        bisection_steps: int = 30,
    ) -> None:
        super().__init__(
            num_components=num_components,
            event_shape=event_shape,
            target_loc=target_loc,
            target_scale=target_scale,
            min_positive=min_positive,
            bisection_steps=bisection_steps,
        )

    def _make_component(self) -> tuple[_LocationScaleHead, _LocationScaleHead]:
        laplace = IndependentLaplace()
        return laplace, laplace

    def _crps(self, p: Params, y: Tensor) -> Tensor:
        # CRPS = 1/2 sum_ij w_i w_j B_ij, B_ij = E|X_i - y| + E|X_j - y| - E|X_i - X_j|
        # = 2 E[(min(X_i, X_j) - y)_+ + (y - max(X_i, X_j))_+] >= 0, summed over i <= j
        # (B is symmetric). With 1 the component of the larger scale, g_k = b_k
        # exp(-d_k / b_k), d_k = |y - loc_k|, a = |loc_1 - loc_2|:
        # B = 2 max(0, min(loc) - y, y - max(loc)) + g_2 + b_1 (exp(-d_1/b_1) - exp(-a/b_1))
        #     - correction of _pair_excess. No term of the size of the locations is left.
        w = torch.softmax(p["logits"], -1)
        loc, scale = p["loc"], p["scale"]
        i, j = _pairs(loc.shape[-1], loc.device)
        li, lj, bi, bj = loc[..., i], loc[..., j], scale[..., i], scale[..., j]
        ww = w[..., i] * w[..., j] * torch.where(i == j, 1.0, 2.0).to(w.dtype)
        yy = y[..., None]
        # Kinks (y at a location, equal locations): every piece takes the mean of its
        # one-sided derivatives (abs, and maximum, which splits ties evenly), so that
        # their sum is the derivative of the smooth B_ij.
        inner = torch.maximum(torch.minimum(li, lj) - yy, yy - torch.maximum(li, lj))
        outside = torch.maximum(inner, torch.zeros_like(inner))
        d = (yy - loc).abs()
        di, dj = d[..., i], d[..., j]
        first = bi >= bj
        b1, b2 = torch.where(first, bi, bj), torch.where(first, bj, bi)
        d1, d2 = torch.where(first, di, dj), torch.where(first, dj, di)
        l1, l2 = torch.where(first, li, lj), torch.where(first, lj, li)
        a = (li - lj).abs()
        excess, correction = _pair_excess(a, b1, b2)
        # a - d1 lies in [-d2, d2]. With y and l2 strictly on one side of l1 it is
        # sign(l1 - l2) (y - l2): one rounding, not a difference of two distances.
        same = (l1 - l2) * (l1 - yy) > 0
        a_minus_d1 = torch.where(same, torch.sign(l1 - l2) * (yy - l2), a - d1)
        t = a_minus_d1 / b1
        close = t.abs() < 1
        decay = torch.exp(-a / b1)
        gap1 = torch.where(
            close,
            decay * torch.expm1(torch.where(close, t, torch.zeros_like(t))),
            torch.exp(-d1 / b1) - decay,
        )
        pair = 2 * outside + b2 * torch.exp(-d2 / b2) + b1 * gap1 - correction
        grouped = 0.5 * (ww * pair).sum(-1)
        gini = (ww * (a + excess)).sum(-1)
        g = scale * torch.exp(-d / scale)
        # 2 E(X - y)_+ = E|X - y| - (y - loc) and its mirror; abs at y = loc, not relu.
        plus2 = (w * (d + g - (yy - loc))).sum(-1)
        minus2 = (w * (d + g + (yy - loc))).sum(-1)
        score = _far_target(y, (w * loc).sum(-1), gini, plus2, minus2, grouped)
        # Non-negative; rounding may leave it a few ulp below 0.
        return score.clamp(min=0)
