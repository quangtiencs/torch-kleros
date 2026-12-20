"""Mixture of log-normal distributions per element."""

import math
from collections.abc import Callable, Sequence

import torch
from torch import Tensor

from kleros import _math
from kleros._typing import Params
from kleros.layers.heads import _bounds
from kleros.layers.heads._location_scale import _LocationScaleHead
from kleros.layers.heads._mixture import _MixtureHead
from kleros.layers.heads.lognormal import IndependentLogNormal
from kleros.layers.heads.mixture_laplace import _far_target, _one_minus_exp, _pairs
from kleros.layers.heads.normal import IndependentNormal

__all__ = ["IndependentMixtureLogNormal"]

# Components with a scale below it are narrow (the switch of IndependentLogNormal).
_NARROW = 1.0
# A pair of a narrow component i and a wide one takes the mixed form while
# log M_i - log y is below it, the wide form above.
_MIX_SWITCH = 0.5
# Normal masses over a width below _QUAD_WIDTH: 5-point Gauss-Legendre around the
# midpoint, in pieces (5 in float64, 3 in float32). Measured on centres in [-3, 0] and
# widths 0.5 to 2: 4.9e-14 and 5.0e-7, where an ndtr difference has 1.8e-6 in float32.
_QUAD_WIDTH = 2.0
_PIECES = {torch.float64: 5, torch.float32: 3}


def _around(f: Callable[[Tensor], Tensor], mid: Tensor, half: Tensor) -> Tensor:
    """Return the integral of ``f`` over ``[mid - half, mid + half]``, in pieces."""
    pieces = _PIECES.get(mid.dtype, 5)
    total = torch.zeros_like(mid)
    for k in range(pieces):
        offset = (2 * k + 1 - pieces) / pieces
        total = total + _bounds.integrate_around(f, mid + half * offset, half / pieces)
    return total


def _pair_abs(lm_i: Tensor, lm_j: Tensor, diff: Tensor, tau: Tensor) -> Tensor:
    """Return ``E|X_i - X_j|`` of two independent log-normal variables.

    ``lm``: the logs of the means, ``loc + scale^2 / 2``; ``diff = lm_i - lm_j``, formed
    from differences; ``tau``: the standard deviation of ``log X_i - log X_j``. With
    ``D = |diff|``, ``M_a = exp(max lm)``, ``M_b = exp(min lm)``:
    ``2 M_b P(|Z + D/tau| < tau/2) + M_a (1 - exp(-D)) erf((tau/2 + D/tau) / sqrt 2)``,
    both terms non-negative. A point ``y`` is a component of scale 0.
    """
    d = diff.abs()
    c = -d / tau
    h = 0.5 * tau
    narrow = tau < _QUAD_WIDTH
    hn = torch.where(narrow, h, torch.zeros_like(h))
    hw = torch.where(narrow, torch.ones_like(h), h)
    prob = torch.where(narrow, _around(_bounds.pdf, c, hn), _bounds.mass(c - hw, c + hw))
    # erf((tau/2 + D/tau) / sqrt 2) >= erf(tau / (2 sqrt 2)); where it is small, the term
    # is far below the first, so torch.erf's absolute error is harmless.
    return 2 * torch.exp(torch.minimum(lm_i, lm_j)) * prob + torch.exp(
        torch.maximum(lm_i, lm_j)
    ) * _one_minus_exp(d) * torch.erf((h + d / tau) / _math.SQRT_2)


def _signed_mass(a: Tensor, delta: Tensor) -> Tensor:
    """Return ``Phi(a + delta) - Phi(a)`` for an interval of known signed width ``delta``."""
    narrow = delta.abs() < _QUAD_WIDTH
    dn = torch.where(narrow, delta, torch.zeros_like(delta))
    quad = _around(_bounds.pdf, a + dn / 2, dn / 2)
    b = a + delta
    upper = torch.minimum(a, b) > 0
    ndtr = _math.ndtr
    wide = torch.where(upper, ndtr(-a) - ndtr(-b), ndtr(b) - ndtr(a))
    return torch.where(narrow, quad, wide)


def _tilted_mass(log_m: Tensor, a: Tensor, delta: Tensor) -> Tensor:
    """Return ``exp(log_m) (Phi(a + delta) - Phi(a))``, without forming ``exp(log_m)``."""
    narrow = delta.abs() < _QUAD_WIDTH
    dn = torch.where(narrow, delta, torch.zeros_like(delta))

    def density(x: Tensor) -> Tensor:
        return torch.exp(log_m + _math.normal_log_pdf(x))

    quad = _around(density, a + dn / 2, dn / 2)
    dw = torch.where(narrow, torch.ones_like(delta), delta)
    lo, hi = torch.minimum(a, a + dw), torch.maximum(a, a + dw)
    wide = torch.sign(dw) * torch.exp(log_m + _bounds.log_mass(lo, hi))
    return torch.where(narrow, quad, wide)


class IndependentMixtureLogNormal(_MixtureHead):
    r"""Mixture of log-normal distributions, one mixture per target element.

    Maps the network output to the weights, locations and scales of ``K`` log-normal
    components for every element of the target. It suits positive targets with several
    regimes, such as transaction amounts that cluster around a few typical sizes.

    Read more in the :ref:`User Guide <heads-mixture-normal>`.

    Parameters
    ----------
    num_components : int
        Number of components ``K >= 1``.
    event_shape : int or tuple of int, default=()
        Shape of one target. ``()`` means one scalar target per sample.
    target_loc, target_scale : float or Tensor of shape event_shape, default=None
        Standardisation statistics of ``log y``. ``None`` means 0 and 1. See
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
    IndependentLogNormal : One component; closed-form quantiles.

    Notes
    -----
    The density of one element is

    .. math::

        p(y) = \sum_{k=1}^{K} \pi_k \, f(y \mid \mu_k, \sigma_k),
        \qquad \pi = \operatorname{softmax}(\text{logits})

    with :math:`f` the log-normal density of :class:`IndependentLogNormal`, ``logits``
    (``"logits_softmax"``, no role), ``loc`` :math:`\mu_k` (``"real"``, role
    ``"location"``) and ``scale`` :math:`\sigma_k` (``"positive"``, role ``"scale"``),
    each of shape ``(*event_shape, K)``. It is a mixture per element, not over the whole
    target vector. The support is :math:`y > 0`, and ``loc`` and ``scale`` describe
    ``log y``: the head applies the log itself, includes its Jacobian in the NLL and
    estimates its statistics on ``log y``. Each component has mean :math:`\exp(\mu_k +
    \sigma_k^2 / 2)`. The standard deviation uses the centred form :math:`\sqrt{\sum_k
    \pi_k (s_k^2 + (m_k - \text{mean})^2)}` with the component means :math:`m_k` and
    standard deviations :math:`s_k`.

    Quantiles bisect the ONNX-safe cdf for ``bisection_steps`` steps between the exact
    bracket ``min_k`` and ``max_k`` of the component quantiles; they meet the "erf" tier
    :math:`|F(Q(q)) - q| \le 10^{-5}`. Out-of-support targets (``y <= 0``) have
    ``log_prob = -inf``. Every step adds one cdf evaluation to an exported graph. In
    float64, two safeguarded Newton steps follow the bisection, which brings the level
    error from up to 3e-5 (components far apart) to about 1e-12; float32 is at its
    rounding after the bisection and skips them. ``rsample`` does not exist, because the
    component choice is discrete.

    :meth:`~kleros.layers.DistributionHead.crps` has a closed form, a sum over the
    pairs of components :math:`\frac12 \sum_{i,j} \pi_i \pi_j B_{ij}` with
    :math:`B_{ij} = \mathrm{E}|X_i - y| + \mathrm{E}|X_j - y| - \mathrm{E}|X_i - X_j|
    \ge 0` [1]_. For two independent log-normal variables with means :math:`M`,
    :math:`\tau = (\sigma_i^2 + \sigma_j^2)^{1/2}` and
    :math:`D = |\log M_i - \log M_j|`,

    .. math::

        \mathrm{E}|X_i - X_j| = 2 \min(M_i, M_j) \, P(|Z + D / \tau| < \tau / 2)
            + \max(M_i, M_j) (1 - e^{-D})
              \operatorname{erf}\Bigl(\frac{\tau / 2 + D / \tau}{\sqrt 2}\Bigr)

    with :math:`Z` standard normal; a target is a component of scale 0. Each pair
    takes the form that is centred for its scales: both scales below 1, the sum
    above; both at least 1, :math:`2 (y - m_i - m_j + m_{ij})` with
    :math:`m_i = \mathrm{E} \min(X_i, y)` and :math:`m_{ij} = \mathrm{E}
    \min(X_i, X_j)`, formed in log space with the weights, so that a wide component
    of negligible weight whose mean exceeds the float range leaves the score finite;
    one of each, while the narrow component's mean is less than :math:`e^{1/2}` times
    ``y``, a form whose differences of normal cdfs span widths formed from differences
    of the distribution parameters, and the form of two wide components beyond. A
    normal mass over a width below 2 is a Gauss-Legendre quadrature around its
    midpoint. For a target beyond the mixture
    the score is written with ``y`` outside the weighted sums. In float32 its error
    is below 3e-6 of the score with scales from 1e-6 to 3, coinciding components
    and targets at or near 0, and 1.2e-5 for scores above :math:`e^{30}`. Where
    float32 does not resolve a narrow component against ``log y`` (a scale of 1e-4
    at log-locations near 9), the score loses digits as ``log_prob`` does (4e-3,
    against 1.5e-2). The gradients in ``loc`` and ``scale`` of wide components carry
    the float32 accuracy of ``log_ndtr``, about 1e-4. The cost is
    :math:`K (K + 1) / 2` pair terms, about 75 times the NLL at ``K = 3``.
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
    >>> head = kleros.layers.IndependentMixtureLogNormal(num_components=3, event_shape=1)
    >>> head.input_size
    9
    >>> # raw is unconstrained; the head applies each constraint, e.g. scale > 0
    >>> params = head(torch.zeros(4, head.input_size))
    >>> head.quantiles(params, (0.1, 0.9)).shape
    torch.Size([4, 1, 2])
    """

    _log_target = True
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
        return IndependentNormal(), IndependentLogNormal()

    def _to_support(self, y: Tensor) -> Tensor:
        # A positive support: draws that round to 0 or overflow stay inside.
        return _math.clamp_positive(y)

    def _crps(self, p: Params, y: Tensor) -> Tensor:
        # CRPS = 1/2 sum_ij w_i w_j B_ij, B_ij = E|X_i - y| + E|X_j - y| - E|X_i - X_j|
        # >= 0, summed over i <= j (B is symmetric). Each pair takes the form centred for
        # its scales: narrow (both below _NARROW) that sum; wide 2 (y - m_i - m_j + m_ij),
        # m_k = E min(X_k, y), m_ij = E min(X_i, X_j), products in log space; mixed (i
        # narrow, j wide) E|X_i - y| + (y - M_i) erf(w_j / sqrt 2)
        # + 2 M_i (Phi(w_j) - Phi(v_i)) + 2 M_j (Phi(v_i - tau) - Phi(w_j - s_j)), both
        # masses over widths formed from differences of the distribution parameters.
        # A wide component's mean may exceed the float range while the score does not
        # (M erfc(s / 2) is far below M): the wide form, the only one that it enters, is
        # formed in log space with the weights inside the exponentials, and the forms
        # that it does not enter see a log-mean of 0 in its place (finite gradients).
        log_ndtr = _math.log_ndtr
        w = torch.softmax(p["logits"], -1)
        log_w = torch.log_softmax(p["logits"], -1)
        loc, scale = p["loc"], p["scale"]
        i, j = _pairs(loc.shape[-1], loc.device)
        twice = torch.where(i == j, 1.0, 2.0).to(w.dtype)
        ww = w[..., i] * w[..., j] * twice
        log_ww = log_w[..., i] + log_w[..., j] + torch.log(twice)
        positive = y > 0
        y_safe = torch.where(positive, y, torch.ones_like(y))[..., None]
        log_y = torch.log(y_safe)
        yy = y[..., None]
        lm = loc + 0.5 * scale * scale
        # A sum of a few terms of the size of the mean stays finite below this log-mean.
        fits = lm < math.log(torch.finfo(lm.dtype).max) - 4
        lm_safe = torch.where(fits | (scale < _NARROW), lm, torch.zeros_like(lm))
        # One component: E|X - y| (y a component of scale 0); M - y for y <= 0.
        inside = _pair_abs(lm_safe, log_y, (loc - log_y) + 0.5 * scale * scale, scale)
        e_y = torch.where(positive[..., None], inside, torch.exp(lm_safe) - yy)
        # E min(X, y) = y Phi(-w) + M Phi(w - s).
        wz = (log_y - loc) / scale
        m_y = torch.exp(log_y + log_ndtr(-wz)) + torch.exp(lm + log_ndtr(wz - scale))
        li, lj, si, sj = loc[..., i], loc[..., j], scale[..., i], scale[..., j]
        lmi, lmj = lm[..., i], lm[..., j]
        safe_i, safe_j = lm_safe[..., i], lm_safe[..., j]
        tau = torch.hypot(si, sj)
        diff = (li - lj) + 0.5 * (si - sj) * (si + sj)
        e_pair = _pair_abs(safe_i, safe_j, diff, tau)
        b_abs = ww * (e_y[..., i] + e_y[..., j] - e_pair)
        # w_i w_j E min(X_i, X_j) = w_i w_j (M_i Phi(-v_i) + M_j Phi(-v_j)),
        # v = +-diff / tau + tau / 2.
        m_pair = torch.exp(log_ww + lmi + log_ndtr(-(diff / tau + tau / 2))) + torch.exp(
            log_ww + lmj + log_ndtr(-(-diff / tau + tau / 2))
        )
        b_min = 2 * (ww * (yy - m_y[..., i] - m_y[..., j]) + m_pair)
        # Mixed: n the narrow component, v the wide one, of a pair with one of each.
        ni, nj = si < _NARROW, sj < _NARROW
        mixed = ni ^ nj
        ln, sn = torch.where(ni, li, lj), torch.where(ni, si, sj)
        lmn = torch.where(ni, safe_i, safe_j)
        lv, sv = torch.where(ni, lj, li), torch.where(ni, sj, si)
        lmv = torch.where(mixed, torch.where(ni, lmj, lmi), torch.zeros_like(lmi))
        e_n = torch.where(ni, e_y[..., i], e_y[..., j])
        diff_nv = torch.where(ni, diff, -diff)
        wv = (log_y - lv) / sv
        vn = diff_nv / tau + tau / 2
        # Phi(w_v) - Phi(v_n) over delta1, Phi(v_n - tau) - Phi(w_v - s_v) over delta2,
        # with tau - s_v = s_n^2 / (tau + s_v).
        delta1 = (log_y - ln) / sv + sn * sn * ((ln - lv) / (tau + sv) - sv) / (sv * tau)
        delta2 = -delta1 - sn * sn / (tau + sv)
        t = lmn - log_y
        close = t.abs() < 1
        y_minus_m = torch.where(
            close,
            -y_safe * torch.expm1(torch.where(close, t, torch.zeros_like(t))),
            y_safe - torch.exp(lmn),
        )
        b_mix = ww * (
            e_n
            + y_minus_m * torch.erf(wv / _math.SQRT_2)
            + 2 * torch.exp(lmn) * _signed_mass(vn, delta1)
            + 2 * _tilted_mass(lmv, wv - sv, delta2)
        )
        # The mixed form has terms of the size of M_n: centred while the narrow component
        # is not far above y; beyond, the wide form's terms are of the size of y and M_v.
        b_mix = torch.where(t < _MIX_SWITCH, b_mix, b_min)
        pair = torch.where(ni & nj, b_abs, torch.where(~ni & ~nj, b_min, b_mix))
        pair = torch.where(positive[..., None], pair, 2 * (m_pair - ww * yy))
        grouped = 0.5 * pair.sum(-1)
        gini = (ww * e_pair).sum(-1)
        # 2 E(X - y)_+ = 2 (M Phi(s - w) - y Phi(-w)) and 2 E(y - X)_+ = 2 (y Phi(w)
        # - M Phi(w - s)); for y <= 0, 2 (M - y) and 0.
        plus2 = 2 * (torch.exp(lm_safe + log_ndtr(scale - wz)) - torch.exp(log_y + log_ndtr(-wz)))
        plus2 = torch.where(positive[..., None], plus2, 2 * (torch.exp(lm_safe) - yy))
        minus2 = 2 * (torch.exp(log_y + log_ndtr(wz)) - torch.exp(lm_safe + log_ndtr(wz - scale)))
        minus2 = torch.where(positive[..., None], minus2, torch.zeros_like(minus2))
        mean = (w * torch.exp(lm_safe)).sum(-1)
        far = _far_target(y, mean, gini, (w * plus2).sum(-1), (w * minus2).sum(-1), grouped)
        # The form for far targets needs the mean: only where every mean fits.
        score = torch.where(fits.all(-1), far, grouped)
        # Non-negative; rounding may leave it a few ulp below 0.
        return score.clamp(min=0)

    def _crps_unit(self, dtype: torch.dtype, device: torch.device) -> Tensor | None:
        # The statistics describe log y: to first order y has the standard deviation
        # exp(target_loc) target_scale, its geometric mean times the spread of log y.
        loc, scale = self._buffers_in(dtype, device)
        return torch.exp(loc) * scale
