"""Truncated normal distribution head."""

import math
from collections.abc import Callable, Sequence

import torch
from torch import Tensor

from kleros import _math
from kleros._typing import Noise, Params
from kleros.layers.heads import _bounds
from kleros.layers.heads._base import DistributionHead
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


# CRPS (design 0026). The interval in standard units is split into pieces that start
# at a point a >= 0 of the parent and run away from its median, where the density is
# phi(a) h(s), h(s) = exp(-s (a + s / 2)). Per piece, closed forms in the Mills ratio
# M(x) = Phi(-x) / phi(x) through T1(x) = 1 / M(x) - x, divided by M(a) so that nothing
# underflows far in a tail, where q = L (c + L / 2) >= _CRPS_Q_SWITCH; Gauss-Legendre
# quadrature below, where the closed forms cancel (W loses at most a factor 1.9 at q = 3).
_CRPS_Q_SWITCH = 3.0
_SQRT2 = math.sqrt(2.0)
_SQRT_HALF_PI = math.sqrt(math.pi / 2)
_INV_M0 = math.sqrt(2 / math.pi)  # 1 / M(0) = T1(0)
# T1 from the continued fraction from _T1_CF_FROM on (float32, float64), with these terms.
_T1_CF_FROM = (3.0, 4.0)
_T1_CF_TERMS = (20, 40)
# Chebyshev coefficients of T1 on [0, 3] (degree 10, interpolated at 64 nodes from
# math.erfc), for float32, where 1 / M - x from erfcx loses up to 1.5e-6 near x = 1.8.
_T1_CHEBYSHEV = (
    0.4885659702067292,
    -0.24899371358354064,
    0.05091581945379469,
    -0.008339245473924959,
    0.0010190991404158442,
    -6.37498441329182e-05,
    -8.600161855354762e-06,
    3.6883344859835856e-06,
    -6.826488601738649e-07,
    7.000527891358282e-08,
    1.3270361682638158e-09,
)
_GL_NODES = (0.0, -0.5384693101056831, 0.5384693101056831, -0.9061798459386640, 0.9061798459386640)
_GL_WEIGHTS = (
    0.5688888888888889,
    0.4786286704993665,
    0.4786286704993665,
    0.2369268850561891,
    0.2369268850561891,
)


def _gl_rule(panels: int) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Return the nodes and weights of composite 5-point Gauss-Legendre on ``[0, 1]``."""
    nodes, weights = [], []
    for k in range(panels):
        mid, half = (2 * k + 1) / (2 * panels), 1 / (2 * panels)
        for x, wt in zip(_GL_NODES, _GL_WEIGHTS, strict=True):
            nodes.append(mid + half * x)
            weights.append(half * wt)
    return tuple(nodes), tuple(weights)


# Panels: 2 in float32, 8 in float64. The log-derivative of an integrand times its
# interval is at most 2 _CRPS_Q_SWITCH = 6.
_GL_RULES = (_gl_rule(2), _gl_rule(8))


def _gl(f: Callable[[Tensor], Tensor], length: Tensor) -> Tensor:
    """Return ``int_0^length f(s) ds`` by composite Gauss-Legendre quadrature.

    ``f`` receives the nodes as a tensor of shape ``(*length.shape, K)``.
    """
    nodes, weights = _GL_RULES[int(length.dtype == torch.float64)]
    x = torch.tensor(nodes, dtype=length.dtype, device=length.device)
    wt = torch.tensor(weights, dtype=length.dtype, device=length.device)
    return length * (f(length[..., None] * x) * wt).sum(-1)


def _clenshaw(t: Tensor, coeffs: tuple[float, ...]) -> Tensor:
    """Evaluate the Chebyshev series ``sum_k coeffs[k] T_k(t)`` by Clenshaw's recurrence."""
    b1 = torch.zeros_like(t)
    b2 = torch.zeros_like(t)
    for c in reversed(coeffs[1:]):
        b1, b2 = 2 * t * b1 - b2 + c, b1
    return t * b1 - b2 + coeffs[0]


def _mills_t1(x: Tensor) -> tuple[Tensor, Tensor]:
    """Return ``1 / M(x)`` and ``T1(x) = 1 / M(x) - x`` for ``x >= 0``.

    From 3 (float32) or 4 (float64) on, the continued fraction ``T1 = 1 / (x + 2 / (x + 3
    / (x + ...)))``, whose terms are all positive; below, ``1 / M`` from ``erfcx``
    (float64) or the Chebyshev series of ``T1`` (float32).
    """
    is64 = x.dtype == torch.float64
    xcf = _T1_CF_FROM[int(is64)]
    far = x >= xcf
    xf = torch.where(far, x, torch.full_like(x, xcf))
    t = torch.zeros_like(xf)
    for k in range(_T1_CF_TERMS[int(is64)], 1, -1):
        t = k / (xf + t)
    t1_far = 1 / (xf + t)
    xn = torch.where(far, torch.zeros_like(x), x)
    if is64:
        t1_near = 1 / (_SQRT_HALF_PI * torch.special.erfcx(xn / _SQRT2)) - xn
    else:
        t1_near = _clenshaw(xn * (2 / xcf) - 1, _T1_CHEBYSHEV)
    t1 = torch.where(far, t1_far, t1_near)
    return x + t1, t1


def _mills_many(*xs: Tensor) -> list[tuple[Tensor, Tensor]]:
    """Return :func:`_mills_t1` of several tensors of one shape, in one evaluation."""
    inv, t1 = _mills_t1(torch.stack(xs))
    return list(zip(inv.unbind(0), t1.unbind(0), strict=True))


def _ratio(c: Tensor, length: Tensor, inv_c: Tensor, inv_end: Tensor) -> Tensor:
    """Return ``r(c, L) = exp(-L (c + L / 2)) M(c + L) / M(c)``, in ``(0, 1]``."""
    return torch.exp(-length * (c + 0.5 * length)) * inv_c / inv_end


def _decay(c: Tensor) -> Callable[[Tensor], Tensor]:
    """Return ``s -> exp(-s (c + s / 2))`` for nodes ``s`` of shape ``(*c.shape, K)``."""
    cc = c[..., None]
    return lambda s: torch.exp(-s * (cc + 0.5 * s))


def _pair_infinite(x: Tensor, inv_x: Tensor, t1_x: Tensor, inv_2: Tensor, t1_2: Tensor) -> Tensor:
    """Return ``(sqrt2 M(sqrt2 x) - M(x)) / M(x)^2`` for ``x >= 0``.

    Written ``(T1(x) - T1(sqrt2 x) / sqrt2) sqrt2 M(sqrt2 x) / M(x)``, with ``inv_2``,
    ``t1_2`` the values at ``sqrt2 x``: the difference keeps at least 0.29 of its first
    term.
    """
    return (t1_x - t1_2 / _SQRT2) * _SQRT2 * inv_x / inv_2


def _pair_quadrature(a: Tensor, w: Tensor) -> Tensor:
    """Return ``W`` of a piece of width ``w`` by quadrature, not divided by ``M(a)^2``.

    ``W = int_0^{2w} exp(-p (a + p / 4)) (1 - exp(-min(p, 2w - p)^2 / 4)) dp``, from
    ``p = s + r``, ``m = r - s``: a non-negative integrand, split at ``p = w``.
    """
    ac, wc = a[..., None], w[..., None]

    def first(p: Tensor) -> Tensor:
        return torch.exp(-p * (ac + 0.25 * p)) * -torch.expm1(-0.25 * p * p)

    def second(t: Tensor) -> Tensor:
        p = wc + t
        m = wc - t
        return torch.exp(-p * (ac + 0.25 * p)) * -torch.expm1(-0.25 * m * m)

    return _gl(first, w) + _gl(second, w)


def _crps_piece(
    a: Tensor, w: Tensor, v: Tensor, u: Tensor, z: Tensor
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Return the integrals of ``h(s) = exp(-s (a + s / 2))`` over one piece ``[0, w]``.

    ``a >= 0``, ``w`` may be infinite; the target sits at ``v`` in ``[0, w]``,
    ``u = w - v`` and ``z = a + v``. Returns, divided by ``M(a)`` (``W`` by ``M(a)^2``):
    ``d = int h``, ``m = int s h``, ``n = int |s - v| h``, the pair integral
    ``W = int int_{s < r} (r - s) h(s) h(r)``, then ``n - v d`` where the integral below
    ``v`` takes its closed form, and the mask of targets where it does not.
    """
    inf_w = torch.isinf(w)
    one = torch.ones_like(w)
    zero = torch.zeros_like(w)
    ws = torch.where(inf_w, one, w)
    us = torch.where(inf_w, one, u)
    b = a + ws
    (inv_a, t1_a), (inv_z, t1_z), (inv_b, t1_b), (inv_a2, t1_a2), (inv_b2, t1_b2) = _mills_many(
        a, z, b, _SQRT2 * a, _SQRT2 * b
    )
    q_w = ws * (a + 0.5 * ws)
    q_v = v * (a + 0.5 * v)
    q_u = us * (z + 0.5 * us)
    r_w = torch.where(inf_w, zero, _ratio(a, ws, inv_a, inv_b))
    r_v = _ratio(a, v, inv_a, inv_z)
    r_u = torch.where(inf_w, zero, _ratio(z, us, inv_z, inv_b))
    close_w = (q_w < _CRPS_Q_SWITCH) & ~inf_w
    close_v = q_v < _CRPS_Q_SWITCH
    close_u = (q_u < _CRPS_Q_SWITCH) & ~inf_w
    wc = torch.where(close_w, ws, zero)
    vc = torch.where(close_v, v, zero)
    uc = torch.where(close_u, us, zero)
    h_a, h_z = _decay(a), _decay(z)
    dm = _gl(lambda s: torch.stack([h_a(s), s * h_a(s)]), wc)
    d = torch.where(close_w, inv_a * dm[0], 1 - r_w)
    m = torch.where(close_w, inv_a * dm[1], t1_a - r_w * (ws + t1_b))
    vcc = vc[..., None]
    below_gl = inv_a * _gl(lambda s: (vcc - s) * h_a(s), vc)
    below = torch.where(close_v, below_gl, v - t1_a + r_v * t1_z)
    above_gl = inv_z * _gl(lambda s: s * h_z(s), uc)
    above = torch.where(close_u, above_gl, t1_z - r_u * (us + t1_b))
    n = below + r_v * above
    # n - v d where below is closed: what is left once the target's distance v is taken
    # out, every term bounded by the spread.
    excess = -t1_a + r_v * (t1_z + above) + v * r_w
    pair = _pair_infinite(a, inv_a, t1_a, inv_a2, t1_a2)
    pair = pair - r_w * r_w * _pair_infinite(b, inv_b, t1_b, inv_b2, t1_b2)
    pair = pair - r_w * (ws - (t1_a - t1_b))
    big_w = torch.where(close_w, inv_a * inv_a * _pair_quadrature(a, wc), pair)
    return d, m, n, big_w, excess, close_v


def _crps_piece_from_mode(w: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Return ``d``, ``m`` and ``W`` of :func:`_crps_piece` for ``a = 0``, over ``M(0)``."""
    inf_w = torch.isinf(w)
    zero = torch.zeros_like(w)
    ws = torch.where(inf_w, torch.ones_like(w), w)
    (inv_b, t1_b), (inv_b2, t1_b2) = _mills_many(ws, _SQRT2 * ws)
    pair_0 = (_INV_M0 - _INV_M0 / _SQRT2) * _SQRT2
    r_w = torch.where(inf_w, zero, torch.exp(-0.5 * ws * ws) * _INV_M0 / inv_b)
    close_w = (0.5 * ws * ws < _CRPS_Q_SWITCH) & ~inf_w
    wc = torch.where(close_w, ws, zero)
    h0 = _decay(zero)
    dm = _gl(lambda s: torch.stack([h0(s), s * h0(s)]), wc)
    d = torch.where(close_w, _INV_M0 * dm[0], 1 - r_w)
    m = torch.where(close_w, _INV_M0 * dm[1], _INV_M0 - r_w * (ws + t1_b))
    pair = pair_0 - r_w * r_w * _pair_infinite(ws, inv_b, t1_b, inv_b2, t1_b2)
    pair = pair - r_w * (ws - (_INV_M0 - t1_b))
    big_w = torch.where(close_w, _INV_M0 * _INV_M0 * _pair_quadrature(zero, wc), pair)
    return d, m, big_w


def _upper_partial(c: Tensor, length: Tensor) -> Tensor:
    """Return ``int_0^L s h(s) ds / M(c)``, ``h(s) = exp(-s (c + s/2))``, for ``c >= 0``.

    ``L`` may be infinite. ``Q(c)`` times it is ``int_c^{c+L} (z - c) phi(z) dz``. The
    closed form ``T1(c) - r (L + T1(c + L))`` cancels for a short piece, which takes
    quadrature instead, as in the CRPS.
    """
    inf_l = torch.isinf(length)
    ls = torch.where(inf_l, torch.ones_like(length), length)
    (inv_c, t1_c), (inv_b, t1_b) = _mills_many(c, c + ls)
    r = torch.where(inf_l, torch.zeros_like(c), _ratio(c, ls, inv_c, inv_b))
    close = (ls * (c + 0.5 * ls) < _CRPS_Q_SWITCH) & ~inf_l
    lc = torch.where(close, ls, torch.zeros_like(ls))
    h = _decay(c)
    near = inv_c * _gl(lambda s: s * h(s), lc)
    return torch.where(close, near, t1_c - r * (ls + t1_b))


def _lower_partial(a: Tensor, v: Tensor) -> Tensor:
    """Return ``int_0^v (v - s) h(s) ds / M(a)``, ``h(s) = exp(-s (a + s/2))``, ``a >= 0``.

    ``Q(a)`` times it is ``int_a^{a+v} (a + v - z) phi(z) dz``; the closed form
    ``v - T1(a) + r T1(a + v)`` cancels for a short piece, which takes quadrature.
    """
    (inv_a, t1_a), (inv_z, t1_z) = _mills_many(a, a + v)
    r = _ratio(a, v, inv_a, inv_z)
    close = v * (a + 0.5 * v) < _CRPS_Q_SWITCH
    vc = torch.where(close, v, torch.zeros_like(v))
    h = _decay(a)
    vv = vc[..., None]
    near = inv_a * _gl(lambda s: (vv - s) * h(s), vc)
    return torch.where(close, near, v - t1_a + r * t1_z)


def _piece(a: Tensor, width: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Return ``1/M(a)``, ``d``, ``m`` and the end term of a piece ``[a, a + w]``, ``a >= 0``.

    With ``h(s) = exp(-s (a + s/2))``, the density over ``pdf(a)``: ``d = int h / M(a)``,
    the piece's share of ``Q(a)``; ``m = int s h / M(a)``; and ``w h(w) / M(a)``. ``w``
    may be infinite. A short piece takes quadrature, as in the CRPS.
    """
    zero, one = torch.zeros_like(a), torch.ones_like(a)
    inf_w = torch.isinf(width)
    ws = torch.where(inf_w, one, width)
    (inv_a, t1_a), (inv_b, t1_b) = _mills_many(a, a + ws)
    r = torch.where(inf_w, zero, _ratio(a, ws, inv_a, inv_b))
    close = (ws * (a + 0.5 * ws) < _CRPS_Q_SWITCH) & ~inf_w
    wc = torch.where(close, ws, zero)
    h = _decay(a)
    dm = _gl(lambda t: torch.stack([h(t), t * h(t)]), wc)
    d = torch.where(close, inv_a * dm[0], 1 - r)
    m = torch.where(close, inv_a * dm[1], t1_a - r * (ws + t1_b))
    end = torch.where(inf_w, zero, ws * torch.exp(-ws * (a + 0.5 * ws)) * inv_a)
    return inv_a, d, m, end


def _partial_excess(
    alpha: Tensor, beta: Tensor, c: Tensor, from_lo: Tensor, to_hi: Tensor, log_z: Tensor
) -> Tensor:
    """Return ``int_c^beta (z - c) phi(z) dz / Z`` for ``alpha <= c <= beta`` (served).

    ``from_lo = c - alpha`` and ``to_hi = beta - c`` come from the original units, so that
    they keep their digits next to a bound far in a tail. With the interval above the
    median, ``Q(c)/Z`` times :func:`_upper_partial` from ``c``, the ratio as
    ``exp(-v (alpha + v/2)) M(c) / (M(alpha) d)`` with ``v = from_lo``; below it,
    :func:`_lower_partial` from ``-beta`` over ``d``; across it, ``c`` above the median
    takes ``Q(c)/Z`` in log space, and ``c`` below the median the piece below the median
    plus the one above, all positive terms.
    """
    zero, one = torch.zeros_like(c), torch.ones_like(c)
    log_ndtr = _math.log_ndtr_safe
    above, below = alpha >= 0, beta <= 0
    up = (c >= 0) & ~below
    width = beta - alpha
    # The interval above the median: one piece from alpha.
    aa = torch.where(above, alpha, zero)
    va = torch.where(above, from_lo, zero)
    _, d_a, _, _ = _piece(aa, torch.where(above, width, one))
    (inv_aa, _), (inv_c, _) = _mills_many(aa, aa + va)
    share = _ratio(aa, va, inv_aa, inv_c) / d_a
    log_share = log_ndtr(-torch.where(up, c, zero)) - log_z
    share = torch.where(above, share, torch.exp(torch.where(up, log_share, zero)))
    cu = torch.where(up, c, zero)
    upper = _upper_partial(cu, torch.where(up, to_hi, one)) * share
    # The interval below the median: the mirror piece from -beta.
    ab = torch.where(below, -beta, zero)
    _, d_b, _, _ = _piece(ab, torch.where(below, width, one))
    lower = _lower_partial(ab, torch.where(below, to_hi, zero)) / d_b
    # c below the median, the interval across it.
    mid = ~(up | below)
    vm = torch.where(mid, -c, zero)
    bm = torch.where(mid, beta, one)
    half_mass = 0.5 * torch.where(torch.isinf(bm), one, torch.erf(bm / _SQRT2))
    across = 0.5 * (_lower_partial(zero, vm) + _upper_partial(zero, bm)) + vm * half_mass
    # 1/Z only where the interval crosses the median: far in a tail it overflows, and
    # inf * 0 would reach the gradient of the branches taken.
    inv_z = torch.exp(-torch.where(mid, log_z, zero))
    return torch.where(up, upper, torch.where(below, lower, across * inv_z))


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

    :meth:`~kleros.layers.DistributionHead.crps` has a closed form. The published
    one [1]_ divides three terms of the size of :math:`1 / Z`, with
    :math:`Z = \Phi(\beta) - \Phi(\alpha)` the mass of the interval, to leave a score
    of the size of the spread: in float32 it is wrong by 0.2 to 190 inside the bulk
    and NaN once the interval lies 10 standard deviations in a tail. The library
    splits the interval at the median of the parent normal into pieces on which the
    density only decreases, and writes the integrals of each piece with the Mills
    ratio :math:`M`, through :math:`1 / M(x) - x` and ratios :math:`M(b) / M(a)`, so
    that :math:`Z` is never formed; short pieces, where those forms cancel, take
    Gauss-Legendre quadrature. In float32 its relative error is at most 1.5e-6
    inside the bulk, at relative spreads down to 1e-6, for intervals up to 1e4
    standard deviations in a tail (where :math:`Z` is far below 1e-30) and for
    intervals 1e-6 of ``scale`` wide; it fails for intervals narrower than about
    1e-12 of ``scale``. A target beyond a bound gets the score at the bound plus its
    distance. Every element evaluates the quadrature, so the score costs about 11
    times the NLL with one bound and 3 times with two.

    :meth:`~kleros.layers.DistributionHead.entropy` is
    :math:`\log(\sigma \sqrt{2 \pi e} Z) + (\alpha\varphi(\alpha) -
    \beta\varphi(\beta)) / (2Z)`. When the interval lies on one side of the median its
    two terms grow like :math:`\alpha^2 / 2` with opposite signs, so the library writes
    it from the bound :math:`a` nearest the median with the same pieces as the CRPS,
    where they cancel by hand; a narrow interval takes quadrature.
    :meth:`~kleros.layers.DistributionHead.expected_excess` is
    :math:`\sigma \int_c^\beta (z - c) \varphi(z) dz / Z`, :math:`c` the threshold
    standardised and clamped to the interval, plus ``low - k`` below ``low``, written
    with the same pieces and the piece's share of the tail mass instead of :math:`Z`; the
    distances to the bounds come from original units, so that a threshold next to a
    bound far in a tail keeps its digits. ``upper_cvar`` and ``lower_cvar`` are the
    quantile plus the excess over the tail mass (Rockafellar and Uryasev). Against
    mpmath in float32, the entropy is within 5e-7 of :math:`\max(1, |h|)` and the
    excess within 5e-5 of its value, from intervals 1e-4 of ``scale`` wide to intervals
    30 standard deviations in a tail.

    References
    ----------
    .. [1] Jordan, A., Krüger, F. and Lerch, S. (2019). Evaluating probabilistic
       forecasts with scoringRules. *Journal of Statistical Software* 90(12).
       :doi:`10.18637/jss.v090.i12`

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

    has_crps = True
    has_entropy = True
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

    def _crps(self, p: Params, y: Tensor) -> Tensor:
        loc, scale = p["loc"], p["scale"]
        lo, hi = self._lo, self._hi
        # The target clamped to the support with where (clamp passes no gradient at a
        # bound, where dCRPS/dy is -1 or 1); outside, the score at the bound plus the
        # distance to it.
        below_lo, above_hi = y < lo, y > hi
        yc = torch.where(
            below_lo, torch.full_like(y, lo), torch.where(above_hi, torch.full_like(y, hi), y)
        )
        outside = torch.where(below_lo, lo - y, torch.where(above_hi, y - hi, torch.zeros_like(y)))
        inf = torch.full_like(loc, math.inf)  # an absent bound, without a gradient path
        alpha = -inf if self.low is None else (lo - loc) / scale
        beta = inf if self.high is None else (hi - loc) / scale
        zz = (yc - loc) / scale
        from_lo = inf if self.low is None else (yc - lo) / scale
        to_hi = inf if self.high is None else (hi - yc) / scale
        width = inf if self.low is None or self.high is None else (hi - lo) / scale
        # Above the parent median (one piece from alpha), below it (mirrored), or across
        # it: split at the median into piece A, with the target, and piece B, both from 0.
        upper = alpha >= 0
        lower = beta <= 0
        middle = ~(upper | lower)
        right = zz >= 0
        zero = torch.zeros_like(loc)
        a = torch.where(upper, alpha, torch.where(lower, -beta, zero))
        w = torch.where(upper | lower, width, torch.where(right, beta, -alpha))
        # |zz| as a where, so that the gradient at zz = 0 is that of one side.
        v = torch.where(upper, from_lo, torch.where(lower, to_hi, torch.where(right, zz, -zz)))
        u = torch.where(upper, to_hi, torch.where(lower | ~right, from_lo, to_hi))
        z = torch.where(upper, zz, torch.where(lower | ~right, -zz, zz))
        a = torch.where(torch.isfinite(a), a, zero)
        d_a, m_a, n_a, w_a, excess, close_v = _crps_piece(a, w, v, u, z)
        w_b = torch.where(middle, torch.where(right, -alpha, beta), torch.ones_like(loc))
        d_b, m_b, w_bb = _crps_piece_from_mode(w_b)
        k = middle.to(loc.dtype)
        big_d = d_a + k * d_b
        big_n = n_a + k * (v * d_b + m_b)
        big_w = w_a + k * (w_bb + d_a * m_b + d_b * m_a)
        pair = big_w / (big_d * big_d)
        near = (big_n / big_d - pair).clamp(min=0.0)
        # A target past the bulk: its distance in original units plus scale times a
        # remainder of the size of the spread, so that neither the score nor its gradient
        # in scale subtracts terms of the size of the distance.
        dist = torch.where(
            upper,
            yc - lo,
            torch.where(lower, hi - yc, torch.where(right, yc - loc, loc - yc)),
        )
        rest = (excess + k * m_b) / big_d - pair
        score = torch.where(close_v, scale * near, (dist + scale * rest).clamp(min=0.0))
        return score + outside

    def _mean(self, p: Params) -> Tensor:
        return self._moments(p)[0]

    def _stddev(self, p: Params) -> Tensor:
        return self._moments(p)[1]

    def _entropy(self, p: Params) -> Tensor:
        # In s = z - a from the bound a nearest the median (mirrored below it), with
        # h(s) = exp(-s (a + s/2)), d = int h / M(a) and m = int s h / M(a):
        # H = log sigma + 1/2 + a m / (2d) - w h(w) / (2 M(a) d) + log d - log(1 / M(a)),
        # since log Z = log pdf(a) + log(M(a) d): no term of the size of a^2 (design 0027).
        alpha, beta = self._alpha_beta(p)
        zero, one = torch.zeros_like(alpha), torch.ones_like(alpha)
        up, low = alpha >= 0, beta <= 0
        a = torch.where(up, alpha, torch.where(low, -beta, zero))
        a = torch.where(torch.isfinite(a), a, zero)
        inv_a, d, m, end = _piece(a, beta - alpha)
        tail = 0.5 + 0.5 * (a * m - end) / d + torch.log(d) - torch.log(inv_a)
        # Across the median: Z is at least the mass of a wide piece, so the plain form
        # log(sqrt(2 pi e) Z) + (alpha pdf(alpha) - beta pdf(beta)) / (2Z) holds.
        am = torch.where(up | low, -one, alpha)
        bm = torch.where(up | low, one, beta)
        log_z = _bounds.log_mass_safe(am, bm)
        # An infinite bound contributes 0; a finite stand-in keeps inf * 0 out of the
        # gradient.
        fa, fb = torch.isfinite(am), torch.isfinite(bm)
        af, bf = torch.where(fa, am, zero), torch.where(fb, bm, zero)
        ara = torch.where(fa, af * torch.exp(_bounds.log_pdf(af) - log_z), zero)
        brb = torch.where(fb, bf * torch.exp(_bounds.log_pdf(bf) - log_z), zero)
        across = _math.LOG_SQRT_2PI + 0.5 + log_z + 0.5 * (ara - brb)
        std = torch.where(up | low, tail, across)
        # A narrow interval: E[(t - c)(t + c)] / 2 + log int f, with f the density scaled
        # to 1 at the point c nearest 0, by quadrature.
        # In s = t - alpha over [0, width], the width from original units as in the
        # excess; t - c = s - (c - alpha) and t + c = s + alpha + c.
        narrow, na, nb = self._narrow(alpha, beta)
        nw = (self._hi - self._lo) / p["scale"] if math.isfinite(self._hi - self._lo) else None
        nw = torch.where(narrow, nw, nb - na) if nw is not None else nb - na
        f = _bounds.scaled_pdf(na, nb)
        off = torch.minimum(torch.maximum(-na, zero), nw)  # c - alpha
        pieces = _bounds.MOMENT_PIECES
        n_mass = _bounds.integrate(lambda t: f(na + t), zero, nw, pieces)
        n_sq = _bounds.integrate(
            lambda t: (t - off) * (t + 2 * na + off) * f(na + t), zero, nw, pieces
        )
        close_form = 0.5 * n_sq / n_mass + torch.log(n_mass)
        std = torch.where(narrow, close_form, std)
        return torch.log(p["scale"]) + std

    def _excess_in(self, p: Params, k: Tensor, *, upper: bool) -> Tensor:
        """Return ``E[(Y - k)+]`` (``upper``) or ``E[(k - Y)+]``, the mirror."""
        alpha, beta = self._alpha_beta(p)
        loc, scale = p["loc"], p["scale"]
        z = (k - loc) / scale
        # Distances to the bounds and the width in original units, the width from the
        # bounds' difference in Python: alpha and beta are rounded to a sizeable share of
        # a narrow interval far from loc, and so is a bound itself next to k.
        span = self._hi - self._lo
        # An infinite distance is a constant, not inf / scale, whose gradient is nan.
        inf = torch.full_like(k, math.inf)
        from_lo = ((k - self._lo) / scale).clamp(min=0.0) if math.isfinite(self._lo) else inf
        if math.isfinite(span):
            width = span / scale
            to_hi = (width - from_lo).clamp(min=0.0)
        else:
            width = beta - alpha
            to_hi = ((self._hi - k) / scale).clamp(min=0.0) if math.isfinite(self._hi) else inf
        if not upper:  # the deficit of Y is the excess of -Y over -k
            alpha, beta, z, from_lo, to_hi = -beta, -alpha, -z, to_hi, from_lo
        c = torch.minimum(torch.maximum(z, alpha), beta)
        from_lo = torch.minimum(from_lo, width)
        to_hi = torch.minimum(to_hi, width)
        log_z = _bounds.log_mass_safe(alpha, beta)
        wide = _partial_excess(alpha, beta, c, from_lo, to_hi, log_z)
        # A narrow interval by quadrature in s = t - alpha over [0, width], with the
        # distance from the bound and the width from original units: alpha and beta
        # themselves are rounded to a large share of a narrow width far from loc.
        narrow, a, b = self._narrow(alpha, beta)
        nw = torch.where(narrow, width, b - a)
        nv = torch.minimum(torch.where(narrow, from_lo, torch.zeros_like(nw)), nw)
        f = _bounds.scaled_pdf(a, b)
        zero = torch.zeros_like(nw)
        num = _bounds.integrate(lambda t: (t - nv) * f(a + t), nv, nw)
        close = num / _bounds.integrate(lambda t: f(a + t), zero, nw)
        inside = scale * torch.where(narrow, close, wide)
        # Below the near bound every outcome counts: its distance added in original units.
        reach = (self._lo - k) if upper else (k - self._hi)
        finite = torch.isfinite(alpha)
        return inside + torch.relu(torch.where(finite, reach, torch.zeros_like(k)))

    def _expected_excess(self, p: Params, k: Tensor) -> Tensor:
        return self._excess_in(p, k, upper=True)

    def _expected_deficit(self, p: Params, k: Tensor) -> Tensor:
        return self._excess_in(p, k, upper=False)

    def _tail_means(self, p: Params, levels: list[float], upper: bool) -> Tensor:
        return DistributionHead._tail_means(self, p, levels, upper)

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
