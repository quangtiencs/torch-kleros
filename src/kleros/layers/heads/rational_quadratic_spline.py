"""Rational-quadratic spline head: a smooth spline quantile function with two tails."""

import math
from collections.abc import Sequence

import torch
from torch import Tensor

from kleros import _math
from kleros._typing import Noise, Params
from kleros.layers.heads._base import DistributionHead, ParamSpec
from kleros.layers.heads.discrete_laplace import expm1_plus
from kleros.layers.heads.spline_quantile import _as_levels

__all__ = ["IndependentRationalQuadraticSpline"]

# Bound of |log delta|, the log of a derivative at a knot divided by the slope of its
# piece: e^40 squared stays finite in float32 (design 0035, D4).
LOG_DERIVATIVE_BOUND = 40.0
# Terms of every power series below. Each series runs in a variable of modulus at most 1/2,
# so the first omitted term is below 2^-26 = 1.5e-8 (float32) or 2^-56 = 1.4e-17 (float64).
SERIES_TERMS = {torch.float32: 26, torch.float64: 56}


def _terms(dtype: torch.dtype) -> int:
    return SERIES_TERMS.get(dtype, SERIES_TERMS[torch.float64])


def _beta_poly(m: int, n: int) -> float:
    """Return ``int_0^1 u^(2m) (1 - u^2)^n du``, ``B(m + 1/2, n + 1) / 2``."""
    log_b = math.lgamma(m + 0.5) + math.lgamma(n + 1) - math.lgamma(m + n + 1.5)
    return math.exp(log_b) / 2


def _series_tables(n: int) -> dict[str, tuple[tuple[float, ...], tuple[float, ...]]]:
    """Return the coefficients of each bin integral in ``r`` (``0 <= r <= 1/2``) and ``q``.

    With ``h_k = 1/(1 - r u^2)^k`` on ``[0, 1]``: ``P = int (1 - u^2) h_1``,
    ``M11 = int u^2 h_1``, ``M12 = int u^2 h_2``, ``T = int (1 - u^2)^2 h_2`` and
    ``L = int log(1 - r u^2)``. In ``r`` they are the Taylor series; for ``r < 0``,
    ``h_1 = (1 - q) sum q^n (1 - u^2)^n`` with ``q = -r/(1 - r) in (0, 1/2)``, so every
    term is positive, and ``L = sum q^n (1 - B_n)/n`` with ``B_n = int (1 - u^2)^n``.
    """
    ks = range(n)
    in_r = {
        "P": tuple(2 / ((2 * k + 1) * (2 * k + 3)) for k in ks),
        "M11": tuple(1 / (2 * k + 3) for k in ks),
        "M12": tuple((k + 1) / (2 * k + 3) for k in ks),
        "T": tuple(8 * (k + 1) / ((2 * k + 1) * (2 * k + 3) * (2 * k + 5)) for k in ks),
        "L": (0.0,) + tuple(-1 / (k * (2 * k + 1)) for k in range(1, n)),
    }
    in_q = {
        "P": tuple(_beta_poly(0, k + 1) for k in ks),
        "M11": tuple(_beta_poly(1, k) for k in ks),
        "M12": tuple((k + 1) * _beta_poly(1, k) for k in ks),
        "T": tuple((k + 1) * _beta_poly(0, k + 2) for k in ks),
        "L": (0.0,) + tuple((1 - _beta_poly(0, k)) / k for k in range(1, n)),
    }
    return {name: (in_r[name], in_q[name]) for name in in_r}


_TABLES = {n: _series_tables(n) for n in set(SERIES_TERMS.values())}


def _powers(v: Tensor, count: int) -> Tensor:
    """Return ``v ** i`` for ``i < count`` in a trailing dim, by products."""
    out = [torch.ones_like(v)]
    for _ in range(count - 1):
        out.append(out[-1] * v)
    return torch.stack(out, -1)


def _series(powers: Tensor, coeffs: tuple[float, ...]) -> Tensor:
    return (powers * torch.tensor(coeffs, dtype=powers.dtype, device=powers.device)).sum(-1)


def _shape(d0: Tensor, d1: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Return ``A``, ``r``, ``q`` and ``Delta`` of a piece with normalised derivatives.

    The denominator of the piece is ``1 + (d0 + d1 - 2) xi (1 - xi) = A (1 - r u^2)``
    with ``u = 2 xi - 1``, ``A = (2 + d0 + d1)/4``, ``r = (d0 + d1 - 2)/(d0 + d1 + 2)``,
    so ``1 - r = 1/A`` exactly, and ``q = 1 - A = -r/(1 - r)``; ``Delta = (d0 - d1)/2``.
    """
    s2 = d0 + d1
    return (2 + s2) / 4, (s2 - 2) / (s2 + 2), (2 - s2) / 4, (d0 - d1) / 2


def _bin_integrals(d0: Tensor, d1: Tensor) -> tuple[Tensor, Tensor, Tensor, dict[str, Tensor]]:
    """Return ``A``, ``r``, ``Delta`` and the integrals ``P, M11, M12, T, L`` of every piece.

    Each integral is its series in ``r`` for ``0 <= r <= 1/2``, its series in ``q`` for
    ``r < 0`` and its closed form in ``G = atanh(sqrt r)/sqrt r`` above ``r = 1/2``, with
    ``atanh(sqrt r) = log1p(sqrt r) + log(A)/2`` from ``1 - r = 1/A``.
    """
    a, r, q, delta = _shape(d0, d1)
    n = _terms(r.dtype)
    table = _TABLES[n]
    neg, high = r < 0, r > 0.5
    pr = _powers(r.clamp(0.0, 0.5), n)
    pq = _powers(torch.where(neg, q, torch.zeros_like(q)).clamp(0.0, 0.5), n)
    one_q = 1 - pq[..., 1]
    # Closed forms, with harmless inputs where they are not selected.
    rh = torch.where(high, r, torch.full_like(r, 0.75))
    ah = torch.where(high, a, torch.full_like(a, 4.0))
    sr = torch.sqrt(rh)
    g = (_math.log1p(sr) + 0.5 * torch.log(ah)) / sr
    closed = {
        "P": (1 - g / ah) / rh,
        "M11": (g - 1) / rh,
        "M12": (ah - g) / (2 * rh),
        "T": ((3 - rh) - (3 + rh) * g / ah) / (2 * rh * rh),
        "L": 2 * (g - 1) - torch.log(ah),
    }
    prefactor = {"P": one_q, "M11": one_q, "M12": one_q * one_q, "T": one_q * one_q}
    out = {}
    for name, (in_r, in_q) in table.items():
        by_q = prefactor.get(name, torch.ones_like(q)) * _series(pq, in_q)
        out[name] = torch.where(high, closed[name], torch.where(neg, by_q, _series(pr, in_r)))
    return a, r, delta, out


def _half_log_linear(x: Tensor, n: int) -> Tensor:
    """Return ``1/2 int_{-1}^1 log(1 - x u) du`` for ``|x| <= 1``.

    ``-sum x^(2k)/(2k(2k + 1))`` for ``x^2 <= 1/2``, else
    ``((1 + x) log(1 + x) - (1 - x) log(1 - x))/(2x) - 1``.
    """
    small = x * x <= 0.5
    xs = torch.where(small, x, torch.zeros_like(x))
    coeffs = (0.0,) + tuple(-1 / (2 * k * (2 * k + 1)) for k in range(1, n))
    series = _series(_powers(xs * xs, n), coeffs)
    xc = torch.where(small, torch.full_like(x, 0.9), x.clamp(-1.0, 1.0))
    # (1 + x) log(1 + x) - (1 - x) log(1 - x), each 0 where its factor is 0: a root at
    # u = -1 or 1, which float32 rounding reaches when a derivative is far below the other.
    closed = (_x_log_x(1 + xc) - _x_log_x(1 - xc)) / (2 * xc) - 1
    return torch.where(small, series, closed)


def _x_log_x(v: Tensor) -> Tensor:
    """Return ``v log v`` for ``v >= 0``, 0 at 0, with a finite gradient there."""
    pos = v > 0
    return torch.where(pos, v * torch.log(torch.where(pos, v, torch.ones_like(v))), v * 0)


def _half_log_quadratic(b: Tensor, c: Tensor, log_lo: Tensor, log_hi: Tensor) -> Tensor:
    """Return ``1/2 int_{-1}^1 log(1 + b u + c u^2) du`` for a quadratic positive on [-1, 1].

    ``log_lo`` and ``log_hi`` are ``log(1 - b + c)`` and ``log(1 + b + c)``, its values at
    ``u = -1`` and ``1``, passed exactly. With ``1 + b u + c u^2 = (1 - alpha u)(1 - beta u)``,
    ``|alpha|, |beta| <= 1``: for real roots, the sum of ``_half_log_linear`` of each; for
    complex ones with ``c <= 1/2``, ``-sum p_k/(2k(2k + 1))`` with the power sums
    ``p_k = alpha^(2k) + beta^(2k)`` from Newton's recurrence; above, twice the real part of
    the complex closed form of ``_half_log_linear``, in real arithmetic.
    """
    n = _terms(b.dtype)
    disc = b * b - 4 * c
    real = disc >= 0
    tiny = torch.finfo(disc.dtype).tiny  # sqrt has an infinite slope at 0
    root = torch.sqrt(torch.where(real, disc, torch.zeros_like(disc)).clamp(min=tiny))
    sign = torch.where(b >= 0, torch.ones_like(b), -torch.ones_like(b))
    alpha = -(b + sign * root) / 2  # the root of larger modulus: no cancellation
    zero = alpha == 0
    beta = torch.where(
        zero, torch.zeros_like(alpha), c / torch.where(zero, torch.ones_like(c), alpha)
    )
    by_roots = _half_log_linear(alpha, n) + _half_log_linear(beta, n)
    e1, e2 = b * b - 2 * c, c * c
    p_prev, p = torch.full_like(b, 2.0), e1
    total = p / 6
    for k in range(2, n + 1):
        p_prev, p = p, e1 * p - e2 * p_prev
        total = total + p / (2 * k * (2 * k + 1))
    unused = real | (c <= 0.5)
    cc = torch.where(unused, torch.full_like(c, 0.75), c)
    bb = torch.where(unused, torch.zeros_like(b), b)
    lo = torch.where(unused, torch.full_like(c, math.log(1.75)), log_lo)
    hi = torch.where(unused, torch.full_like(c, math.log(1.75)), log_hi)
    # alpha = a + i m; 1 + alpha and 1 - alpha have positive real parts (|b| < 2).
    a = -bb / 2
    m = torch.sqrt(4 * cc - bb * bb) / 2
    t_lo, t_hi = torch.atan(m / (1 + a)), -torch.atan(m / (1 - a))
    z_re = (1 + a) * lo / 2 - m * t_lo - (1 - a) * hi / 2 - m * t_hi
    z_im = (1 + a) * t_lo + m * lo / 2 - (1 - a) * t_hi + m * hi / 2
    by_complex = (z_re * a + z_im * m) / cc - 2
    return torch.where(real, by_roots, torch.where(c <= 0.5, -total, by_complex))


def _log1p_ratio(z: Tensor) -> Tensor:
    """Return ``log(1 + z)/z``, from its series for ``|z| <= 1/2``."""
    n = _terms(z.dtype)
    small = z.abs() <= 0.5
    zs = torch.where(small, z, torch.zeros_like(z))
    series = _series(_powers(zs, n), tuple((-1) ** k / (k + 1) for k in range(n)))
    zc = torch.where(small, torch.ones_like(z), z)
    return torch.where(small, series, _math.log1p(zc) / zc)


def _upper_partial(d0: Tensor, d1: Tensor, xi: Tensor) -> Tensor:
    """Return ``int_xi^1 R`` of the piece with normalised derivatives ``d0``, ``d1``.

    ``R - 1/2 = (u/2 + Delta (1 - u^2)/4) / (A (1 - r u^2))``. The odd part integrates to
    ``log1p(r A w)/(2r)``, ``w = 1 - u_0^2``; the even part ``E2 = int_{u_0}^1 (1 - v^2)/
    (1 - r v^2) dv`` is its series for ``|r| <= 1/2``, else ``(1 - u_0)/r - H/(r A)`` with
    ``H`` the difference of ``atanh(sqrt(r) v)/sqrt(r)`` (``atan`` for ``r < 0``), taken as
    one ``atanh`` (or ``atan``) of ``sqrt(|r|)(1 - u_0)/(1 - r u_0)``; for ``r < 0`` and
    ``u_0 < 0`` as the sum of two ``atan``, which do not cancel there.
    """
    a, r, _, delta = _shape(d0, d1)
    n = _terms(r.dtype)
    u0 = 2 * xi - 1
    w = 4 * xi * (1 - xi)
    odd = a * w / 2 * _log1p_ratio(r * a * w)
    small = r.abs() <= 0.5
    pr = _powers(torch.where(small, r, torch.zeros_like(r)), n)
    pu = _powers(u0, 2 * n + 3)
    k = torch.arange(n, device=r.device) * 2 + 1
    kf = k.to(r.dtype)
    coeff = (1 - pu[..., k]) / kf - (1 - pu[..., k + 2]) / (kf + 2)
    even_series = (pr * coeff).sum(-1)
    rc = torch.where(small, torch.full_like(r, 0.75), r)
    ac = torch.where(small, torch.full_like(a, 4.0), a)
    sr = torch.sqrt(rc.abs())
    den = 1 / ac + rc * (1 - u0)  # 1 - r u0, from 1 - r = 1/A
    den = torch.where(den > 0, den, torch.ones_like(den))  # 0 only at r = -1 and u0 = -1
    x = sr * (1 - u0) / den
    pos = rc > 0
    # 1 - x = (1 - sqrt r)(1 + sqrt(r) u0)/(1 - r u0), with 1 - sqrt r = 1/(A (1 + sqrt r)).
    one_minus_sr = 1 / (ac * (1 + sr))
    one_minus_x = one_minus_sr * (one_minus_sr + sr * (1 + u0)) / den
    xa = torch.where(pos, x, torch.zeros_like(x))
    safe = torch.where(pos, one_minus_x, torch.ones_like(x))
    atanh_x = 0.5 * (_math.log1p(xa) - torch.log(safe))
    # For r < 0 the one atan holds while 1 - r u0 > 0, which float32 loses at r = -1 (both
    # derivatives tiny) and u0 = -1; for u0 < 0 the two atans add without cancelling.
    left = u0 < 0
    x_right = torch.where(left, torch.zeros_like(x), x)
    two = torch.atan(sr) - torch.atan(sr * torch.where(left, u0, torch.zeros_like(u0)))
    neg = torch.where(left, two, torch.atan(x_right))
    h = torch.where(pos, atanh_x, neg) / sr
    even_closed = (1 - u0) / rc - h / (rc * ac)
    even = torch.where(small, even_series, even_closed)
    return (1 - xi) / 2 + odd / (4 * a) + delta * even / (8 * a)


def _rq(d0: Tensor, d1: Tensor, xi: Tensor) -> tuple[Tensor, Tensor]:
    """Return ``R(xi)`` and ``1 - R(xi)`` of a piece, each as a product of positive terms."""
    om = 1 - xi
    den = xi * xi + om * om + (d0 + d1) * xi * om
    return xi * (xi + d0 * om) / den, om * (om + d1 * xi) / den


def _log_slope(d0: Tensor, d1: Tensor, xi: Tensor) -> Tensor:
    """Return ``log R'(xi) = log(d1 xi^2 + 2 xi (1 - xi) + d0 (1 - xi)^2) - 2 log(den)``."""
    om = 1 - xi
    num = d1 * xi * xi + 2 * xi * om + d0 * om * om
    den = xi * xi + om * om + (d0 + d1) * xi * om
    return torch.log(num) - 2 * torch.log(den)


def _inverse(d0: Tensor, d1: Tensor, rho: Tensor) -> Tensor:
    """Return ``xi`` in [0, 1] with ``R(xi) = rho``, the root of a quadratic in stable form.

    ``R(xi) = rho`` is ``(1 - b) xi^2 + b xi - rho = 0`` with ``b = d0 - rho (d0 + d1 - 2)``:
    ``2 rho/(b + sqrt(b^2 + 4 (1 - b) rho))`` for ``b >= 0`` and
    ``(sqrt(...) - b)/(2 (1 - b))`` below, so that nothing cancels.
    """
    b = d0 - rho * (d0 + d1 - 2)
    a = 1 - b
    root = torch.sqrt((b * b + 4 * a * rho).clamp(min=torch.finfo(b.dtype).tiny))
    pos = b >= 0
    by_pos = 2 * rho / torch.where(pos, b + root, torch.ones_like(b))
    by_neg = (root - b) / (2 * torch.where(pos, torch.ones_like(a), a))
    return torch.where(pos, by_pos, by_neg).clamp(0.0, 1.0)


def _gather(values: Tensor, index: Tensor) -> Tensor:
    """Return ``values`` on the last axis at ``index`` (with a trailing dim of 1), squeezed."""
    shape = torch.broadcast_shapes(  # type: ignore[no-untyped-call]  # untyped in torch
        values.shape[:-1], index.shape[:-1]
    )
    full = values.expand(*shape, values.shape[-1])
    return full.gather(-1, index.expand(*shape, 1))[..., 0]


class IndependentRationalQuadraticSpline(DistributionHead):
    r"""Rational-quadratic spline head: a smooth quantile function with two tails.

    Maps the network output to the quantiles of every element of the target at fixed
    levels, the knots, to the derivative of the quantile function at each inner knot,
    and to the scale of an exponential tail on each side. Between two knots the quantile
    function is a monotone rational-quadratic spline, so the density is continuous and
    the head trains by maximum likelihood. No family is assumed: it fits skewed,
    heavy-tailed and multimodal targets alike, and its quantiles, cdf, density, mean,
    standard deviation, entropy, tail risk, score and samples are all closed form.

    Read more in the :ref:`User Guide <heads-rational-quadratic-spline>`.

    Parameters
    ----------
    event_shape : int or tuple of int, default=()
        Shape of one target. ``()`` means one scalar target per sample.
    num_knots : int, default=None
        Number of knots :math:`K`, odd and at least 3, at the levels
        :math:`i / (K + 1)`: the same probability in every piece and in each tail.
        ``None`` means 19, or the number of ``levels`` when those are passed.
    levels : sequence of float, default=None
        Levels of the knots, at least 3, strictly increasing and inside (0, 1). ``None``
        means the levels of ``num_knots``.
    target_loc, target_scale : float or Tensor of shape event_shape, default=None
        Standardisation statistics. ``None`` means 0 and 1. See
        :meth:`~kleros.layers.DistributionHead.estimate_target_stats_`.
    min_positive : float, default=1e-6
        Floor of every gap and of both tail scales, relative to ``target_scale``, and of
        every derivative ratio.

    Attributes
    ----------
    input_size : int
        Number of raw features the head expects, ``2 * K * prod(event_shape)``.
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
        If ``num_knots`` is not an odd int of at least 3, ``levels`` are fewer than 3, not
        increasing or outside (0, 1), ``num_knots`` contradicts ``levels``, or
        ``event_shape``, ``min_positive`` or the statistics are invalid.

    See Also
    --------
    IndependentSplineQuantile : The same knots joined by straight lines; a step density,
        trained with the CRPS.
    IndependentHistogram : A density constant within fixed bins, trained as a
        classification.
    IndependentMixtureNormal : Multimodal with a smooth density; quantiles by bisection.

    Notes
    -----
    With levels :math:`a_1 < \dots < a_K`, knots :math:`k_1 < \dots < k_K`, tail scales
    :math:`s_l, s_r` and derivatives :math:`d_1, \dots, d_K` of the quantile function at
    the knots, the quantile function of one element is

    .. math::

        Q(a) = \begin{cases}
            k_1 + s_l \log(a / a_1) & a < a_1 \\
            k_i + g_i \dfrac{\xi^2 + \delta_0 \xi (1 - \xi)}
                {1 + (\delta_0 + \delta_1 - 2) \xi (1 - \xi)}
                & a_i \le a \le a_{i+1} \\
            k_K - s_r \log\dfrac{1 - a}{1 - a_K} & a > a_K
        \end{cases}

    with :math:`\xi = (a - a_i)/w_i`, :math:`w_i = a_{i+1} - a_i`, the gap
    :math:`g_i = k_{i+1} - k_i`, the slope :math:`s_i = g_i / w_i` and the normalised
    derivatives :math:`\delta_0 = d_i / s_i` and :math:`\delta_1 = d_{i+1} / s_i`: the
    monotone rational-quadratic spline of Gregory and Delbourgo [1]_, the transform of
    the neural spline flows of Durkan et al. [2]_, here from a uniform base. Its
    derivative is continuous at every knot, and so is the density
    :math:`1 / Q'(F(y))`: at the outer knots because :math:`d_1 = s_l / a_1` and
    :math:`d_K = s_r / (1 - a_K)` match the tails. The inner derivatives are
    :math:`d_i = \rho_i \sqrt{s_{i-1} s_i}`, so ``derivative_ratios`` :math:`\rho_i = 1`
    and equal slopes give the straight line of :class:`IndependentSplineQuantile`;
    :math:`\log \delta` is clamped to :math:`[-40, 40]`.

    The distribution parameters are ``loc`` (``"real"``, role ``"location"``), the knot at
    ``loc_level``; ``gaps`` of shape ``(*event_shape, K - 1)`` (``"positive"``, role
    ``"scale"``); ``left_scale`` :math:`= s_l` and ``right_scale`` :math:`= s_r`
    (``"positive"``, role ``"scale"``); and ``derivative_ratios`` of shape
    ``(*event_shape, K - 2)`` (``"positive_exp"``, no role). The knots are
    ``head.quantiles(params, head.levels)``.

    Quantiles are closed form, of the "exact" tier, and cannot cross. The cdf and the
    density invert a piece in closed form, as the root of a quadratic. With
    :math:`A = (2 + \delta_0 + \delta_1)/4` and :math:`r = 1 - 1/A`, every moment and
    integral of a piece is a closed form in :math:`\operatorname{atanh}(\sqrt r)/\sqrt r`
    (:math:`\operatorname{atan}` for :math:`r < 0`), or a power series in :math:`r`
    or in :math:`1 - A` where that would cancel: the mean, the standard deviation (a
    sum around the mean), the entropy :math:`\int_0^1 \log Q'(a)\,da`, the expected
    excess
    :math:`E[(Y - k)_+] = \int_{F(k)}^1 (Q(a) - k)\,da` (with ``upper_cvar`` and
    ``lower_cvar`` by Rockafellar and Uryasev at the closed-form quantile), and the
    continuous ranked probability score :math:`E|Y - y| - \int_0^1 (2a - 1) Q(a)\,da`.
    Samples are :math:`Q(u)` of a uniform :math:`u`, so ``rsample`` is available.
    ``to_torch`` and ``kl_divergence`` raise ``NotImplementedError``.

    Limits: a family that fits the data is at least as accurate with fewer raw values;
    beyond the outer levels the tails are exponential, so a power law is underestimated
    far out. With :math:`2K` raw values per element it needs more data than a family:
    the evaluation of the heads rates its convergence slow, because a teacher of this
    family has many sharp modes, which take more samples and more steps to learn than
    the evaluation gives. From a zero start, maximum likelihood can leave the knots off
    their levels where the target has a gap between modes; a few epochs of
    :class:`~kleros.losses.CRPSLoss` first place them. Where a derivative ratio reaches
    thousands the density is steep within a piece, and float32 keeps few digits of
    ``log_prob`` there.

    References
    ----------
    .. [1] J. A. Gregory and R. Delbourgo, "Piecewise rational quadratic interpolation to
       monotonic data", IMA Journal of Numerical Analysis 2(2), 123-130, 1982.
       :doi:`10.1093/imanum/2.2.123`
    .. [2] C. Durkan, A. Bekasov, I. Murray and G. Papamakarios, "Neural spline flows",
       NeurIPS 2019. :arxiv:`1906.04032`

    Examples
    --------
    >>> import torch
    >>> import kleros
    >>> head = kleros.layers.IndependentRationalQuadraticSpline(event_shape=1, num_knots=5)
    >>> head.input_size
    10
    >>> params = head(torch.zeros(8, head.input_size))
    >>> list(params)
    ['loc', 'gaps', 'left_scale', 'right_scale', 'derivative_ratios']
    >>> params["gaps"].shape, params["derivative_ratios"].shape
    (torch.Size([8, 1, 4]), torch.Size([8, 1, 3]))
    >>> head.log_prob(params, torch.zeros(8, 1)).shape
    torch.Size([8, 1])
    >>> head.quantiles(params, (0.1, 0.5, 0.9)).shape
    torch.Size([8, 1, 3])
    """

    has_rsample = True
    has_crps = True
    has_cvar = True
    has_entropy = True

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
        name = type(self).__name__
        self.levels: tuple[float, ...] = _as_levels(num_knots, levels, name, min_levels=3)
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
        >>> kleros.layers.IndependentRationalQuadraticSpline().loc_level
        0.5
        """
        return self.levels[self._anchor]

    def param_specs(self) -> dict[str, ParamSpec]:
        """Declare ``loc``, ``gaps``, ``left_scale``, ``right_scale``, ``derivative_ratios``.

        ``gaps`` has shape ``(*event_shape, K - 1)``, ``derivative_ratios``
        ``(*event_shape, K - 2)`` and the others ``event_shape``. The raw layout lists the
        distribution parameters in this order, each flattened row-major with the piece or
        knot index varying fastest.

        Returns
        -------
        dict of str to ParamSpec
            The five distribution parameters, in raw-layout order.

        See Also
        --------
        DistributionHead.param_specs : The contract of this method.

        Examples
        --------
        >>> import kleros
        >>> head = kleros.layers.IndependentRationalQuadraticSpline(num_knots=5)
        >>> {name: spec.shape for name, spec in head.param_specs().items()}
        {'loc': (), 'gaps': (4,), 'left_scale': (), 'right_scale': (), \
'derivative_ratios': (3,)}
        """
        e = self.event_shape
        k = self.num_knots
        return {
            "loc": ParamSpec(e, "real", role="location"),
            "gaps": ParamSpec(e + (k - 1,), "positive", role="scale"),
            "left_scale": ParamSpec(e, "positive", role="scale"),
            "right_scale": ParamSpec(e, "positive", role="scale"),
            "derivative_ratios": ParamSpec(e + (k - 2,), "positive_exp"),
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

    # ------------------------------------------------------------------ geometry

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

    def _derivatives(self, p: Params) -> tuple[Tensor, Tensor]:
        """Return the normalised derivatives ``delta_0``, ``delta_1`` of every piece."""
        _, widths = self._widths(p["gaps"])
        log_s = torch.log(p["gaps"]) - torch.log(widths)
        a1, bk = self.levels[0], 1 - self.levels[-1]
        left = torch.log(p["left_scale"]) - math.log(a1)
        right = torch.log(p["right_scale"]) - math.log(bk)
        inner = torch.log(p["derivative_ratios"]) + (log_s[..., :-1] + log_s[..., 1:]) / 2
        log_d = torch.cat([left[..., None], inner, right[..., None]], -1)
        bound = LOG_DERIVATIVE_BOUND
        d0 = torch.exp((log_d[..., :-1] - log_s).clamp(-bound, bound))
        d1 = torch.exp((log_d[..., 1:] - log_s).clamp(-bound, bound))
        return d0, d1

    def _locate(self, p: Params, r: Tensor) -> tuple[Tensor, ...]:
        """Return the piece of ``r = y - loc`` and its gap, offset, derivatives and share."""
        gaps = p["gaps"]
        offsets = self._offsets(gaps)
        d0, d1 = self._derivatives(p)
        index = (r[..., None] >= offsets).sum(-1, keepdim=True)
        j = (index - 1).clamp(0, self.num_knots - 2)
        g, o = _gather(gaps, j), _gather(offsets[..., :-1], j)
        b0, b1 = _gather(d0, j), _gather(d1, j)
        rho = ((r - o) / g).clamp(0.0, 1.0)
        return index[..., 0], j, g, b0, b1, _inverse(b0, b1, rho), offsets

    # ------------------------------------------------------------------ density

    def _log_prob(self, p: Params, y: Tensor) -> Tensor:
        s_l, s_r = p["left_scale"], p["right_scale"]
        r = y - p["loc"]
        index, j, g, d0, d1, xi, offsets = self._locate(p, r)
        _, widths = self._widths(g)
        a1, bk = self.levels[0], 1 - self.levels[-1]
        left = math.log(a1) - torch.log(s_l) + (r - offsets[..., 0]).clamp(max=0) / s_l
        right = math.log(bk) - torch.log(s_r) - (r - offsets[..., -1]).clamp(min=0) / s_r
        inside = torch.log(_gather(widths, j)) - torch.log(g) - _log_slope(d0, d1, xi)
        k = self.num_knots
        return torch.where(index == 0, left, torch.where(index == k, right, inside))

    def _cdf(self, p: Params, y: Tensor) -> Tensor:
        r = y - p["loc"]
        index, j, g, _, _, xi, offsets = self._locate(p, r)
        lower, widths = self._widths(g)
        a1, bk = self.levels[0], 1 - self.levels[-1]
        left = a1 * torch.exp((r - offsets[..., 0]).clamp(max=0) / p["left_scale"])
        right = 1 - bk * torch.exp(-(r - offsets[..., -1]).clamp(min=0) / p["right_scale"])
        inside = _gather(lower, j) + _gather(widths, j) * xi
        k = self.num_knots
        return torch.where(index == 0, left, torch.where(index == k, right, inside))

    # ------------------------------------------------------------------ quantiles

    def _piece_value(
        self, p: Params, offsets: Tensor, d0: Tensor, d1: Tensor, i: int, xi: float
    ) -> Tensor:
        """Return ``Q - loc`` at share ``xi`` of piece ``i``, from the knot nearer to ``loc``."""
        g = p["gaps"][..., i]
        x = torch.as_tensor(xi, dtype=g.dtype, device=g.device)
        up, down = _rq(d0[..., i], d1[..., i], x)
        lo, hi = offsets[..., i], offsets[..., i + 1]
        if i < self._anchor:
            return torch.maximum(hi - g * down, lo)
        return torch.minimum(lo + g * up, hi)

    def _quantiles(self, p: Params, levels: list[float]) -> Tensor:
        offsets = self._offsets(p["gaps"])
        d0, d1 = self._derivatives(p)
        knots = self.levels
        values: dict[int, Tensor] = {}
        below: Tensor | None = None
        # In increasing level, each value at least the one below it: the rational pieces
        # can round a flat stretch one ulp backwards, and served levels must not cross.
        for n in sorted(range(len(levels)), key=lambda m: levels[m]):
            q = levels[n]
            # The piece of a served level is known here, so the graph holds no comparison.
            if q < knots[0]:
                value = offsets[..., 0] + p["left_scale"] * math.log(q / knots[0])
            elif q > knots[-1]:
                tail = math.log1p(-q) - math.log1p(-knots[-1])
                value = offsets[..., -1] - p["right_scale"] * tail
            else:
                i = max(j for j in range(self.num_knots - 1) if knots[j] <= q)
                share = (q - knots[i]) / (knots[i + 1] - knots[i])
                value = self._piece_value(p, offsets, d0, d1, i, share)
            below = value if below is None else torch.maximum(value, below)
            values[n] = below
        return torch.stack([p["loc"] + values[n] for n in range(len(levels))], -1)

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
        d0, d1 = self._derivatives(p)
        lower, widths = self._widths(gaps)
        k = self.num_knots
        a1, bk = self.levels[0], 1 - self.levels[-1]
        knots = torch.tensor(self.levels, dtype=noise.dtype, device=noise.device)
        index = (noise[..., None] >= knots).sum(-1, keepdim=True)
        j = (index - 1).clamp(0, k - 2)
        xi = ((noise - _gather(lower, j)) / _gather(widths, j)).clamp(0.0, 1.0)
        g = _gather(gaps, j)
        up, down = _rq(_gather(d0, j), _gather(d1, j), xi)
        below = j < self._anchor
        lo, hi = _gather(offsets[..., :-1], j), _gather(offsets[..., 1:], j)
        inside = torch.where(
            below[..., 0], torch.maximum(hi - g * down, lo), torch.minimum(lo + g * up, hi)
        )
        left = offsets[..., 0] + p["left_scale"] * torch.log(noise.clamp(max=a1) / a1)
        right = offsets[..., -1] - p["right_scale"] * torch.log((1 - noise).clamp(max=bk) / bk)
        index = index[..., 0]
        value = torch.where(index == 0, left, torch.where(index == k, right, inside))
        return p["loc"] + value

    # ------------------------------------------------------------------ moments

    def _piece_moments(
        self, p: Params
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, dict[str, Tensor]]:
        """Return ``offsets``, ``d0``, ``d1``, ``A``, ``r``, ``Delta`` and the bin integrals."""
        offsets = self._offsets(p["gaps"])
        d0, d1 = self._derivatives(p)
        a, r, delta, f = _bin_integrals(d0, d1)
        return offsets, d0, d1, a, r, delta, f

    def _mean_offset(
        self, p: Params, offsets: Tensor, a: Tensor, delta: Tensor, f: dict[str, Tensor]
    ) -> Tensor:
        """Return the mean minus ``loc``: ``E R = 1/2 + Delta P/(4A)`` in every piece."""
        gaps = p["gaps"]
        _, widths = self._widths(gaps)
        a1, bk = self.levels[0], 1 - self.levels[-1]
        mid = (widths * (offsets[..., :-1] + gaps * (0.5 + delta * f["P"] / (4 * a)))).sum(-1)
        left = a1 * (offsets[..., 0] - p["left_scale"])
        return left + mid + bk * (offsets[..., -1] + p["right_scale"])

    def _mean(self, p: Params) -> Tensor:
        offsets, _, _, a, _, delta, f = self._piece_moments(p)
        return p["loc"] + self._mean_offset(p, offsets, a, delta, f)

    def _stddev(self, p: Params) -> Tensor:
        gaps, s_l, s_r = p["gaps"], p["left_scale"], p["right_scale"]
        offsets, _, _, a, _, delta, f = self._piece_moments(p)
        m = self._mean_offset(p, offsets, a, delta, f)
        _, widths = self._widths(gaps)
        a1, bk = self.levels[0], 1 - self.levels[-1]
        # Around the mean, piece by piece: (c + g (R - 1/2))^2 with c the middle of the
        # piece minus the mean, and int (R - 1/2)^2 = (4 M12 + Delta^2 T)/(16 A^2).
        c = offsets[..., :-1] + gaps / 2 - m[..., None]
        cross = 2 * c * gaps * delta * f["P"] / (4 * a)
        square = gaps * gaps * (4 * f["M12"] + delta * delta * f["T"]) / (16 * a * a)
        mid = (widths * (c * c + cross + square)).sum(-1)
        left = a1 * ((offsets[..., 0] - s_l - m) ** 2 + s_l * s_l)
        right = bk * ((offsets[..., -1] + s_r - m) ** 2 + s_r * s_r)
        return torch.sqrt((left + mid + right).clamp(min=0))

    def _entropy(self, p: Params) -> Tensor:
        # int log Q' da: per piece w (log s + int log R'), int log R' = -log A + J - 2 L,
        # J = 1/2 int log(1 + b u + r u^2) du of the numerator; exponential tails.
        gaps = p["gaps"]
        _, d0, d1, a, r, delta, f = self._piece_moments(p)
        _, widths = self._widths(gaps)
        log_a = torch.log(a)
        b = -delta / a
        j = _half_log_quadratic(b, r, torch.log(d0) - log_a, torch.log(d1) - log_a)
        piece = torch.log(gaps) - torch.log(widths) - log_a + j - 2 * f["L"]
        a1, bk = self.levels[0], 1 - self.levels[-1]
        left = a1 * (1 + torch.log(p["left_scale"]) - math.log(a1))
        right = bk * (1 + torch.log(p["right_scale"]) - math.log(bk))
        return left + (widths * piece).sum(-1) + right

    # ------------------------------------------------------------------ tails and score

    def _piece_excess(self, p: Params, k: Tensor, upper: bool) -> Tensor:
        """Return ``E[(Y - k)+]`` (``upper``) or ``E[(k - Y)+]`` piece by piece.

        A piece of mass ``w`` over ``[o, o + g]`` adds ``w ((o - r)+ + g int_xi^1 (R - rho))``
        above ``r = k - loc``, ``rho`` the share of the gap below ``r`` and ``xi`` its share
        in level; the deficit is the mirror, the piece reflected with its derivatives
        swapped. The tails are those of :class:`IndependentSplineQuantile`.
        """
        gaps, s_l, s_r = p["gaps"], p["left_scale"], p["right_scale"]
        offsets = self._offsets(gaps)
        d0, d1 = self._derivatives(p)
        _, widths = self._widths(gaps)
        a1, bk = self.levels[0], 1 - self.levels[-1]
        r = k - p["loc"]
        rho = ((r[..., None] - offsets[..., :-1]) / gaps).clamp(0.0, 1.0)
        xi = _inverse(d0, d1, rho)
        lo, hi = offsets[..., 0], offsets[..., -1]
        if upper:
            part = (_upper_partial(d0, d1, xi) - rho * (1 - xi)).clamp(min=0)
            mid = (offsets[..., :-1] - r[..., None]).clamp(min=0) + gaps * part
            right = bk * ((hi - r).clamp(min=0) + s_r * torch.exp(-(r - hi).clamp(min=0) / s_r))
            left = a1 * s_l * expm1_plus((lo - r).clamp(min=0) / s_l)
        else:
            part = (_upper_partial(d1, d0, 1 - xi) - (1 - rho) * xi).clamp(min=0)
            mid = (r[..., None] - offsets[..., 1:]).clamp(min=0) + gaps * part
            left = a1 * ((r - lo).clamp(min=0) + s_l * torch.exp(-(lo - r).clamp(min=0) / s_l))
            right = bk * s_r * expm1_plus((r - hi).clamp(min=0) / s_r)
        return left + (widths * mid).sum(-1) + right

    def _expected_excess(self, p: Params, k: Tensor) -> Tensor:
        return self._piece_excess(p, k, upper=True)

    def _expected_deficit(self, p: Params, k: Tensor) -> Tensor:
        return self._piece_excess(p, k, upper=False)

    def _tail_means(self, p: Params, levels: list[float], upper: bool) -> Tensor:
        # Rockafellar and Uryasev at the closed-form quantile, the pieces on the last axis.
        q = self._quantiles(p, levels)
        pieces = ("gaps", "derivative_ratios")
        expand = {n: v[..., None, :] if n in pieces else v[..., None] for n, v in p.items()}
        inv = [1 / (1 - lv) if upper else 1 / lv for lv in levels]
        mass = torch.tensor(inv, dtype=q.dtype, device=q.device)
        if upper:
            return q + self._piece_excess(expand, q, upper=True) * mass
        return q - self._piece_excess(expand, q, upper=False) * mass

    def _gini(self, p: Params) -> Tensor:
        """Return ``E|Y - Y'|/2 = int_0^1 (2a - 1) Q(a) da``, piece by piece and per tail."""
        gaps, s_l, s_r = p["gaps"], p["left_scale"], p["right_scale"]
        offsets, _, _, a, _, delta, f = self._piece_moments(p)
        lower, widths = self._widths(gaps)
        o = offsets[..., :-1]
        mean_r = 0.5 + delta * f["P"] / (4 * a)
        # int xi R dxi = 1/4 + M11/(4A) + Delta P/(8A)
        first_r = 0.25 + f["M11"] / (4 * a) + delta * f["P"] / (8 * a)
        mid = widths * ((2 * lower - 1) * (o + gaps * mean_r) + widths * (o + 2 * gaps * first_r))
        a1, bk = self.levels[0], 1 - self.levels[-1]
        left = offsets[..., 0] * a1 * (a1 - 1) + s_l * a1 * (1 - a1 / 2)
        right = offsets[..., -1] * bk * (1 - bk) + s_r * bk * (1 - bk / 2)
        return left + mid.sum(-1) + right

    def _crps(self, p: Params, y: Tensor) -> Tensor:
        # E|Y - y| - E|Y - Y'|/2, the first as the excess plus the deficit at y.
        spread = self._piece_excess(p, y, upper=True) + self._piece_excess(p, y, upper=False)
        return (spread - self._gini(p)).clamp(min=0)
