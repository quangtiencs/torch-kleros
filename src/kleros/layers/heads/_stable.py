"""Numerics of the alpha-stable distribution in Nolan's S0 parameterisation (design 0028).

The standard distribution ``S0(alpha, beta, 1, 0)`` has no closed-form density except for
``alpha = 2``, 1 and 1/2. This module computes, on ``z = (y - loc) / scale``:

- ``standard_log_prob`` and ``standard_tails``: Nolan's integral over an angle [1], rewritten
  so that it stays accurate and continuous through ``alpha = 1`` and near ``alpha = 2``
  (section "The integral"), and a second-order expansion around the Cauchy distribution
  where both ``alpha - 1`` and ``beta`` are small (section "Near Cauchy");
- ``standard_quantiles``: float64 roots of the cdf, for the constants of ``quantiles``;
- ``standard_sample``: the Chambers-Mallows-Stuck sampler [2, 3], rewritten in the same
  variables so that it is continuous through ``alpha = 1``;
- ``mcculloch``: McCulloch's quantile estimator of ``alpha`` and ``beta`` [4], with its
  table computed from ``standard_quantiles``.

References
----------
[1] Nolan, J. P. (1997). Numerical calculation of stable densities and distribution
    functions. Communications in Statistics. Stochastic Models, 13(4), 759-774.
[2] Chambers, J. M., Mallows, C. L. and Stuck, B. W. (1976). A method for simulating
    stable random variables. JASA, 71(354), 340-344.
[3] Weron, R. (1996). On the Chambers-Mallows-Stuck method for simulating skewed stable
    random variables. Statistics & Probability Letters, 28(2), 165-171.
[4] McCulloch, J. H. (1986). Simple consistent estimators of stable distribution
    parameters. Communications in Statistics. Simulation and Computation, 15(4),
    1109-1136.
"""

import functools
import math
from collections.abc import Callable, Sequence

import torch
from torch import Tensor

PI = math.pi
EULER_GAMMA = 0.5772156649015329

# ---------------------------------------------------------------- the integral
#
# For x on the side of zeta = -beta tan(pi alpha / 2) where the integral is taken (the other
# side by the reflection f(x; alpha, beta) = f(-x; alpha, -beta)), Nolan's formula is
#
#     f(x) = alpha / (pi |x - zeta| |alpha - 1|) * integral of e^(u - e^u) d(theta),
#     u(theta) = log(|x - zeta|^(alpha / (alpha - 1)) V(theta)),  -theta0 < theta < pi/2.
#
# With eps = alpha - 1, P = beta eps tan(pi alpha / 2) (smooth through alpha = 1, where it is
# -2 beta / pi) and pre = eps x + P, the factor in front is alpha / (pi |pre|), and
#
#     u = (alpha / eps) log R + log(cos(alpha theta0 + eps theta) / cos(alpha theta0))
#                             - log cos(theta),
#     R = pre cos(theta) / (eps D),  eps D = s_eps sqrt(eps^2 + P^2) sin(alpha (theta + theta0)).
#
# R = 1 + r with r = eps N / (eps D), N = x cos(theta) - sin(alpha theta) + P (cos theta -
# cos alpha theta) / eps, so (alpha / eps) log R = alpha (N / (eps D)) log1p(r) / r has a
# finite limit at eps = 0. Every angle is computed from its remainder to the nearest end of
# the interval, phi = pi/2 - theta and psi = theta + theta0, through constants computed with
# atan2 from exact factors (setup), so that nothing cancels at either end.
#
# u increases (eps > 0) or decreases (eps < 0) along theta. The integral is split where u
# crosses _LEVELS, found by bisection in s = log(phi / psi), and at the fixed points _FIXED in
# s; each piece takes _NODES Gauss-Legendre nodes in s, or in phi (psi) for a piece that
# reaches an end, where u can tend to a constant.

_LEVELS = (-36.0, -20.0, -10.0, -4.0, -1.5, 0.0, 1.0, 2.0, 2.9, 3.7)
_FIXED = (-16.0, -8.0, -4.0, -2.0, 0.0, 2.0, 4.0, 8.0, 16.0)
# Gauss-Legendre nodes per piece: in float64, 12 leave 1e-9 near alpha = 2 and 16 leave 1e-12.
_NODES = {torch.float32: 8, torch.float64: 16}
_STEPS = 40
# The ends of s: phi / psi = e^(+-S) still has a representable remainder.
_S_END = {torch.float32: 87.0, torch.float64: 700.0}
# Below these rho = |(alpha - 1) + 2i beta / pi|, the expansion around Cauchy replaces the
# integral: for the log density, where float32 loses 6e-8 (1 + |z|) / rho to the spike of
# width rho that the integrand becomes; for the cdf, which keeps its accuracy, only where the
# expansion is exact to rounding.
_CAUCHY_LOG_PROB = {torch.float32: 1e-2, torch.float64: 3e-4}
_CAUCHY_CDF = 1e-4


# The lower half of the nodes of n-point Gauss-Legendre on [0, 1] and their weights, from
# numpy.polynomial.legendre.leggauss(n) mapped by (x + 1) / 2 and w / 2, written with repr:
# constants, so that no package beyond torch is needed. The upper half is the mirror
# 1 - x with the same weights, which leggauss gives to the last bit; a test checks both.
_GAUSS_LEGENDRE_HALF = {
    8: (
        (0.019855071751231912, 0.05061426814518826),
        (0.10166676129318664, 0.11119051722668723),
        (0.2372337950418355, 0.15685332293894358),
        (0.40828267875217505, 0.1813418916891809),
    ),
    16: (
        (0.005299532504175031, 0.013576229705877027),
        (0.0277124884633837, 0.031126761969323805),
        (0.06718439880608418, 0.0475792558412465),
        (0.12229779582249845, 0.06231448562776697),
        (0.19106187779867811, 0.07479799440828833),
        (0.2709916111713863, 0.08457825969750131),
        (0.35919822461037054, 0.0913017075224618),
        (0.4524937450811813, 0.09472530522753429),
    ),
}


def _gauss_legendre(n: int) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Return the nodes and weights of ``n``-point Gauss-Legendre on ``[0, 1]``, in Python."""
    half = _GAUSS_LEGENDRE_HALF[n]
    x = tuple(v for v, _ in half) + tuple(1 - v for v, _ in reversed(half))
    w = tuple(v for _, v in half) + tuple(v for _, v in reversed(half))
    return x, w


_GAUSS_LEGENDRE = {dt: _gauss_legendre(n) for dt, n in _NODES.items()}


def _small(fn: Callable[[Tensor], Tensor], series: Callable[[Tensor], Tensor], x: Tensor) -> Tensor:
    """Return ``fn(x)``, or ``series(x)`` where ``|x| < 1e-4``; neither sees the other's x."""
    small = x.abs() < 1e-4
    safe = torch.where(small, torch.ones_like(x), x)
    return torch.where(small, series(x), fn(safe))


def _tcot(t: Tensor) -> Tensor:
    """``t / tan(t)``, 1 at 0."""
    return _small(lambda t: t / torch.tan(t), lambda t: 1 - t * t / 3, t)


def _sinc(w: Tensor) -> Tensor:
    """``sin(w) / w``, 1 at 0."""
    return _small(lambda w: torch.sin(w) / w, lambda w: 1 - w * w / 6, w)


def _log1p_ratio(r: Tensor) -> Tensor:
    """``log1p(r) / r``, 1 at 0."""
    return _small(lambda r: torch.log1p(r) / r, lambda r: 1 - r / 2 + r * r / 3, r)


def _exprel(t: Tensor) -> Tensor:
    """``expm1(t) / t``, 1 at 0."""
    return _small(lambda t: torch.expm1(t) / t, lambda t: 1 + t / 2 + t * t / 6, t)


def _eps_constants(alpha: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Return ``eps``, ``cos(pi eps / 2)``, ``sin(pi eps / 2)`` and ``eps tan(pi alpha / 2)``.

    ``eps = alpha - 1``, with 0 replaced by the smallest normal's square root on the side of
    ``alpha < 1``. Above ``eps = 1/2`` the two trigonometric values come from ``2 - alpha``,
    so that they keep their digits near ``alpha = 2``.
    """
    tiny = torch.finfo(alpha.dtype).tiny ** 0.5
    eps = alpha - 1
    # A shift, not a replacement, so that the gradient in alpha stays 1 at alpha = 1.
    eps = eps + torch.where(eps == 0, torch.full_like(eps, -tiny), torch.zeros_like(eps))
    high = eps > 0.5
    t = torch.where(high, PI * (1 - eps) / 2, PI * eps / 2)
    c = torch.where(high, torch.sin(t), torch.cos(t))
    s = torch.where(high, torch.cos(t), torch.sin(t))
    s_safe = torch.where(high, s, torch.ones_like(s))
    k = torch.where(high, -eps * c / s_safe, -(2 / PI) * _tcot(PI * eps / 2))
    return eps, c, s, k


def _setup(alpha: Tensor, beta: Tensor, z: Tensor) -> dict[str, Tensor]:
    """Return the constants of the integral at ``z``, in the frame where it is taken."""
    eps, c, s, k = _eps_constants(alpha)
    s_eps = torch.where(eps > 0, 1.0, -1.0).to(z.dtype)
    ae = eps.abs()
    # The integral is over theta on the side of zeta that contains z; the other side is
    # its reflection, (z, beta) -> (-z, -beta).
    sigma = torch.where((z * eps + beta * k) * s_eps >= 0, 1.0, -1.0).to(z.dtype)
    bt, zt = sigma * beta, sigma * z
    P = bt * k
    x_g = ae * s + s_eps * bt * k * c
    y_p = ae * c * (1 + bt)
    g = torch.atan2(y_p, x_g)  # pi - alpha W
    a_w = torch.atan2(y_p, -x_g)  # alpha W, W = pi/2 + theta0
    a_d0 = torch.atan2(ae * c * (1 - bt), -ae * s + s_eps * bt * k * c)  # alpha (pi/2 - theta0)
    th0 = torch.atan2(P * s_eps, ae) / alpha
    big = torch.maximum(P.abs(), ae)
    small = torch.minimum(P.abs(), ae)
    log_hyp = torch.log(big / ae) + 0.5 * torch.log1p((small / big) ** 2)
    pre = eps * zt + P
    # z = zeta: the limit, from a point that moves f by eps^2 and whose integrand the ends
    # s = +-_S_END still contain (from the smallest normal, float64 loses 1e-8).
    floor = torch.finfo(z.dtype).eps ** 2
    pre = torch.where(pre.abs() < floor, s_eps * floor, pre)
    return {
        "sigma": sigma,
        "alpha": alpha,
        "eps": eps,
        "s_eps": s_eps,
        "ae": ae,
        "P": P,
        "z": zt,
        "g": g,
        "aW": a_w,
        "W": a_w / alpha,
        "d0": a_d0 / alpha,
        "th0": th0,
        "log_hyp": log_hyp,
        "pre": pre,
    }


def _u(c: dict[str, Tensor], phi: Tensor, psi: Tensor) -> Tensor:
    """Return ``u`` at ``theta = pi/2 - phi = psi - theta0``, both remainders given."""
    alpha, eps, P, z = c["alpha"], c["eps"], c["P"], c["z"]
    g, W, d0, th0 = c["g"], c["W"], c["d0"], c["th0"]
    cos_t = torch.where(phi <= PI / 2, torch.sin(phi), torch.sin(psi + d0))
    a_psi = alpha * psi
    sin_apsi = torch.where(a_psi <= PI / 2, torch.sin(a_psi), torch.sin(g + alpha * phi))
    # cos(alpha theta0 + eps theta) = sin(v), v = g + eps phi = d0 - eps psi, and
    # pi - v = alpha W - eps phi = W + eps psi: the remainder that is smaller.
    pos = eps > 0
    v = torch.where(pos, g + eps * phi, d0 - eps * psi)
    w = torch.where(pos, W + eps * psi, c["aW"] - eps * phi)
    sin_v = torch.where(v <= PI / 2, torch.sin(v), torch.sin(w))
    d_eps = c["s_eps"] * torch.sqrt(eps * eps + P * P) * sin_apsi
    near_end = phi <= psi
    theta = torch.where(near_end, PI / 2 - phi, psi - th0)
    diff = torch.sin((1 + alpha) * theta / 2) * theta * _sinc(eps * theta / 2)
    sin_at = torch.where(
        near_end, torch.sin(PI * (1 - eps) / 2 + alpha * phi), torch.sin(a_psi - alpha * th0)
    )
    t1, t2, t3 = z * cos_t, sin_at, P * diff
    # log1p(r) where r carries its digits; log R directly where N cancels or R is far from 1.
    # Each branch divides by d_eps only where it is used: near the ends d_eps underflows
    # in float32, and 1 / d_eps^2 in a gradient of an unused branch would give 0 * inf.
    digits = (t1.abs() + t2.abs() + t3.abs()) * c["ae"] < 4 * d_eps.abs()
    r_eps = (t1 - t2 + t3) / torch.where(digits, d_eps, torch.ones_like(d_eps))
    r = eps * r_eps
    use_r = digits & (r > -0.5) & (r < 1)
    tiny = torch.finfo(d_eps.dtype).tiny
    log_d = torch.log(torch.where(use_r, torch.ones_like(d_eps), d_eps.abs().clamp_min(tiny)))
    log_r = torch.log(c["pre"].abs()) + torch.log(cos_t) - log_d
    log_r = torch.where(use_r, torch.zeros_like(log_r), log_r)  # log_r / eps is unused there
    log_term = torch.where(
        use_r, r_eps * _log1p_ratio(torch.where(use_r, r, torch.zeros_like(r))), log_r / eps
    )
    # log(cos(alpha theta0 + eps theta) / cos(alpha theta0)): from the remainder v, or, where
    # |eps| < |P| and nothing cancels, as cos(eps theta) - P theta sinc(eps theta), whose
    # terms have no 1 / eps: log_hyp and log(sin v) diverge as log|eps| as eps goes to 0,
    # and their gradients as 1 / eps, which cancel only to rounding. The difference cancels
    # only near an end of the interval with |beta| near 1, where v keeps the digits.
    cos_e, p_term = torch.cos(eps * theta), P * theta * _sinc(eps * theta)
    inner = cos_e - p_term
    by_eps = (c["ae"] < P.abs()) & (inner.abs() > (cos_e.abs() + p_term.abs()) / 2)
    inner = torch.where(by_eps, inner, torch.ones_like(inner))
    log_v = torch.where(by_eps, torch.log(inner), c["log_hyp"] + torch.log(sin_v))
    return alpha * log_term + log_v - torch.log(cos_t)


def _breakpoints(c: dict[str, Tensor], end: float) -> Tensor:
    """Return the sorted points in ``s`` that split the integral, ``[..., pieces + 1]``."""
    z = c["z"]
    levels = torch.tensor(_LEVELS, dtype=z.dtype, device=z.device)
    rising = (c["eps"] > 0)[..., None]
    # In increasing s, u crosses the levels in increasing order where it rises: no sort.
    levels = torch.where(rising, levels, levels.flip(-1))
    shape = z.shape + (len(_LEVELS),)
    lo = torch.full(shape, -end, dtype=z.dtype, device=z.device)
    hi = torch.full(shape, end, dtype=z.dtype, device=z.device)
    cc = {n: v[..., None] for n, v in c.items()}
    for _ in range(_STEPS):
        mid = (lo + hi) / 2
        u = _u(cc, cc["W"] * torch.sigmoid(mid), cc["W"] * torch.sigmoid(-mid))
        left = torch.where(rising, u > levels, ~(u > levels))
        hi = torch.where(left, mid, hi)
        lo = torch.where(left, lo, mid)
    b = (lo + hi) / 2
    # A level that u never crosses sits on an end, where its piece is empty.
    b = torch.where(b > end - 1, end, torch.where(b < 1 - end, -end, b))
    fixed = torch.tensor(_FIXED, dtype=z.dtype, device=z.device).expand(z.shape + (len(_FIXED),))
    ends = torch.full(z.shape + (1,), end, dtype=z.dtype, device=z.device)
    return torch.sort(torch.cat([-ends, b, fixed, ends], -1), -1).values


def _nodes(
    c: dict[str, Tensor], b: Tensor, end: float
) -> tuple[dict[str, Tensor], Tensor, Tensor, Tensor]:
    """Return the constants, ``phi``, ``psi`` and the log weights of every node."""
    gl_x, gl_w = _GAUSS_LEGENDRE[b.dtype]
    x = torch.tensor(gl_x, dtype=b.dtype, device=b.device)
    w = torch.tensor(gl_w, dtype=b.dtype, device=b.device)
    a_, b_ = b[..., :-1, None], b[..., 1:, None]
    cc = {k: v[..., None, None] for k, v in c.items()}
    W = cc["W"]
    s = a_ + (b_ - a_) * x
    phi, psi = W * torch.sigmoid(s), W * torch.sigmoid(-s)
    # d(theta) = phi psi / W ds; an empty piece gets the weight of a zero width.
    width = torch.where(b_ > a_, b_ - a_, torch.ones_like(a_))
    lw = torch.log(w) + torch.log(width) + torch.log(phi) + torch.log(psi) - torch.log(W)
    # A piece that reaches an end is linear in the remainder at that end.
    left, right = a_ == -end, b_ == end
    both = left & right
    phi_b, psi_a = W * torch.sigmoid(b_), W * torch.sigmoid(-a_)
    phi_l, psi_r = phi_b * x, psi_a * x
    phi = torch.where(both, W * x, torch.where(left, phi_l, torch.where(right, W - psi_r, phi)))
    psi = torch.where(
        both, W * (1 - x), torch.where(left, W - phi_l, torch.where(right, psi_r, psi))
    )
    lw = torch.where(
        both,
        torch.log(W * w),
        torch.where(left, torch.log(phi_b * w), torch.where(right, torch.log(psi_a * w), lw)),
    )
    # An empty piece: a harmless node without weight, so that no gradient is 0 * inf.
    empty = b_ <= a_
    phi = torch.where(empty, W / 2, phi)
    psi = torch.where(empty, W / 2, psi)
    lw = torch.where(empty, -torch.inf, lw)
    return cc, phi, psi, lw


def _integral_u(alpha: Tensor, beta: Tensor, z: Tensor) -> tuple[dict[str, Tensor], Tensor, Tensor]:
    """Return the constants, ``u`` and the log weights at the nodes of the integral."""
    end = _S_END[z.dtype]
    c = _setup(alpha, beta, z)
    with torch.no_grad():
        b = _breakpoints({k: v.detach() for k, v in c.items()}, end)
    cc, phi, psi, lw = _nodes(c, b, end)
    # e^u beyond the float range contributes nothing; the clamp keeps its gradient finite.
    u = _u(cc, phi, psi).clamp(max=math.log(torch.finfo(z.dtype).max) - 1)
    return c, u, lw


def _integral_log_prob(alpha: Tensor, beta: Tensor, z: Tensor) -> Tensor:
    c, u, lw = _integral_u(alpha, beta, z)
    terms = u - torch.exp(u) + lw
    terms = torch.where(torch.isnan(terms), -torch.inf, terms)
    log_integral = torch.logsumexp(terms.flatten(-2), -1)
    return torch.log(c["alpha"] / PI) - torch.log(c["pre"].abs()) + log_integral


def _integral_tails(alpha: Tensor, beta: Tensor, z: Tensor) -> tuple[Tensor, Tensor]:
    c, u, lw = _integral_u(alpha, beta, z)
    eu = torch.exp(u)
    weight = torch.exp(lw)
    # i0 + i1 = W: each from its own integrand, the smaller one kept and the other from it.
    i0 = torch.nan_to_num(torch.exp(-eu) * weight).flatten(-2).sum(-1)
    i1 = torch.nan_to_num(-torch.expm1(-eu) * weight).flatten(-2).sum(-1)
    first = i0 <= i1
    W = c["W"]
    i0, i1 = torch.where(first, i0, W - i1), torch.where(first, W - i0, i1)
    pos = c["eps"] > 0
    upper = torch.where(pos, i0, i1) / PI
    lower = (c["d0"] + torch.where(pos, i1, i0)) / PI
    reflected = c["sigma"] < 0
    return torch.where(reflected, upper, lower), torch.where(reflected, lower, upper)


# ---------------------------------------------------------------- near Cauchy
#
# log phi(t) = -t^alpha + i beta tan(pi alpha / 2) (t^alpha - t) for t > 0 (S0). With
# kappa = eps + i gamma, gamma = 2 beta / pi, to second order in (eps, beta):
#     phi(t) e^(-itx) = e^(-st) (1 - kappa t L - eps kappa t L^2 / 2 + kappa^2 t^2 L^2 / 2),
# L = log t, s = 1 + ix. The integrals J(n, m) = int t^n L^m e^(-st) dt are
# Gamma(n + 1) s^-(n + 1) times (psi(n + 1) - log s) for m = 1 and
# (psi(n + 1) - log s)^2 + psi'(n + 1) for m = 2, so that
#     f = Re[J00 - kappa J11 - eps kappa J12 / 2 + kappa^2 J22 / 2] / pi,
#     F = 1/2 + atan(x) / pi - Im[-kappa J01 - eps kappa J02 / 2 + kappa^2 J12 / 2] / pi.
# The log density is log f0 + d1 + d2 - d1^2 / 2 with d = f / f0, J / f0 having the factors
# e^(-2iw) and e^(-3iw) / |s|, w = atan(x): bounded for every x.

_PSI = (-EULER_GAMMA, 1 - EULER_GAMMA, 1.5 - EULER_GAMMA)  # digamma(1), (2), (3)
_TRIGAMMA = (PI**2 / 6, PI**2 / 6 - 1, PI**2 / 6 - 1.25)  # trigamma(1), (2), (3)


def _cmul(a: tuple[Tensor, Tensor], b: tuple[Tensor, Tensor]) -> tuple[Tensor, Tensor]:
    return a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]


def _cauchy_parts(
    eps: Tensor, beta: Tensor, z: Tensor
) -> tuple[tuple[Tensor, Tensor], Tensor, Tensor, Tensor]:
    """Return ``kappa``, ``log |s|``, ``w = atan(z)`` and ``|s|``."""
    gamma = (2 / PI) * beta
    abs_s = torch.hypot(torch.ones_like(z), z)
    return (eps, gamma), torch.log(abs_s), torch.atan(z), abs_s


def _cauchy_log_prob(eps: Tensor, beta: Tensor, z: Tensor) -> Tensor:
    kappa, ell, w, abs_s = _cauchy_parts(eps, beta, z)
    a2 = (_PSI[1] - ell, -w)  # psi(2) - log s
    a3 = (_PSI[2] - ell, -w)
    e2 = (torch.cos(2 * w), -torch.sin(2 * w))
    e3 = (torch.cos(3 * w) / abs_s, -torch.sin(3 * w) / abs_s)
    d1 = -_cmul(_cmul(kappa, a2), e2)[0]
    sq2 = _cmul(a2, a2)
    sq3 = _cmul(a3, a3)
    j12 = _cmul((sq2[0] + _TRIGAMMA[1], sq2[1]), e2)
    j22 = _cmul((sq3[0] + _TRIGAMMA[2], sq3[1]), e3)
    ek = (eps * kappa[0] / 2, eps * kappa[1] / 2)
    kk = _cmul(kappa, kappa)
    d2 = -_cmul(ek, j12)[0] + _cmul(kk, j22)[0]
    return -math.log(PI) - 2 * ell + d1 + d2 - d1 * d1 / 2


def _cauchy_tails(eps: Tensor, beta: Tensor, z: Tensor) -> tuple[Tensor, Tensor]:
    kappa, ell, w, abs_s = _cauchy_parts(eps, beta, z)
    a1 = (_PSI[0] - ell, -w)
    a2 = (_PSI[1] - ell, -w)
    inv_s = (torch.cos(w) / abs_s, -torch.sin(w) / abs_s)
    inv_s2 = (torch.cos(2 * w) / abs_s**2, -torch.sin(2 * w) / abs_s**2)
    j01 = _cmul(a1, inv_s)
    sq1 = _cmul(a1, a1)
    sq2 = _cmul(a2, a2)
    j02 = _cmul((sq1[0] + _TRIGAMMA[0], sq1[1]), inv_s)
    j12 = _cmul((sq2[0] + _TRIGAMMA[1], sq2[1]), inv_s2)
    ek = (eps * kappa[0] / 2, eps * kappa[1] / 2)
    kk = _cmul(kappa, kappa)
    im = -_cmul(kappa, j01)[1] - _cmul(ek, j02)[1] + _cmul(kk, j12)[1] / 2
    g = -im / PI
    one = torch.ones_like(z)
    lower = torch.atan2(one, -z) / PI + g
    upper = torch.atan2(one, z) / PI - g
    return lower, upper


# ---------------------------------------------------------------- the standard distribution


def _broadcast(*tensors: Tensor) -> tuple[Tensor, ...]:
    return tuple(torch.broadcast_tensors(*tensors))  # type: ignore[no-untyped-call]


def _rho(alpha: Tensor, beta: Tensor) -> Tensor:
    return torch.hypot(alpha - 1, (2 / PI) * beta)


def _split(
    alpha: Tensor, beta: Tensor, z: Tensor, near: Tensor
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Return the inputs of the integral and of the expansion, each harmless for the other.

    Non-finite ``z`` goes to 0 in both; the caller sets the limits there.
    """
    z = torch.where(torch.isfinite(z), z, torch.zeros_like(z))
    a_int = torch.where(near, torch.full_like(alpha, 1.5), alpha)
    b_int = torch.where(near, torch.zeros_like(beta), beta)
    e_exp = torch.where(near, alpha - 1, torch.zeros_like(alpha))
    b_exp = torch.where(near, beta, torch.zeros_like(beta))
    return a_int, b_int, e_exp, b_exp, z


def standard_log_prob(alpha: Tensor, beta: Tensor, z: Tensor) -> Tensor:
    """Return ``log f(z)`` of ``S0(alpha, beta, 1, 0)``; ``-inf`` at infinite ``z``."""
    alpha, beta, z = _broadcast(alpha, beta, z)
    near = _rho(alpha, beta) < _CAUCHY_LOG_PROB[z.dtype]
    a_int, b_int, e_exp, b_exp, z_safe = _split(alpha, beta, z, near)
    lp = torch.where(
        near, _cauchy_log_prob(e_exp, b_exp, z_safe), _integral_log_prob(a_int, b_int, z_safe)
    )
    return torch.where(torch.isinf(z), -torch.inf, lp)


def standard_tails(alpha: Tensor, beta: Tensor, z: Tensor) -> tuple[Tensor, Tensor]:
    """Return ``F(z)`` and ``1 - F(z)`` of ``S0(alpha, beta, 1, 0)``, each computed directly."""
    alpha, beta, z = _broadcast(alpha, beta, z)
    near = _rho(alpha, beta) < _CAUCHY_CDF
    a_int, b_int, e_exp, b_exp, z_safe = _split(alpha, beta, z, near)
    lo_i, up_i = _integral_tails(a_int, b_int, z_safe)
    lo_c, up_c = _cauchy_tails(e_exp, b_exp, z_safe)
    lower = torch.where(near, lo_c, lo_i).clamp(0, 1)
    upper = torch.where(near, up_c, up_i).clamp(0, 1)
    lower = torch.where(z == torch.inf, 1.0, torch.where(z == -torch.inf, 0.0, lower))
    upper = torch.where(z == torch.inf, 0.0, torch.where(z == -torch.inf, 1.0, upper))
    return lower, upper


# ---------------------------------------------------------------- sampling
#
# The Chambers-Mallows-Stuck sample in S1 is (sin(alpha U) + T cos(alpha U)) / cos(U) * e^(eps L)
# with T = beta tan(pi alpha / 2) = P / eps and
#     L = (log W + log cos U - log(cos(eps U) - T sin(eps U))) / alpha,
# U ~ U(-pi/2, pi/2) and W ~ Exp(1). In S0 it is shifted by -T, which cancels it near alpha = 1:
#     X = (e^(eps L) sin(alpha U) + P (L exprel(eps L) cos(alpha U)
#          - sin((1 + alpha) U / 2) U sinc(eps U / 2))) / cos U,
# with T sin(eps U) = P U sinc(eps U): no division by eps is left.


def standard_sample(alpha: Tensor, beta: Tensor, u: Tensor, w: Tensor) -> Tensor:
    """Return ``S0(alpha, beta, 1, 0)`` draws from ``u ~ U(0, 1)`` (open) and ``w ~ Exp(1)``."""
    eps, _, _, k = _eps_constants(alpha)
    eps = alpha - 1  # the exact value: the formula has no division by eps
    P = beta * k
    angle = PI * (u - 0.5)
    # cos(angle) from the remainder to the nearer end of (-pi/2, pi/2).
    cos_u = torch.sin(PI * torch.minimum(u, 1 - u))
    inner = torch.cos(eps * angle) - P * angle * _sinc(eps * angle)
    tiny = torch.finfo(u.dtype).tiny
    log_l = (torch.log(w) + torch.log(cos_u) - torch.log(inner.clamp_min(tiny))) / alpha
    el = eps * log_l
    shift = log_l * _exprel(el) * torch.cos(alpha * angle) - torch.sin(
        (1 + alpha) * angle / 2
    ) * angle * _sinc(eps * angle / 2)
    return (torch.exp(el) * torch.sin(alpha * angle) + P * shift) / cos_u


# ---------------------------------------------------------------- quantiles, in float64
#
# Roots of the cdf by bisection in t = asinh(z) over [-700, 700], 64 steps: a width of 8e-17
# in t, so a relative accuracy of 1e-16 in z away from 0. Levels below 1/2 compare the lower
# tail and levels above it the upper tail, each computed directly, so that both tails keep
# their relative accuracy.

_QUANTILE_STEPS = 64
_T_END = 700.0


@torch.no_grad()
def _quantiles64(alpha: Tensor, beta: Tensor, levels: Tensor) -> Tensor:
    """Return the quantiles of ``S0(alpha, beta, 1, 0)`` at ``levels``, broadcast, float64."""
    alpha, beta, levels = (t.double() for t in _broadcast(alpha, beta, levels))
    upper_side = levels > 0.5
    target = torch.where(upper_side, 1 - levels, levels)
    lo = torch.full_like(levels, -_T_END)
    hi = torch.full_like(levels, _T_END)
    for _ in range(_QUANTILE_STEPS):
        mid = (lo + hi) / 2
        lower, upper = standard_tails(alpha, beta, torch.sinh(mid))
        right = torch.where(upper_side, upper > target, lower < target)
        lo = torch.where(right, mid, lo)
        hi = torch.where(right, hi, mid)
    return torch.sinh((lo + hi) / 2)


_QUANTILE_CACHE: dict[tuple[float, float, tuple[float, ...]], tuple[float, ...]] = {}
_QUANTILE_CACHE_SIZE = 4096


def standard_quantiles_many(
    alpha: Sequence[float], beta: Sequence[float], levels: Sequence[float]
) -> list[tuple[float, ...]]:
    """Return the quantiles of ``S0(alpha, beta, 1, 0)`` of every pair, as Python floats.

    The pairs not seen before are solved together, in one bisection; results are cached.
    """
    lv = tuple(float(q) for q in levels)
    keys = [(float(a), float(b), lv) for a, b in zip(alpha, beta, strict=True)]
    missing = list(dict.fromkeys(k for k in keys if k not in _QUANTILE_CACHE))
    if missing:
        q = _quantiles64(
            torch.tensor([k[0] for k in missing], dtype=torch.float64)[:, None],
            torch.tensor([k[1] for k in missing], dtype=torch.float64)[:, None],
            torch.tensor(lv, dtype=torch.float64)[None, :],
        )
        if len(_QUANTILE_CACHE) + len(missing) > _QUANTILE_CACHE_SIZE:
            _QUANTILE_CACHE.clear()
        for key, row in zip(missing, q.tolist(), strict=True):
            _QUANTILE_CACHE[key] = tuple(row)
    return [_QUANTILE_CACHE[k] for k in keys]


def standard_quantiles(alpha: float, beta: float, levels: Sequence[float]) -> tuple[float, ...]:
    """Return the quantiles of ``S0(alpha, beta, 1, 0)`` at ``levels`` as Python floats."""
    return standard_quantiles_many([alpha], [beta], levels)[0]


# ---------------------------------------------------------------- McCulloch's estimator
#
# nu_alpha = (q95 - q05) / (q75 - q25) falls with alpha, nu_beta = (q95 + q05 - 2 q50) /
# (q95 - q05) rises with beta and is odd in it. McCulloch tabulated both on a grid of
# (alpha, beta) and inverted the table [4]; here the table comes from standard_quantiles, on
# the grid below, the first time it is needed.

_MC_LEVELS = (0.05, 0.25, 0.5, 0.75, 0.95)
_MC_BETAS = tuple(i / 10 for i in range(11))


def _mc_alphas(alpha_min: float) -> tuple[float, ...]:
    n = round((2 - alpha_min) / 0.05)
    return tuple(alpha_min + (2 - alpha_min) * i / n for i in range(n + 1))


@functools.lru_cache(maxsize=4)
def _mcculloch_table(alpha_min: float) -> tuple[Tensor, Tensor, Tensor]:
    """Return the alpha grid and ``nu_alpha``, ``nu_beta`` on it, ``[alphas, betas]``, float64."""
    alphas = torch.tensor(_mc_alphas(alpha_min), dtype=torch.float64)
    betas = torch.tensor(_MC_BETAS, dtype=torch.float64)
    q = _quantiles64(
        alphas[:, None, None], betas[None, :, None], torch.tensor(_MC_LEVELS, dtype=torch.float64)
    )
    q05, q25, q50, q75, q95 = q.unbind(-1)
    nu_a = (q95 - q05) / (q75 - q25)
    nu_b = (q95 + q05 - 2 * q50) / (q95 - q05)
    return alphas, nu_a, nu_b


def _interp(x: Tensor, xs: Tensor, ys: Tensor) -> Tensor:
    """Return ``y`` at ``x`` by linear interpolation in non-decreasing ``xs``, clamped.

    ``x`` has shape ``[...]`` and ``xs``, ``ys`` shape ``[..., K]``: ``numpy.interp`` along the
    last dim, equal to rounding, and like it a tie in ``xs`` takes the last of its values.
    """
    xs, ys = xs.expand(x.shape + xs.shape[-1:]), ys.expand(x.shape + ys.shape[-1:])
    k = xs.shape[-1]
    # The last j with xs[j] <= x: then xs[j + 1] > x, so the interval is never empty.
    j = torch.searchsorted(xs.contiguous(), x[..., None].contiguous(), right=True) - 1
    j = j.clamp(0, k - 2)
    x0, x1 = xs.gather(-1, j)[..., 0], xs.gather(-1, j + 1)[..., 0]
    y0, y1 = ys.gather(-1, j)[..., 0], ys.gather(-1, j + 1)[..., 0]
    out = (y1 - y0) / (x1 - x0) * (x - x0) + y0
    out = torch.where(x < xs[..., 0], ys[..., 0], out)
    return torch.where(x >= xs[..., -1], ys[..., -1], out)


def mcculloch(nu_alpha: Tensor, nu_beta: Tensor, alpha_min: float) -> tuple[Tensor, Tensor]:
    """Return ``alpha`` and ``beta`` whose quantile ratios are ``nu_alpha`` and ``nu_beta``.

    Both of shape ``[N]``, float64: every element is inverted at once.
    """
    alphas, table_a, table_b = _mcculloch_table(alpha_min)
    betas = torch.tensor(_MC_BETAS, dtype=torch.float64)
    nu_alpha, nu_beta = nu_alpha.double(), nu_beta.double()
    rows = alphas.shape[0]
    # On each row of alpha: the beta whose nu_beta matches, and nu_alpha there, [N, rows].
    nb = torch.cummax(table_b, -1).values  # monotone, also where it is flat at alpha = 2
    target_b = nu_beta.abs()[:, None].expand(-1, rows)
    rows_beta = _interp(target_b, nb, betas)
    rows_nu_a = _interp(rows_beta, betas, table_a)
    # nu_alpha falls with alpha: interpolate alpha in the reversed rows.
    nu_a = torch.cummin(rows_nu_a, -1).values.flip(-1)
    alpha = _interp(nu_alpha, nu_a, alphas.flip(-1))
    beta = _interp(alpha, alphas, rows_beta)
    return alpha, torch.where(nu_beta < 0, -beta, beta)
