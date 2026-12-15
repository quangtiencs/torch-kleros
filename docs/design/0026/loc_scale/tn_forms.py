"""CRPS of the truncated normal: the centred form of draft design 0026, and the published one.

Plain functions of the distribution parameters ``loc``, ``scale`` (the parent normal), the
target ``y`` and the Python bounds ``low``, ``high`` (``None`` = unbounded), in original
units. Not library code: a prototype to measure.

Notation (standard units): ``alpha = (low - loc) / scale``, ``beta = (high - loc) / scale``.
The score is mirror-invariant, so the interval is first oriented so that its centre lies
at or above ``loc`` (``alpha + beta >= 0``). In the coordinate ``u = t - alpha`` measured from
the lower bound of the oriented interval, the density is proportional to
``h(u) = exp(-u (a + u / 2))``, ``a = alpha``, on ``[0, w]``, ``w = beta - alpha``. With the
Mills ratio ``M(x) = Phi(-x) / phi(x)`` and ``T1(x) = 1 / M(x) - x``, every quantity is
divided by ``M(a)`` (or its square), so none of them underflows when the interval lies far
in a tail.
"""

import math

import torch
from torch import Tensor

SQRT2 = math.sqrt(2.0)
SQRT_PI = math.sqrt(math.pi)
SQRT_HALF_PI = math.sqrt(math.pi / 2)

# T1 = 1/M - x. float64: from erfcx below X_CF (it loses at most a factor 1 + x^2 = 17
# there), the continued fraction above. float32: a Chebyshev series on [0, X_CF] (erfcx
# loses up to 1.5e-6 near x = 1.8), the continued fraction above.
X_CF = {torch.float32: 3.0, torch.float64: 4.0}
CF_TERMS = {torch.float32: 20, torch.float64: 40}
CHEB_DEGREE = 10


def _t1_float(x: float) -> float:
    return 1 / (SQRT_HALF_PI * math.erfc(x / SQRT2) * math.exp(x * x / 2)) - x


def _chebyshev_t1() -> tuple[float, ...]:
    """Chebyshev coefficients of T1 on [0, X_CF[float32]], by interpolation at 64 nodes."""
    import numpy as np

    top = X_CF[torch.float32]
    nodes = np.cos(np.pi * (np.arange(64) + 0.5) / 64)
    values = [_t1_float((t + 1) * top / 2) for t in nodes]
    return tuple(float(c) for c in np.polynomial.chebyshev.chebfit(nodes, values, CHEB_DEGREE))


_CHEB_T1 = _chebyshev_t1()


def _clenshaw(t: Tensor, coeffs: tuple[float, ...]) -> Tensor:
    b1 = torch.zeros_like(t)
    b2 = torch.zeros_like(t)
    for c in reversed(coeffs[1:]):
        b1, b2 = 2 * t * b1 - b2 + c, b1
    return t * b1 - b2 + coeffs[0]


# A closed form in T1 for an integral over [0, L] from rate c when q = L (c + L / 2) is at
# least Q_SWITCH; composite Gauss-Legendre quadrature below, where the closed forms cancel.
Q_SWITCH = 3.0
# Pieces of 5 nodes for each quadrature, by dtype: the log-derivative of the integrand
# times the interval is at most 2 Q_SWITCH = 6, so a piece sees at most 6 / GL_PIECES.
GL_PIECES = {torch.float32: 2, torch.float64: 8}

_GL_NODES = (0.0, -0.5384693101056831, 0.5384693101056831, -0.9061798459386640, 0.9061798459386640)
_GL_WEIGHTS = (
    0.5688888888888889,
    0.4786286704993665,
    0.4786286704993665,
    0.2369268850561891,
    0.2369268850561891,
)


def _rule(pieces: int) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Nodes and weights of the composite rule on [0, 1]."""
    nodes, weights = [], []
    for k in range(pieces):
        mid, half = (2 * k + 1) / (2 * pieces), 1 / (2 * pieces)
        for x, wt in zip(_GL_NODES, _GL_WEIGHTS, strict=True):
            nodes.append(mid + half * x)
            weights.append(half * wt)
    return tuple(nodes), tuple(weights)


_RULES = {dtype: _rule(p) for dtype, p in GL_PIECES.items()}


def gl(f, length: Tensor) -> Tensor:
    """Return ``int_0^length f(s) ds`` by composite 5-point Gauss-Legendre quadrature.

    ``f`` receives the nodes as a tensor of shape ``(*length.shape, K)``, so that the
    integrand is evaluated once for all of them.
    """
    nodes, weights = _RULES[length.dtype]
    x = torch.tensor(nodes, dtype=length.dtype, device=length.device)
    wt = torch.tensor(weights, dtype=length.dtype, device=length.device)
    return length * (f(length[..., None] * x) * wt).sum(-1)


def mills_t1(x: Tensor) -> tuple[Tensor, Tensor]:
    """Return ``1 / M(x)`` and ``T1(x) = 1 / M(x) - x`` for ``x >= 0``.

    From ``X_CF`` on, the continued fraction ``T1 = 1 / (x + 2 / (x + 3 / (x + ...)))``,
    whose terms are all positive (no cancellation, and an exact gradient by autograd);
    below, ``1 / M`` from ``erfcx`` (float64) or the Chebyshev series of ``T1`` (float32).
    """
    xcf = X_CF[x.dtype]
    far = x >= xcf
    xf = torch.where(far, x, torch.full_like(x, xcf))
    t = torch.zeros_like(xf)
    for k in range(CF_TERMS[x.dtype], 1, -1):
        t = k / (xf + t)
    t1_far = 1 / (xf + t)
    xn = torch.where(far, torch.zeros_like(x), x)
    if x.dtype == torch.float64:
        inv_near = 1 / (SQRT_HALF_PI * torch.special.erfcx(xn / SQRT2))
        t1_near = inv_near - xn
    else:
        t1_near = _clenshaw(xn * (2 / xcf) - 1, _CHEB_T1)
    t1 = torch.where(far, t1_far, t1_near)
    return x + t1, t1


def ratio(c: Tensor, length: Tensor, inv_c: Tensor, inv_end: Tensor) -> Tensor:
    """``r(c, L) = exp(-L (c + L/2)) M(c + L) / M(c)``, in (0, 1]."""
    return torch.exp(-length * (c + 0.5 * length)) * inv_c / inv_end


def _h(c: Tensor):
    c = c[..., None]
    return lambda s: torch.exp(-s * (c + 0.5 * s))


def _dsig(x: Tensor, inv_x: Tensor, t1_x: Tensor, inv_2: Tensor, t1_2: Tensor) -> Tensor:
    """``Delta(x) / M(x)^2`` for ``x >= 0``, ``Delta(x) = sqrt2 M(sqrt2 x) - M(x)``.

    ``= (T1(x) - T1(sqrt2 x) / sqrt2) * sqrt2 M(sqrt2 x) / M(x)``, with ``inv_2``, ``t1_2``
    the values at ``sqrt2 x``: the difference is at least 0.29 of its first term (at
    x = 0: 0.234 of 0.798; for large x: 1/(2x) of 1/x).
    """
    return (t1_x - t1_2 / SQRT2) * SQRT2 * inv_x / inv_2


def _tent(a: Tensor, w: Tensor) -> Tensor:
    """``int_0^{2w} exp(-p (a + p/4)) (1 - exp(-min(p, 2w - p)^2 / 4)) dp``, split at w."""
    ac, wc = a[..., None], w[..., None]

    def first(p):
        return torch.exp(-p * (ac + 0.25 * p)) * -torch.expm1(-0.25 * p * p)

    def second(t):
        p = wc + t
        m = wc - t
        return torch.exp(-p * (ac + 0.25 * p)) * -torch.expm1(-0.25 * m * m)

    return gl(first, w) + gl(second, w)


def _mills_many(*xs: Tensor) -> list[tuple[Tensor, Tensor]]:
    """``mills_t1`` of several tensors of one shape, in one evaluation."""
    inv, t1 = mills_t1(torch.stack(xs))
    return list(zip(inv.unbind(0), t1.unbind(0), strict=True))


def piece(a, w, v, u, z):
    """Integrals over one piece ``[0, w]`` (``w`` may be infinite) of ``h = exp(-s (a + s/2))``.

    ``a >= 0``; the target sits at ``v`` in ``[0, w]``, ``u = w - v`` and ``z = a + v``, all
    computed by the caller from original units. Returns, divided by ``M(a)`` (the pair
    integral by ``M(a)^2``):

    - ``d = int_0^w h``
    - ``m = int_0^w s h(s) ds``
    - ``n = int_0^w |s - v| h(s) ds``
    - ``W = int int_{0 < s < r < w} (r - s) h(s) h(r)``

    and ``n - v d`` where the integral below ``v`` takes its closed form.
    """
    inf_w = torch.isinf(w)
    one = torch.ones_like(w)
    ws = torch.where(inf_w, one, w)
    us = torch.where(inf_w, one, u)
    b = a + ws
    (inv_a, t1_a), (inv_z, t1_z), (inv_b, t1_b), (inv_a2, t1_a2), (inv_b2, t1_b2) = _mills_many(
        a, z, b, SQRT2 * a, SQRT2 * b
    )
    q_w = ws * (a + 0.5 * ws)
    q_v = v * (a + 0.5 * v)
    q_u = us * (z + 0.5 * us)
    zero = torch.zeros_like(w)
    r_w = torch.where(inf_w, zero, ratio(a, ws, inv_a, inv_b))
    r_v = ratio(a, v, inv_a, inv_z)
    r_u = torch.where(inf_w, zero, ratio(z, us, inv_z, inv_b))
    close_w = (q_w < Q_SWITCH) & ~inf_w
    close_v = q_v < Q_SWITCH
    close_u = (q_u < Q_SWITCH) & ~inf_w
    wc = torch.where(close_w, ws, zero)
    vc = torch.where(close_v, v, zero)
    uc = torch.where(close_u, us, zero)
    h_a, h_z = _h(a), _h(z)
    dm = gl(lambda s: torch.stack([h_a(s), s * h_a(s)]), wc)
    d = torch.where(close_w, inv_a * dm[0], 1 - r_w)
    m = torch.where(close_w, inv_a * dm[1], t1_a - r_w * (ws + t1_b))
    vcc = vc[..., None]
    below_gl = inv_a * gl(lambda s: (vcc - s) * h_a(s), vc)
    below = torch.where(close_v, below_gl, v - t1_a + r_v * t1_z)
    above_gl = inv_z * gl(lambda s: s * h_z(s), uc)
    above = torch.where(close_u, above_gl, t1_z - r_u * (us + t1_b))
    n = below + r_v * above
    # n - v d where below is closed: the part of the score left once the distance v of
    # the target is taken out, every term bounded by the spread.
    excess = -t1_a + r_v * (t1_z + above) + v * r_w
    w_cf = _dsig(a, inv_a, t1_a, inv_a2, t1_a2) - r_w * r_w * _dsig(b, inv_b, t1_b, inv_b2, t1_b2)
    w_cf = w_cf - r_w * (ws - (t1_a - t1_b))
    big_w = torch.where(close_w, inv_a * inv_a * _tent(a, wc), w_cf)
    return d, m, n, big_w, excess, close_v


def piece_from_mode(w):
    """``d``, ``m`` and ``W`` of :func:`piece` for ``a = 0``, divided by ``M(0)``."""
    inf_w = torch.isinf(w)
    zero = torch.zeros_like(w)
    ws = torch.where(inf_w, torch.ones_like(w), w)
    (inv_b, t1_b), (inv_b2, t1_b2) = _mills_many(ws, SQRT2 * ws)
    t1_0 = math.sqrt(2 / math.pi)  # T1(0) = 1 / M(0)
    dsig_0 = (t1_0 - t1_0 / SQRT2) * SQRT2  # T1(0) - T1(0)/sqrt2, times sqrt2 M(0)/M(0)
    r_w = torch.where(inf_w, zero, torch.exp(-0.5 * ws * ws) * t1_0 / inv_b)
    close_w = (0.5 * ws * ws < Q_SWITCH) & ~inf_w
    wc = torch.where(close_w, ws, zero)
    h0 = _h(zero)
    dm = gl(lambda s: torch.stack([h0(s), s * h0(s)]), wc)
    d = torch.where(close_w, t1_0 * dm[0], 1 - r_w)
    m = torch.where(close_w, t1_0 * dm[1], t1_0 - r_w * (ws + t1_b))
    w_cf = dsig_0 - r_w * r_w * _dsig(ws, inv_b, t1_b, inv_b2, t1_b2)
    w_cf = w_cf - r_w * (ws - (t1_0 - t1_b))
    big_w = torch.where(close_w, t1_0 * t1_0 * _tent(zero, wc), w_cf)
    return d, m, big_w


def centred(loc: Tensor, scale: Tensor, y: Tensor, low: float | None, high: float | None):
    """The centred CRPS of the truncated normal, in original units.

    Three regions of the interval in standard units: above the parent median (``alpha >=
    0``), below it (``beta <= 0``, mirrored to the first), or across it. Across it, the
    interval is split at the median into two pieces that each start at rate 0, the target
    in piece A and the other side in piece B; ``D``, ``N`` and ``W`` combine the pieces'
    integrals with non-negative weights. The score is ``N / D - W / D^2``.
    """
    lo = -math.inf if low is None else float(low)
    hi = math.inf if high is None else float(high)
    # The target clamped to the support, with where: clamp passes no gradient at a bound.
    below_lo, above_hi = y < lo, y > hi
    yc = torch.where(below_lo, torch.full_like(y, lo), torch.where(above_hi, torch.full_like(y, hi), y))
    outside = torch.where(below_lo, lo - y, torch.where(above_hi, y - hi, torch.zeros_like(y)))
    inf = torch.full_like(loc, math.inf)  # an unbounded side, without a gradient path
    alpha = -inf if low is None else (lo - loc) / scale
    beta = inf if high is None else (hi - loc) / scale
    zz = (yc - loc) / scale
    from_lo = inf if low is None else (yc - lo) / scale
    to_hi = inf if high is None else (hi - yc) / scale
    width = inf if low is None or high is None else (hi - lo) / scale
    upper = alpha >= 0
    lower = beta <= 0
    middle = ~(upper | lower)
    right = zz >= 0
    zero = torch.zeros_like(loc)
    a = torch.where(upper, alpha, torch.where(lower, -beta, zero))
    w = torch.where(upper | lower, width, torch.where(right, beta, -alpha))
    v = torch.where(upper, from_lo, torch.where(lower, to_hi, torch.where(right, zz, -zz)))
    u = torch.where(upper, to_hi, torch.where(lower | ~right, from_lo, to_hi))
    # |zz| as a where, so that the gradient at zz = 0 is that of the right piece.
    z = torch.where(upper, zz, torch.where(lower | ~right, -zz, zz))
    # Harmless values where a branch is not taken: an infinite alpha or beta of the
    # unbounded side never reaches piece().
    a = torch.where(torch.isfinite(a), a, zero)
    d_a, m_a, n_a, w_a, excess, close_v = piece(a, w, v, u, z)
    w_b = torch.where(middle, torch.where(right, -alpha, beta), torch.ones_like(loc))
    d_b, m_b, w_bb = piece_from_mode(w_b)
    k = middle.to(loc.dtype)
    big_d = d_a + k * d_b
    big_n = n_a + k * (v * d_b + m_b)
    big_w = w_a + k * (w_bb + d_a * m_b + d_b * m_a)
    pair = big_w / (big_d * big_d)
    near = (big_n / big_d - pair).clamp(min=0.0)
    # A target beyond the bulk (closed form below it): its distance v in original units,
    # plus scale times a remainder of the size of the spread, so that neither the value
    # nor the gradient in scale subtracts terms of the size of v.
    dist = torch.where(upper, yc - lo, torch.where(lower, hi - yc, torch.where(right, yc - loc, loc - yc)))
    rest = (excess + k * m_b) / big_d - pair
    score = torch.where(close_v, scale * near, (dist + scale * rest).clamp(min=0.0))
    return score + outside


def published(loc, scale, y, low, high):
    """Jordan, Krueger and Lerch (2019), crps_tnorm, as printed, with torch.special."""
    lo = -math.inf if low is None else float(low)
    hi = math.inf if high is None else float(high)
    yc = y.clamp(lo, hi)
    alpha = (lo - loc) / scale
    beta = (hi - loc) / scale
    z = (yc - loc) / scale
    nd = torch.special.ndtr
    zm = nd(beta) - nd(alpha)
    pdf = torch.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)
    std = (
        z * (2 * nd(z) - nd(beta) - nd(alpha)) / zm
        + 2 * pdf / zm
        - (nd(SQRT2 * beta) - nd(SQRT2 * alpha)) / (SQRT_PI * zm * zm)
    )
    return scale * std + (y - yc).abs()
