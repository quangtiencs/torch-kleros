"""The von Mises distribution: its cdf, quantile and circular CRPS."""

import math
from collections.abc import Callable, Sequence

import torch
from torch import Tensor

from kleros._math.basic import SQRT_2, log1p
from kleros._math.bessel import log_bessel_iv_scaled
from kleros._math.normal import ndtr
from kleros._math.roots import implicit_gradient, newton_bisect

# Von Mises (Hill 1977, ACM 518, as in scipy.stats.vonmises): a series below the switch,
# a normal approximation in sin(x / 2) above. Measured against quadrature, the cdf error is
# <= 3e-6 at the switch and falls with the concentration; 52 terms reach float64 below it.
VONMISES_TERMS = 52


VONMISES_SWITCH = 50.0


# I0(k) e^-k (2 pi k)^1/2 = sum_m c_m (8k)^-m and I1/I0 = 1 - sum_m d_m k^-m, for large k.
_I0E_ASYMPTOTIC = (1.0, 1.0, 9 / 2, 225 / 6, 11025 / 24, 893025 / 120)


_BESSEL_RATIO_ASYMPTOTIC = (1 / 2, 1 / 8, 1 / 8, 25 / 128, 13 / 32)


def wrap_angle(x: Tensor) -> Tensor:
    """Return ``x`` wrapped to ``[-pi, pi)``, ONNX-safe (``floor``; ONNX has no ``atan2``)."""
    return x - (2 * math.pi) * torch.floor((x + math.pi) / (2 * math.pi))


def _vonmises_split(k: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Mask of the series branch, and ``k`` made harmless for each branch."""
    small = k < VONMISES_SWITCH
    return (
        small,
        torch.where(small, k, torch.ones_like(k)),
        torch.where(small, torch.full_like(k, VONMISES_SWITCH), k),
    )


def _bessel_ratios(k: Tensor) -> list[Tensor]:
    """Return ``r_n = I_n(k) / I_{n-1}(k)`` for ``n = TERMS, ..., 1`` (backward recurrence)."""
    r = torch.zeros_like(k)
    out = []
    for n in range(VONMISES_TERMS, 0, -1):
        r = 1 / (2 * n / k + r)
        out.append(r)
    return out


def _vonmises_series_at(ks: Tensor) -> Callable[..., Tensor]:
    """Return ``d -> 1/2 + d/(2 pi) + sum_n c_n sin(n d) / pi``, Hill's series for ``ks``.

    ``c_n = r_1 ... r_n / n`` with the Bessel ratios ``r_n = I_n / I_(n-1)`` depend only on
    ``ks``, so they are formed once into a trailing dim of ``VONMISES_TERMS``; one
    evaluation is then a product with ``sin(n d)`` and a sum, a few nodes of an exported
    graph rather than 52 unrolled terms (design 0023, D1).
    """
    ratios = _bessel_ratios(ks)[::-1]  # r_1, ..., r_TERMS
    coeffs, prod = [], torch.ones_like(ks)
    for order, r in enumerate(ratios, start=1):
        prod = prod * r
        coeffs.append(prod / order)
    c = torch.stack(coeffs, -1)
    n = torch.arange(1, VONMISES_TERMS + 1, dtype=ks.dtype, device=ks.device)

    def evaluate(d: Tensor, half: Tensor | float = 0.5) -> Tensor:
        """Return the series at ``d``; ``half - q`` in place of ``1/2`` gives ``F(d) - q``."""
        v = (c * torch.sin(d[..., None] * n)).sum(-1)
        return (half + d / (2 * math.pi)) + v / math.pi

    return evaluate


def _vonmises_normal_b(kb: Tensor) -> Tensor:
    """Return ``b = sqrt(2 / pi) / i0e(k)`` of the normal branch, ``F(d) = Phi(b sin(d/2))``."""
    t = 1 / (8 * kb)
    i0e_scaled = torch.zeros_like(kb)
    for c in reversed(_I0E_ASYMPTOTIC):
        i0e_scaled = c + t * i0e_scaled
    # i0e(k) = i0e_scaled / sqrt(2 pi k).
    return 2 * torch.sqrt(kb) / i0e_scaled


def vonmises_cdf_at(k: Tensor) -> Callable[[Tensor], Tensor]:
    """Return ``d -> P(-pi < D <= d)`` for ``D ~ VonMises(0, k)`` and ``d`` in ``[-pi, pi]``.

    Hill's algorithm: the series of :func:`_vonmises_series_at` below ``VONMISES_SWITCH``,
    ``Phi(b sin(d / 2))`` above. The terms that depend only on ``k`` are computed once, so
    a root finder evaluates only those of ``d``.
    """
    small, ks, kb = _vonmises_split(k)
    series_at = _vonmises_series_at(ks)
    b = _vonmises_normal_b(kb)

    def evaluate(d: Tensor) -> Tensor:
        normal = ndtr(b * torch.sin(d / 2))
        return torch.where(small, series_at(d), normal).clamp(0.0, 1.0)

    return evaluate


VONMISES_NEWTON_STEPS = 6


def vonmises_quantile(k: Tensor, q: Tensor, z: Tensor) -> Tensor:
    """Return ``d`` in ``[-pi, pi]`` with ``P(-pi < D <= d) = q``, ``D ~ VonMises(0, k)``.

    ``z`` is the standard normal quantile of ``q``: from Python for served levels, from
    :func:`ndtri` for noise. Above ``VONMISES_SWITCH`` the cdf is ``Phi(b sin(d / 2))``, so
    the quantile is closed form, ``2 asin(z / b)``. Below, safeguarded Newton on the series
    (design 0023, D1): ``VONMISES_NEWTON_STEPS`` evaluations, the slope from the density
    ``exp(-2k sin^2(d/2)) / (2 pi i0e(k))`` (always positive, unlike the derivative of the
    series in its rounding noise), and the evaluated point with the smallest residual as
    the result (:func:`newton_bisect` with ``best``). The start is the normal approximation
    with the exact ``i0e(k)``, or the bound ``-pi + q / f(-pi)`` where it is smaller, at
    or beyond the root because the cdf is convex on ``[-pi, 0]``. Levels above 1/2 are
    solved at ``1 - q`` and mirrored, ``F(-d) = 1 - F(d)``: in float32 the series rounds
    at the ulp of 1 near ``F = 1``. Gradients follow the implicit function theorem
    (:func:`implicit_gradient`).
    """
    small, ks, kb = _vonmises_split(k)
    # Above the switch: invert Phi(b sin(d / 2)) = q, and the bound where it is out of range.
    arg = z / _vonmises_normal_b(kb)
    inside = arg.abs() < 1
    safe = torch.where(inside, arg, torch.zeros_like(arg))
    edge = torch.where(arg < 0, torch.full_like(arg, -math.pi), torch.full_like(arg, math.pi))
    closed = torch.where(inside, 2 * torch.asin(safe), edge)

    # Below: the lower half by symmetry, F(-d) = 1 - F(d). In float32 the series near
    # F = 1 rounds at the ulp of 1, near F = 0 its sum loses less (design 0023, D1).
    upper = q > 0.5
    qm = torch.where(upper, 1 - q, q)
    zm = -z.abs()
    series_at = _vonmises_series_at(ks)
    with torch.no_grad():
        log_i0e = log_bessel_iv_scaled(0.0, ks)
        log_norm = math.log(2 * math.pi) + log_i0e
        start_arg = zm * math.sqrt(math.pi / 2) * torch.exp(log_i0e)
        start = 2 * torch.asin(start_arg.clamp(-1.0, 1.0))
        # F >= f(-pi) (d + pi) on [-pi, 0], where F is convex: a bound beyond the root.
        linear = -math.pi + torch.exp(torch.log(qm) + 2 * ks + log_norm).clamp(max=math.pi)
        start = torch.minimum(start, linear)

        def fn(d: Tensor) -> tuple[Tensor, Tensor]:
            half = torch.sin(d / 2)
            return series_at(d, 0.5 - qm), torch.exp(-2 * ks * half * half - log_norm)

        lo = torch.full_like(ks, -math.pi)
        d = newton_bisect(fn, lo, torch.zeros_like(ks), start, VONMISES_NEWTON_STEPS, best=True)
    d = implicit_gradient(d, series_at, qm)
    d = torch.where(upper, -d, d)
    return torch.where(small, d, closed)


_CRPS_ORDER = 8  # terms of each large-concentration expansion (float64 error 3.6e-12 at 50)


_CRPS_TINY = 1e-18  # floor of k on the series branch: d(1/k)/dk overflows float32 below 1e-19


_ODD_ORDERS = tuple(range(1, VONMISES_TERMS + 1, 2))


# sum over odd n > VONMISES_TERMS of 1 / n^2, where A_n = I_n / I_0 is negligible.
_CRPS_TAIL = math.pi**2 / 8 - math.fsum(1.0 / (n * n) for n in _ODD_ORDERS)


_PI_LO = 1.2246467991473532e-16  # pi - float64(pi)


def _double_factorial(n: int) -> int:
    return math.prod(range(n, 0, -2)) if n > 0 else 1


def _circular_crps_coefficients() -> tuple[tuple[float, ...], ...]:
    """Exact coefficients of the large-concentration expansions, as floats.

    ``C``: ``i0e(k) sqrt(2 pi k) = sum_m c_m / (8k)^m``. ``M``: the series of
    ``E[Theta 1{Theta > b}]`` in ``s = sin(theta / 2)``. ``R``: ``E d(X, X') / 2 =
    R(1/k) / sqrt(pi k)`` (sympy, design 0026). ``Q``: the incomplete gamma terms of
    ``P(Theta > b)``, flattened row by row.
    """
    from fractions import Fraction

    order = _CRPS_ORDER
    c_i0 = [
        float(Fraction(_double_factorial(2 * m - 1) ** 2, math.factorial(m)) / 8**m)
        for m in range(order)
    ]
    m_coef = [
        float(Fraction(4**k * math.factorial(k - 1), k * math.comb(2 * k, k)))
        for k in range(1, order + 1)
    ]
    r_coef = [
        float(c)
        for c in (
            Fraction(1),
            Fraction(11, 48),
            Fraction(509, 2560),
            Fraction(16277, 57344),
            Fraction(865969, 1572864),
            Fraction(123474557, 92274688),
            Fraction(13603962985, 3489660928),
            Fraction(56838845067, 4294967296),
            Fraction(479571447557699, 9345848836096),
        )
    ]
    beta = [float(Fraction(math.comb(2 * j, j), 4**j)) for j in range(order)]
    q_coef = [
        beta[j] * math.prod(r + 0.5 for r in range(i + 1, j))
        for j in range(order)
        for i in range(j)
    ]
    return tuple(c_i0), tuple(m_coef), tuple(r_coef), tuple(q_coef)


_CRPS_C, _CRPS_M, _CRPS_R, _CRPS_Q = _circular_crps_coefficients()


def _crps_q(j: int, i: int) -> float:
    return _CRPS_Q[j * (j - 1) // 2 + i]


def _horner(coeffs: Sequence[float], t: Tensor) -> Tensor:
    out = torch.zeros_like(t)
    for c in reversed(coeffs):
        out = c + t * out
    return out


def _vonmises_crps_series(ks: Tensor, a: Tensor) -> Tensor:
    """``(4/pi) [sum_odd (1/2 (1 - A_n)^2 + 2 A_n sin^2(n a / 2)) / n^2 + T / 2]``, k < 50.

    Every term is non-negative. ``1 / (2n/k + r)`` rather than ``k / (2n + k r)``: the
    second's gradient in ``k`` cancels where ``r`` is close to 1.
    """
    inv = 2 / ks
    r = torch.zeros_like(ks)
    ratios = []
    for order in range(VONMISES_TERMS, 0, -1):
        r = 1 / (order * inv + r)
        ratios.append(r)
    log_a = torch.cumsum(torch.log(torch.stack(ratios[::-1], -1)), -1)[..., 0::2]
    n = torch.tensor(_ODD_ORDERS, dtype=ks.dtype, device=ks.device)
    amp = torch.exp(log_a)
    # 1 - A_n: the backward of expm1 is grad * (result + 1), which cancels for A_n small.
    gap = torch.where(log_a < -0.5, 1 - amp, -torch.expm1(log_a))
    half = torch.sin(a[..., None] * n / 2)
    terms = (0.5 * gap * gap + 2 * amp * half * half) / (n * n)
    return (4 / math.pi) * (terms.sum(-1) + 0.5 * _CRPS_TAIL)


def _vonmises_crps_large(kb: Tensor, a: Tensor) -> Tensor:
    """``G(b) - D(k)`` for ``k >= 50``, from expansions in ``s = sin(theta / 2)``.

    ``b = min(a, pi - a)``; beyond ``pi / 2``, ``d(theta, a) = pi - d(theta, a - pi)``.
    ``G(b) = E|Theta - b| = b (1 - 2Q) + 2 E[Theta 1{Theta > b}]`` and
    ``D = E d(X, X') / 2``, exact but for terms of order ``exp(-k)``.
    """
    flip = a > math.pi / 2
    # pi - a with pi in two parts: pi_hi - a is exact on [pi/2, pi] (Sterbenz), so b keeps
    # its relative accuracy near the antipode.
    pi_hi = float(torch.tensor(math.pi, dtype=a.dtype))
    pi_lo = (math.pi - pi_hi) + _PI_LO
    b = torch.where(flip, (pi_hi - a) + pi_lo, a)
    sb = torch.sin(b / 2)
    u = sb * sb
    z = 2 * torch.sqrt(kb) * sb
    x = 0.5 * z * z
    e = 0.5 / kb
    c_norm = _horner(_CRPS_C, 1 / kb)
    ex = torch.exp(-x)
    order = _CRPS_ORDER
    poly_m = torch.zeros_like(kb)
    for j in range(order - 1, -1, -1):
        inner = _horner([_CRPS_M[j + i] for i in range(order - j)], e)
        poly_m = inner * e / math.factorial(j) + u * poly_m
    m1 = ex * torch.sqrt(kb / (2 * math.pi)) / c_norm * poly_m
    poly_q = torch.zeros_like(kb)
    for i in range(order - 2, -1, -1):
        inner = _horner([_crps_q(j, i) for j in range(i + 1, order)], e)
        poly_q = inner * e + u * poly_q
    q = ndtr(-z) + ex * (z / SQRT_2) / (2 * math.sqrt(math.pi) * c_norm) * poly_q
    g_b = b * (1 - 2 * q) + 2 * m1
    g = torch.where(flip, math.pi - g_b, g_b)
    d = _horner(_CRPS_R, 1 / kb) / (math.sqrt(math.pi) * torch.sqrt(kb))
    return g - d


def vonmises_crps(a: Tensor, k: Tensor) -> Tensor:
    """Return the circular CRPS of a von Mises distribution, in radians.

    ``E d(X, y) - E d(X, X') / 2`` with ``d`` the arc distance (Grimit et al., 2006), for
    ``a = |y - loc|`` wrapped to ``[0, pi]`` and concentration ``k``. Below
    ``VONMISES_SWITCH`` the Fourier series of ``|theta|`` with the Bessel ratios of the
    backward recurrence, every term non-negative; above, expansions in ``1/k`` with
    exact coefficients (design 0026). Relative error about 1e-6 in float32.
    """
    small = k < VONMISES_SWITCH
    ks = torch.where(small, k, torch.ones_like(k))
    ks = torch.where(ks > _CRPS_TINY, ks, torch.full_like(ks, _CRPS_TINY))
    kb = torch.where(small, torch.full_like(k, VONMISES_SWITCH), k)
    return torch.where(small, _vonmises_crps_series(ks, a), _vonmises_crps_large(kb, a))


def log_bessel_ratio(k: Tensor) -> Tensor:
    """Return ``log(I1(k) / I0(k))``, ONNX-safe and without cancellation for large ``k``."""
    small, ks, kb = _vonmises_split(k)
    # The recurrence on s_n = 1 - r_n gives log1p(-s_1), which keeps the relative accuracy
    # that log(r_1) loses for r_1 near 1 (one rounding of r_1 is 6e-6 of log r_1 at k = 50).
    gap = torch.ones_like(ks)
    for n in range(VONMISES_TERMS, 0, -1):
        c = 2 * n / ks
        gap = (c - gap) / (c + 1 - gap)
    t = 1 / kb
    delta = torch.zeros_like(kb)
    for d in reversed(_BESSEL_RATIO_ASYMPTOTIC):
        delta = t * (d + delta)
    ratio = _bessel_ratios(ks)[-1]
    # Each form where it keeps relative accuracy: log r_1 for small r_1, log1p(-s_1) near 1.
    series = torch.where(ratio < 0.5, torch.log(ratio), log1p(-gap))
    return torch.where(small, series, log1p(-delta))
