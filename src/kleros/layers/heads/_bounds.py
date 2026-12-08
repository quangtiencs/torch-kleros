"""Shared pieces of the heads with bounds ``low`` and ``high`` (truncated, censored)."""

import math
from collections.abc import Callable

import torch
from torch import Tensor

from kleros import _math

INV_SQRT_2PI = 1 / math.sqrt(2 * math.pi)


def check_bounds(name: str, low: float | None, high: float | None) -> tuple[float, float]:
    """Return the bounds as floats (``-inf``/``inf`` for ``None``), or raise ``ValueError``."""
    if low is None and high is None:
        raise ValueError(f"{name} needs low=, high= or both, in original units")
    lo = -math.inf if low is None else float(low)
    hi = math.inf if high is None else float(high)
    if (low is not None and not math.isfinite(lo)) or (high is not None and not math.isfinite(hi)):
        raise ValueError(f"{name} needs finite bounds or None, got low={low!r}, high={high!r}")
    if not lo < hi:
        raise ValueError(f"{name} needs low < high, got low={low!r}, high={high!r}")
    return lo, hi


def standardised(loc: Tensor, scale: Tensor, bound: float) -> Tensor:
    """``(bound - loc) / scale`` for a finite bound, ``-inf`` or ``inf`` otherwise."""
    if math.isfinite(bound):
        return (bound - loc) / scale
    return torch.full_like(loc, bound)


def pdf(z: Tensor) -> Tensor:
    """Return the standard normal density, 0 at infinite ``z`` (ONNX-safe)."""
    finite = torch.isfinite(z)
    zs = torch.where(finite, z, torch.zeros_like(z))
    return torch.where(finite, INV_SQRT_2PI * torch.exp(-0.5 * zs * zs), torch.zeros_like(z))


def mass(alpha: Tensor, beta: Tensor) -> Tensor:
    """``Phi(beta) - Phi(alpha)`` without cancellation, ONNX-safe (serving path).

    Both bounds in the lower half: ``Phi(beta) - Phi(alpha)``; both in the upper half: the
    mirror ``Phi(-alpha) - Phi(-beta)``; across the median: ``1 - Phi(alpha) - Phi(-beta)``.
    ``ndtr`` keeps relative accuracy in the lower tail, so each form is accurate.
    """
    lower = _math.ndtr(beta) - _math.ndtr(alpha)
    upper = _math.ndtr(-alpha) - _math.ndtr(-beta)
    middle = 1 - _math.ndtr(alpha) - _math.ndtr(-beta)
    return torch.where(beta <= 0, lower, torch.where(alpha >= 0, upper, middle))


def log_mass(alpha: Tensor, beta: Tensor) -> Tensor:
    """``log(Phi(beta) - Phi(alpha))`` for the training path, with finite gradients.

    The same three regions as :func:`mass`, with ``log_ndtr``; inputs of the branches that
    are not selected are replaced by harmless values, so their gradients stay finite.
    """
    log_ndtr: Callable[[Tensor], Tensor] = _math.log_ndtr
    lower, upper = beta <= 0, alpha >= 0
    al = torch.where(lower, alpha, torch.full_like(alpha, -1.0))
    bl = torch.where(lower, beta, torch.zeros_like(beta))
    lb = log_ndtr(bl)
    v_lower = lb + torch.log(-torch.expm1(log_ndtr(al) - lb))
    au = torch.where(upper, alpha, torch.zeros_like(alpha))
    bu = torch.where(upper, beta, torch.ones_like(beta))
    la = log_ndtr(-au)
    v_upper = la + torch.log(-torch.expm1(log_ndtr(-bu) - la))
    am = torch.where(lower | upper, torch.full_like(alpha, -1.0), alpha)
    bm = torch.where(lower | upper, torch.ones_like(beta), beta)
    v_middle = torch.log1p(-(torch.exp(log_ndtr(am)) + torch.exp(log_ndtr(-bm))))
    return torch.where(lower, v_lower, torch.where(upper, v_upper, v_middle))


def log_mass_safe(alpha: Tensor, beta: Tensor) -> Tensor:
    """``log(Phi(beta) - Phi(alpha))`` from ONNX-safe operations (serving path).

    The regions of :func:`log_mass`, with :func:`kleros._math.log_ndtr_safe`, so that the mass
    of an interval far in a tail (``Phi(-15) = 4e-51``, below float32's range) stays finite.
    The middle region keeps :func:`mass`, which is at least 0.19 there for intervals that are
    not narrow.
    """
    log_ndtr = _math.log_ndtr_safe
    lower, upper = beta <= 0, alpha >= 0
    al = torch.where(lower, alpha, torch.full_like(alpha, -1.0))
    bl = torch.where(lower, beta, torch.zeros_like(beta))
    lb = log_ndtr(bl)
    v_lower = lb + torch.log(-_math.expm1(log_ndtr(al) - lb))
    au = torch.where(upper, alpha, torch.zeros_like(alpha))
    bu = torch.where(upper, beta, torch.ones_like(beta))
    la = log_ndtr(-au)
    v_upper = la + torch.log(-_math.expm1(log_ndtr(-bu) - la))
    am = torch.where(lower | upper, torch.full_like(alpha, -1.0), alpha)
    bm = torch.where(lower | upper, torch.ones_like(beta), beta)
    v_middle = torch.log(mass(am, bm))
    return torch.where(lower, v_lower, torch.where(upper, v_upper, v_middle))


def log_pdf(z: Tensor) -> Tensor:
    """Return the standard normal log density, ``-inf`` at infinite ``z`` (ONNX-safe)."""
    finite = torch.isfinite(z)
    zs = torch.where(finite, z, torch.zeros_like(z))
    lp = -0.5 * zs * zs - _math.LOG_SQRT_2PI
    return torch.where(finite, lp, torch.full_like(z, -math.inf))


def scaled_pdf(alpha: Tensor, beta: Tensor) -> Callable[[Tensor], Tensor]:
    """Return the normal density divided by its value at the point of the interval nearest 0.

    Ratios of integrals over the interval (its cdf, moments and quantiles) do not depend on
    the factor, and the scaled density stays near 1 on the interval, so it cannot underflow
    when the interval lies far in a tail (at ``alpha = 20`` the density itself is ``5e-88``).
    """
    c = torch.minimum(torch.maximum(torch.zeros_like(alpha), alpha), beta)

    def f(t: Tensor) -> Tensor:
        return torch.exp(-0.5 * (t - c) * (t + c))

    return f


# Gauss-Legendre, 5 points on [-1, 1]: exact for polynomials of degree 9; on intervals
# narrower than NARROW standard deviations its error is below 1e-12 for these integrands.
_GL_NODES = (0.0, -0.5384693101056831, 0.5384693101056831, -0.9061798459386640, 0.9061798459386640)
_GL_WEIGHTS = (
    0.5688888888888889,
    0.4786286704993665,
    0.4786286704993665,
    0.2369268850561891,
    0.2369268850561891,
)
NARROW = 0.5
MOMENT_PIECES = 4


def integrate(f: Callable[[Tensor], Tensor], a: Tensor, b: Tensor, pieces: int = 1) -> Tensor:
    """Return ``int_a^b f(t) dt`` by 5-point Gauss-Legendre quadrature (ONNX-safe).

    ``pieces`` splits ``[a, b]`` into that many equal parts, each with its own five points.
    """
    width = (b - a) / pieces
    total = torch.zeros_like(a)
    for k in range(pieces):
        lo = a + k * width
        total = total + integrate_around(f, lo + width / 2, width / 2)
    return total


def integrate_around(f: Callable[[Tensor], Tensor], mid: Tensor, half: Tensor) -> Tensor:
    """Return the integral of ``f`` over ``[mid - half, mid + half]``, by the same quadrature.

    For an interval whose width is known: ``b - a`` of two rounded ends loses the digits
    of a width far below their size (1e-3 of a width of 5e-5 around 0.5, in float32).
    """
    part = torch.zeros_like(mid)
    for x, w in zip(_GL_NODES, _GL_WEIGHTS, strict=True):
        part = part + w * f(mid + half * x)
    return part * half


def narrow_moments(alpha: Tensor, beta: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Return mass, mean and variance (standard units) of a narrow interval, centred.

    For ``beta - alpha < NARROW`` the closed forms cancel: ``Phi(beta) - Phi(alpha)`` and
    ``pdf(alpha) - pdf(beta)`` subtract nearly equal values. Quadrature on ``[alpha, beta]``
    does not, and the variance integrates ``(t - mean)^2`` directly.
    """
    # The ratios below do not depend on the factor of the scaled density. Far in a tail it
    # still falls by exp(-|c| (beta - alpha)) over the interval, up to e^-10 at |c| = 20:
    # four pieces keep the quadrature exact to rounding there.
    f = scaled_pdf(alpha, beta)
    scaled_mass = integrate(f, alpha, beta, MOMENT_PIECES)
    mean = integrate(lambda t: t * f(t), alpha, beta, MOMENT_PIECES) / scaled_mass
    var = integrate(lambda t: (t - mean) ** 2 * f(t), alpha, beta, MOMENT_PIECES) / scaled_mass
    return integrate(pdf, alpha, beta), mean, var


NEWTON_STEPS = 4


def narrow_quantile(alpha: Tensor, beta: Tensor, q: Tensor) -> Tensor:
    """Solve ``int_alpha^z pdf = q * int_alpha^beta pdf`` for ``z`` in a narrow interval.

    Newton's method from the linear guess ``alpha + q (beta - alpha)``, with the quadrature
    cdf: the density varies little over a narrow interval, so four steps converge to
    rounding (quadratic convergence), with far fewer operations than bisection.
    """
    f = scaled_pdf(alpha, beta)  # no underflow far in a tail; Newton's step is scale-free
    total = integrate(f, alpha, beta)
    z = alpha + q * (beta - alpha)
    for _ in range(NEWTON_STEPS):
        z = z - (integrate(f, alpha, z) - q * total) / f(z)
        z = torch.minimum(torch.maximum(z, alpha), beta)
    return z
