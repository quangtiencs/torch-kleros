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
    log_ndtr: Callable[[Tensor], Tensor] = torch.special.log_ndtr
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


def integrate(f: Callable[[Tensor], Tensor], a: Tensor, b: Tensor) -> Tensor:
    """Return ``int_a^b f(t) dt`` by 5-point Gauss-Legendre quadrature (ONNX-safe)."""
    mid, half = (a + b) / 2, (b - a) / 2
    total = torch.zeros_like(mid)
    for x, w in zip(_GL_NODES, _GL_WEIGHTS, strict=True):
        total = total + w * f(mid + half * x)
    return total * half


def narrow_moments(alpha: Tensor, beta: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Return mass, mean and variance (standard units) of a narrow interval, centred.

    For ``beta - alpha < NARROW`` the closed forms cancel: ``Phi(beta) - Phi(alpha)`` and
    ``pdf(alpha) - pdf(beta)`` subtract nearly equal values. Quadrature on ``[alpha, beta]``
    does not, and the variance integrates ``(t - mean)^2`` directly.
    """
    mass_ = integrate(pdf, alpha, beta)
    mean = integrate(lambda t: t * pdf(t), alpha, beta) / mass_
    var = integrate(lambda t: (t - mean) ** 2 * pdf(t), alpha, beta) / mass_
    return mass_, mean, var


NEWTON_STEPS = 4


def narrow_quantile(alpha: Tensor, beta: Tensor, q: Tensor) -> Tensor:
    """Solve ``int_alpha^z pdf = q * int_alpha^beta pdf`` for ``z`` in a narrow interval.

    Newton's method from the linear guess ``alpha + q (beta - alpha)``, with the quadrature
    cdf: the density varies little over a narrow interval, so four steps converge to
    rounding (quadratic convergence), with far fewer operations than bisection.
    """
    total = integrate(pdf, alpha, beta)
    z = alpha + q * (beta - alpha)
    for _ in range(NEWTON_STEPS):
        z = z - (integrate(pdf, alpha, z) - q * total) / pdf(z)
        z = torch.minimum(torch.maximum(z, alpha), beta)
    return z
