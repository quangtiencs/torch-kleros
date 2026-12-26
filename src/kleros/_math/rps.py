"""The ranked probability score by Parseval's theorem (design 0026)."""

import math
from collections.abc import Callable

import torch
from torch import Tensor


def sin_minus_x(x: Tensor) -> Tensor:
    """Return ``sin(x) - x`` to relative accuracy, a nested series below ``|x| = 1``."""
    small = x.abs() < 1
    xs = torch.where(small, x, torch.zeros_like(x))
    x2 = xs * xs
    acc = torch.ones_like(x)
    for k in (8, 7, 6, 5, 4, 3, 2):
        acc = 1 - x2 / ((2 * k) * (2 * k + 1)) * acc
    xb = torch.where(small, torch.ones_like(x), x)
    return torch.where(small, -xs * x2 / 6 * acc, torch.sin(xb) - xb)


def parseval_rps(
    y: Tensor,
    mean: Tensor,
    var: Tensor,
    offset: Callable[[Tensor], Tensor],
    log_rho: Callable[[Tensor], Tensor],
    residual: Callable[[Tensor], Tensor],
    *,
    nodes: int,
    tail: float,
    tail_scale: Tensor | float,
    upper: Tensor | None = None,
    spread: float = 2.0,
    c_max: Tensor | None = None,
) -> Tensor:
    """Return the ranked probability score of a distribution on ``0, 1, 2, ...`` at ``y``.

    For an integer ``m``, ``sum_k (F(k) - 1{m <= k})^2`` is, by Parseval's identity,
    ``(1/pi) int_0^pi |phi(theta) - e^(i m theta)|^2 / (4 sin^2(theta/2)) dtheta`` with
    ``phi = rho e^(i alpha)`` the characteristic function. The integrand is
    ``(1 - rho)^2 + 4 rho sin^2(psi/2)``, two non-negative terms, with
    ``psi = alpha - m theta = offset(m) theta + residual(theta)``: ``offset(m)`` is
    ``mean - m`` formed by the caller without cancellation, ``residual`` the rest of the
    phase to relative accuracy, and ``log_rho`` takes ``sin^2(theta/2)``; each takes and
    returns tensors with a trailing dim of nodes (``offset``: without it). The map
    ``tan(theta/2) = c tan(omega)``, ``c = min(1, spread / sd)``, keeps the integrand
    periodic, so the midpoint rule on ``nodes`` points converges geometrically; ``c_max``
    caps ``c`` near a singularity of ``phi``. A real
    target interpolates linearly between integers. A target beyond the window where each
    tail is below ``exp(-tail)`` by Bernstein's inequality (variance ``var``, scale
    ``tail_scale``), or beyond ``upper``, scores the window's edge plus the distance.
    """
    with torch.no_grad():
        reach = tail * tail_scale
        h = reach + torch.sqrt(reach * reach + 2 * tail * var)
        hi = torch.floor(mean + h)
        if upper is not None:
            hi = torch.minimum(hi, upper)
        lo = torch.minimum(torch.clamp(torch.ceil(mean - h), min=0.0), hi)
        sd = torch.sqrt(var)
        wide = sd > spread
        c = torch.where(
            wide, spread / torch.where(wide, sd, torch.ones_like(sd)), torch.ones_like(sd)
        )
        if c_max is not None:
            c = torch.minimum(c, c_max)
    yc = torch.minimum(torch.maximum(y, lo), hi)
    extra = (y - yc).abs()
    m = torch.floor(yc)
    t = (yc - m)[..., None]
    omega = [(j + 0.5) * (math.pi / 2) / nodes for j in range(nodes)]
    tan = torch.tensor([math.tan(o) for o in omega], dtype=y.dtype, device=y.device)
    weight = torch.tensor([1 / math.sin(o) ** 2 for o in omega], dtype=y.dtype, device=y.device)
    tt = c[..., None] * tan
    theta = 2 * torch.atan(tt)
    lr = log_rho(tt * tt / (1 + tt * tt))
    rho, gap = torch.exp(lr), -torch.expm1(lr)
    psi = offset(m)[..., None] * theta + residual(theta)
    base = gap * gap
    at_m = base + 4 * rho * torch.sin(psi / 2) ** 2
    at_next = base + 4 * rho * torch.sin((psi - theta) / 2) ** 2
    integrand = ((1 - t) * at_m + t * at_next) * weight
    return integrand.sum(-1) / (4 * nodes * c) + extra
