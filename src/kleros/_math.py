"""Shared numerical helpers.

Every function used on the serving path is built from ONNX-safe operations only (SPEC §8).
"""

import math
from collections.abc import Callable

import torch
from torch import Tensor

LOG_SQRT_2PI = 0.5 * math.log(2 * math.pi)
SQRT_2 = math.sqrt(2.0)


def normal_cdf(z: Tensor) -> Tensor:
    """Return the standard normal cdf via ``erf`` (ONNX-safe; saturates in float32 near 5.3)."""
    return 0.5 * (1 + torch.erf(z / SQRT_2))


def normal_log_pdf(z: Tensor) -> Tensor:
    """Return the log density of the standard normal."""
    return -0.5 * z * z - LOG_SQRT_2PI


def inverse_softplus(v: Tensor) -> Tensor:
    """Return the inverse of ``softplus`` for ``v > 0``, accurate for small and large ``v``."""
    return v + torch.log(-torch.expm1(-v))


def expm1(x: Tensor) -> Tensor:
    """Return ``exp(x) - 1`` with relative accuracy near 0, from ONNX-safe operations.

    ONNX has no ``Expm1``: the exporter writes ``exp(x) - 1``, which returns 0 for
    ``|x| < 6e-8`` in float32. Below ``|x| = 0.1`` this uses the Taylor series to ``x**6``
    (relative error below 2e-9); above, ``exp(x) - 1`` is accurate to about 6e-7.
    """
    small = x.abs() < 0.1
    t = torch.where(small, x, torch.zeros_like(x))
    series = t * (1 + t / 2 * (1 + t / 3 * (1 + t / 4 * (1 + t / 5 * (1 + t / 6)))))
    return torch.where(small, series, torch.exp(x) - 1)


def bisect(
    cdf: Callable[[Tensor], Tensor], lo: Tensor, hi: Tensor, levels: Tensor, steps: int
) -> Tensor:
    """Solve ``cdf(x) = levels`` by bisection between ``lo`` and ``hi``.

    ``lo``, ``hi`` and the result have shape ``[..., S]``; ``levels`` has shape ``[S]``.
    The loop is unrolled into ``steps`` iterations of ONNX-safe operations.
    """
    for _ in range(steps):
        mid = (lo + hi) / 2
        below = cdf(mid) < levels
        lo = torch.where(below, mid, lo)
        hi = torch.where(below, hi, mid)
    return (lo + hi) / 2


def open_uniform(
    shape: tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device,
    generator: torch.Generator | None,
) -> Tensor:
    """Draw U(0, 1) kept inside the open interval, so logs of u and 1 - u stay finite."""
    u = torch.rand(shape, dtype=dtype, device=device, generator=generator)
    info = torch.finfo(dtype)
    return u.clamp(min=info.tiny, max=1 - info.eps)
