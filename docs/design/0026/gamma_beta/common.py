"""Shared helpers of the prototypes: the measurement tables of the brief (R, P, G, C)."""

import statistics
import time
from collections.abc import Callable

import torch
from torch import Tensor

from kleros import _math

F32, F64 = torch.float32, torch.float64

# lgamma(1 + a) = -gamma a + sum_k (-1)^k zeta(k) a^k / k, 40 terms: 1e-12 at a = 1/2.
_LG1P = _math._lgamma1p_series()
LG1P_SERIES_UPTO = 0.5


def lgamma1p(a: Tensor) -> Tensor:
    """Return ``lgamma(1 + a)`` with relative accuracy for small ``a`` (zeta series to 1/2).

    ``torch.lgamma(1 + a)`` rounds ``1 + a`` first: at ``a = 1e-4`` in float32 the result
    is off by 6e-4 of itself. Above 1/2 the value is not small and torch's is used.
    """
    small = a <= LG1P_SERIES_UPTO
    s = torch.where(small, a, torch.full_like(a, LG1P_SERIES_UPTO))
    poly = torch.zeros_like(s)
    for c in reversed(_LG1P):
        poly = c + s * poly
    series = s * (-_math.EULER_GAMMA + s * poly)
    big = torch.where(small, torch.ones_like(a), a)
    return torch.where(small, series, torch.lgamma(1 + big))


def rel_err(got: Tensor, ref: Tensor, floor: Tensor) -> Tensor:
    """``|got - ref| / max(|ref|, floor)`` in float64."""
    ref = ref.double()
    return (got.double() - ref).abs() / torch.maximum(ref.abs(), floor.double())


def time_ms(fn: Callable[[], Tensor], params: list[Tensor], repeats: int = 50) -> float:
    """Median time of ``fn()`` and the gradient of its sum in ``params``, in ms."""
    times = []
    for _ in range(repeats + 3):
        start = time.perf_counter()
        out = fn()
        torch.autograd.grad(out.sum(), params)
        times.append(time.perf_counter() - start)
    return 1000 * statistics.median(times[3:])


def fmt(x: float) -> str:
    if x != x:
        return "nan"
    if x == 0:
        return "0"
    return f"{x:.1e}"


def expm1(x: Tensor) -> Tensor:
    """``torch.expm1`` whose gradient stays accurate for very negative ``x``.

    torch's backward of ``expm1`` is ``grad * (result + 1)``: where ``expm1(x)`` rounds to
    -1 (below about -37 in float64 and -17 in float32) the derivative ``exp(x)`` becomes 0.
    Below -1, ``exp(x) - 1`` has no cancellation and its gradient is ``exp(x)``.
    """
    low = x < -1
    return torch.where(
        low,
        torch.exp(torch.where(low, x, -torch.ones_like(x))) - 1,
        torch.expm1(torch.where(low, -torch.ones_like(x), x)),
    )
