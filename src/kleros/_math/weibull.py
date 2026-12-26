"""The moments of the Weibull distribution."""

import torch
from torch import Tensor

from kleros._math.basic import _zeta, expm1
from kleros._math.gamma import lgamma

# lgamma(1 + 2t) - 2 lgamma(1 + t) = sum_n (-1)^n zeta(n) (2^n - 2) / n * t^n, n >= 2.
_WEIBULL_SERIES = tuple((-1) ** n * _zeta(n) * (2**n - 2) / n for n in range(2, 50))


def weibull_moments(k: Tensor) -> tuple[Tensor, Tensor]:
    """Return ``Gamma(1 + 1/k)`` and ``sqrt(Gamma(1 + 2/k) - Gamma(1 + 1/k)^2)``.

    The variance factor is ``exp(2 lgamma(1 + 1/k)) * expm1(D)`` with
    ``D = lgamma(1 + 2/k) - 2 lgamma(1 + 1/k)`` from a zeta series for ``k >= 4``, so it
    does not cancel for large ``k``. Relative error in float32 below 7e-6 for ``k >= 0.1``
    and 1.5e-5 down to ``k = 0.05``, where the error of ``lgamma(1 + 2/k)`` grows with
    the value.
    """
    t = 1 / k
    lg1 = lgamma(1 + t)
    ts = t.clamp(max=0.25)
    series = torch.zeros_like(ts)
    for c in reversed(_WEIBULL_SERIES):
        series = (series + c) * ts
    series = series * ts
    direct = lgamma(1 + 2 * t) - 2 * lg1
    d = torch.where(k >= 4, series, direct)
    return torch.exp(lg1), torch.exp(lg1) * torch.sqrt(expm1(d))
