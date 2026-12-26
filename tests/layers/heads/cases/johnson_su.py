"""The cases of the heads in ``kleros.layers.heads.johnson_su``."""

import mpmath
import numpy as np
import torch
from scipy import stats

import kleros
from cases._case import Case, ScipyReference, _np


class JohnsonSUReference(ScipyReference):
    """scipy's Johnson SU with moments from mpmath: scipy forms the variance in float64
    and overflows where the standard deviation is still finite (tailweight < 0.05)."""

    def __init__(self, p: dict[str, np.ndarray]) -> None:
        super().__init__(stats.johnsonsu(p["skewness"], p["tailweight"], p["loc"], p["scale"]))
        self.p = p

    @property
    def stddev(self) -> torch.Tensor:
        mpmath.mp.dps = 30

        def sd(g: float, d: float, s: float) -> float:
            w = mpmath.exp(1 / mpmath.mpf(d) ** 2)
            var = (w - 1) * (w * mpmath.cosh(2 * mpmath.mpf(g) / d) + 1) / 2
            return float(s * mpmath.sqrt(var))

        args = np.broadcast_arrays(self.p["skewness"], self.p["tailweight"], self.p["scale"])
        return torch.as_tensor(np.vectorize(sd)(*args))


def _cases() -> list[Case]:
    out: list[Case] = []
    for e in ((), (2,), (2, 3)):
        out += [
            Case(
                kleros.layers.IndependentJohnsonSU,
                {"event_shape": e},
                lambda p: JohnsonSUReference(_np(p)),
                lambda p, y: stats.johnsonsu.cdf(
                    y, p["skewness"], p["tailweight"], p["loc"], p["scale"]
                ),
                lambda p, q: stats.johnsonsu.ppf(
                    q, p["skewness"], p["tailweight"], p["loc"], p["scale"]
                ),
                True,
                torch_equivalent=False,
            ),
        ]
    return out


CASES = _cases()
