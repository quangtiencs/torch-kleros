"""The cases of the heads in ``kleros.layers.heads.kumaraswamy``."""

import numpy as np
import torch
import torch.distributions as td

import kleros
from cases._case import Case


class KumaraswamyReference(td.Kumaraswamy):
    """torch's Kumaraswamy with the log density in closed form.

    torch composes transforms, whose log density is off by 1e-6 near ``y = 1`` in
    float64; ``log(ab) + (a - 1) log y + (b - 1) log(1 - y^a)``, with
    ``log(1 - y^a) = log(-expm1(a log y))``, is exact there.
    """

    def log_prob(self, value: torch.Tensor) -> torch.Tensor:
        a, b = self.concentration1, self.concentration0
        log_y = torch.log(value)
        return torch.log(a * b) + (a - 1) * log_y + (b - 1) * torch.log(-torch.expm1(a * log_y))


def _cases() -> list[Case]:
    out: list[Case] = []
    for e in ((), (2,), (2, 3)):
        out += [
            Case(
                kleros.layers.IndependentKumaraswamy,
                {"event_shape": e},
                lambda p: KumaraswamyReference(p["concentration1"], p["concentration0"]),
                lambda p, y: -np.expm1(p["concentration0"] * np.log1p(-(y ** p["concentration1"]))),
                lambda p, q: (
                    (-np.expm1(np.log1p(-q) / p["concentration0"])) ** (1 / p["concentration1"])
                ),
                True,
                positive_support=True,
                support_end=1.0,
                ref_sf=lambda p, y: np.exp(
                    p["concentration0"] * np.log1p(-(y ** p["concentration1"]))
                ),
                # A small concentration0 puts mass within 2^-52 of 1, where float64 rounds
                # the draws: P(Y > 1 - 2^-52) is about (concentration1 2^-52)^concentration0.
                mc_valid=lambda p: (
                    p["concentration0"] * np.log(p["concentration1"] * 2.0**-52) < np.log(1e-4)
                ),
            ),
        ]
    return out


CASES = _cases()
