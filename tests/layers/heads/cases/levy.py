"""The cases of the heads in ``kleros.layers.heads.levy``."""

import torch
import torch.distributions as td
from scipy import stats

import kleros
from cases._case import Case


def _cases() -> list[Case]:
    out: list[Case] = []
    for e in ((), (2,), (2, 3)):
        out += [
            Case(
                kleros.layers.IndependentLevy,
                {"event_shape": e},
                lambda p: td.InverseGamma(torch.full_like(p["scale"], 0.5), p["scale"] / 2),
                lambda p, y: stats.levy.cdf(y, scale=p["scale"]),
                lambda p, q: stats.levy.ppf(q, scale=p["scale"]),
                True,
                positive_support=True,
                scale_statistic="harmonic",
            ),
        ]
    return out


CASES = _cases()
