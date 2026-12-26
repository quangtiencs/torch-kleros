"""The cases of the heads in ``kleros.layers.heads.poisson``."""

import torch.distributions as td
from scipy import stats

import kleros
from cases._case import Case


def _cases() -> list[Case]:
    out: list[Case] = []
    for e in ((), (2,), (2, 3)):
        out += [
            Case(
                kleros.layers.IndependentPoisson,
                {"event_shape": e},
                lambda p: td.Poisson(p["rate"]),
                lambda p, y: stats.poisson.cdf(y, p["rate"]),
                lambda p, q: stats.poisson.ppf(q, p["rate"]),
                True,
                discrete=True,
            ),
        ]
    return out


CASES = _cases()
