"""The cases of the heads in ``kleros.layers.heads.laplace``."""

import torch.distributions as td
from scipy import stats

import kleros
from cases._case import Case


def _cases() -> list[Case]:
    out: list[Case] = []
    for e in ((), (2,), (2, 3)):
        out += [
            Case(
                kleros.layers.IndependentLaplace,
                {"event_shape": e},
                lambda p: td.Laplace(p["loc"], p["scale"]),
                lambda p, y: stats.laplace.cdf(y, p["loc"], p["scale"]),
                lambda p, q: stats.laplace.ppf(q, p["loc"], p["scale"]),
                True,
            ),
        ]
    return out


CASES = _cases()
