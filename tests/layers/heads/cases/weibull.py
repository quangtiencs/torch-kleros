"""The cases of the heads in ``kleros.layers.heads.weibull``."""

import torch.distributions as td
from scipy import stats

import kleros
from cases._case import Case


def _cases() -> list[Case]:
    out: list[Case] = []
    for e in ((), (2,), (2, 3)):
        out += [
            Case(
                kleros.layers.IndependentWeibull,
                {"event_shape": e},
                lambda p: td.Weibull(p["scale"], p["concentration"]),
                lambda p, y: stats.weibull_min.cdf(y, p["concentration"], scale=p["scale"]),
                lambda p, q: stats.weibull_min.ppf(q, p["concentration"], scale=p["scale"]),
                True,
                positive_support=True,
                ref_sf=lambda p, y: stats.weibull_min.sf(y, p["concentration"], scale=p["scale"]),
            ),
        ]
    return out


CASES = _cases()
