"""The cases of the heads in ``kleros.layers.heads.gamma``."""

import torch.distributions as td
from scipy import stats

import kleros
from cases._case import Case


def _cases() -> list[Case]:
    out: list[Case] = []
    for e in ((), (2,), (2, 3)):
        out += [
            Case(
                kleros.layers.IndependentGamma,
                {"event_shape": e},
                lambda p: td.Gamma(p["concentration"], 1 / p["scale"]),
                lambda p, y: stats.gamma.cdf(y, p["concentration"], scale=p["scale"]),
                None,
                False,
                positive_support=True,
                quantile_tol=1e-4,
                ref_sf=lambda p, y: stats.gamma.sf(y, p["concentration"], scale=p["scale"]),
                # Beyond a concentration of 1e12 one float32 ulp of the mean is a sizeable
                # part of the spread: no method resolves the distribution (Notes).
                float32_valid=lambda p: p["concentration"] <= 1e12,
            ),
        ]
    return out


CASES = _cases()
