"""The cases of the heads in ``kleros.layers.heads.negative_binomial``."""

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
                kleros.layers.IndependentNegativeBinomial,
                {"event_shape": e},
                lambda p: td.NegativeBinomial(
                    total_count=p["concentration"],
                    logits=torch.log(p["rate"]) - torch.log(p["concentration"]),
                ),
                lambda p, y: stats.nbinom.cdf(
                    y, p["concentration"], p["concentration"] / (p["concentration"] + p["rate"])
                ),
                lambda p, q: stats.nbinom.ppf(
                    q, p["concentration"], p["concentration"] / (p["concentration"] + p["rate"])
                ),
                True,
                discrete=True,
            ),
        ]
    return out


CASES = _cases()
