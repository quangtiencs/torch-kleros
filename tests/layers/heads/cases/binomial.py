"""The cases of the heads in ``kleros.layers.heads.binomial``."""

import torch.distributions as td
from scipy import stats

import kleros
from cases._case import Case, _expit


def _cases() -> list[Case]:
    out: list[Case] = []
    for kwargs in (
        {"event_shape": (), "total_count": 12},
        {"event_shape": (3,), "total_count": 40},
    ):
        out.append(
            Case(
                kleros.layers.IndependentBinomial,
                kwargs,
                lambda p: td.Binomial(total_count=p["total_count"], logits=p["logits"]),
                lambda p, y: stats.binom.cdf(y, p["total_count"], _expit(p["logits"])),
                lambda p, q: stats.binom.ppf(q, p["total_count"], _expit(p["logits"])),
                True,
                discrete=True,
            )
        )
    return out


CASES = _cases()
