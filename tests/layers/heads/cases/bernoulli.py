"""The cases of the heads in ``kleros.layers.heads.bernoulli``."""

import numpy as np
import torch.distributions as td
from scipy import stats

import kleros
from cases._case import Case


def _cases() -> list[Case]:
    out: list[Case] = []
    for e in ((), (2,), (2, 3)):
        out += [
            Case(
                kleros.layers.IndependentBernoulli,
                {"event_shape": e},
                lambda p: td.Bernoulli(logits=p["logits"]),
                lambda p, y: stats.bernoulli.cdf(y, 1 / (1 + np.exp(-p["logits"]))),
                lambda p, q: stats.bernoulli.ppf(q, 1 / (1 + np.exp(-p["logits"]))),
                True,
                discrete=True,
            ),
        ]
    for link in ("probit", "cloglog", "cauchit"):
        out.append(
            Case(
                kleros.layers.IndependentBernoulli,
                {"event_shape": (2,), "link": link},
                lambda p: td.Bernoulli(logits=p["logits"]),
                lambda p, y: stats.bernoulli.cdf(y, 1 / (1 + np.exp(-p["logits"]))),
                lambda p, q: stats.bernoulli.ppf(q, 1 / (1 + np.exp(-p["logits"]))),
                True,
                discrete=True,
            )
        )
    # A temperature other than 1 (design 0029): forward, init_bias_ and the exports divide by it.
    for link in ("logit", "probit"):
        out.append(
            Case(
                kleros.layers.IndependentBernoulli,
                {"event_shape": (2,), "link": link, "temperature": 2.5},
                lambda p: td.Bernoulli(logits=p["logits"]),
                lambda p, y: stats.bernoulli.cdf(y, 1 / (1 + np.exp(-p["logits"]))),
                lambda p, q: stats.bernoulli.ppf(q, 1 / (1 + np.exp(-p["logits"]))),
                True,
                discrete=True,
            )
        )
    return out


CASES = _cases()
