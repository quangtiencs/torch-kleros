"""The cases of the heads in ``kleros.layers.heads.multivariate_normal_lowrank``."""

import torch.distributions as td
from scipy import stats

import kleros
from cases._case import Case, _lowrank_sigma


def _cases() -> list[Case]:
    out: list[Case] = []
    for size, rank in ((3, 1), (4, 2)):
        out.append(
            Case(
                kleros.layers.MultivariateNormalLowRank,
                {"event_shape": (size,), "rank": rank},
                lambda p: td.LowRankMultivariateNormal(
                    p["loc"], p["cov_factor"], p["scale_diag"] ** 2
                ),
                lambda p, y: stats.norm.cdf(y, p["loc"], _lowrank_sigma(p)),
                lambda p, q: stats.norm.ppf(q, p["loc"], _lowrank_sigma(p)),
                True,
            )
        )
    return out


CASES = _cases()
