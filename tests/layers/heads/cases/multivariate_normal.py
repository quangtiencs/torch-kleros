"""The cases of the heads in ``kleros.layers.heads.multivariate_normal``."""

import torch.distributions as td
from scipy import stats

import kleros
from cases._case import Case, _row_norm


def _cases() -> list[Case]:
    out: list[Case] = []
    for size in (2, 3):
        out.append(
            Case(
                kleros.layers.MultivariateNormalTriL,
                {"event_shape": (size,)},
                lambda p: td.MultivariateNormal(p["loc"], scale_tril=p["scale_tril"]),
                lambda p, y: stats.norm.cdf(y, p["loc"], _row_norm(p["scale_tril"])),
                lambda p, q: stats.norm.ppf(q, p["loc"], _row_norm(p["scale_tril"])),
                True,
            )
        )
    return out


CASES = _cases()
