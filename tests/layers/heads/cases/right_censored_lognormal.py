"""The cases of the heads in ``kleros.layers.heads.right_censored_lognormal``."""

import numpy as np
import torch.distributions as td
from scipy import stats

import kleros
from cases._case import Case


def _cases() -> list[Case]:
    out: list[Case] = []
    for e in ((), (3,)):
        out.append(
            Case(
                kleros.layers.IndependentRightCensoredLogNormal,
                {"event_shape": e},
                lambda p: td.LogNormal(p["loc"], p["scale"]),
                lambda p, y: stats.lognorm.cdf(y, p["scale"], scale=np.exp(p["loc"])),
                lambda p, q: stats.lognorm.ppf(q, p["scale"], scale=np.exp(p["loc"])),
                True,
                positive_support=True,
                log_target=True,
                torch_equivalent=False,
            )
        )
    return out


CASES = _cases()
