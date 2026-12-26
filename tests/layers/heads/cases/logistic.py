"""The cases of the heads in ``kleros.layers.heads.logistic``."""

from scipy import stats

import kleros
from cases._case import Case, ScipyReference, _np


def _cases() -> list[Case]:
    out: list[Case] = []
    for e in ((), (2,), (2, 3)):
        out += [
            Case(
                kleros.layers.IndependentLogistic,
                {"event_shape": e},
                lambda p: ScipyReference(stats.logistic(*_np(p).values())),
                lambda p, y: stats.logistic.cdf(y, p["loc"], p["scale"]),
                lambda p, q: stats.logistic.ppf(q, p["loc"], p["scale"]),
                True,
            ),
        ]
    return out


CASES = _cases()
