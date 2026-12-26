"""The cases of the heads in ``kleros.layers.heads.asymmetric_laplace``."""

from scipy import stats

import kleros
from cases._case import Case, ScipyReference, _np


def _cases() -> list[Case]:
    out: list[Case] = []
    for e in ((), (2,), (2, 3)):
        out += [
            Case(
                kleros.layers.IndependentAsymmetricLaplace,
                {"event_shape": e},
                lambda p: ScipyReference(
                    stats.laplace_asymmetric(_np(p)["asymmetry"], _np(p)["loc"], _np(p)["scale"])
                ),
                lambda p, y: stats.laplace_asymmetric.cdf(y, p["asymmetry"], p["loc"], p["scale"]),
                lambda p, q: stats.laplace_asymmetric.ppf(q, p["asymmetry"], p["loc"], p["scale"]),
                True,
                torch_equivalent=False,
            ),
        ]
    return out


CASES = _cases()
