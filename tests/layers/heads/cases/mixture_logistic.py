"""The cases of the heads in ``kleros.layers.heads.mixture_logistic``."""

from scipy import stats

import kleros
from cases._case import Case, _ScipyMixture, _tensors


def _cases() -> list[Case]:
    out: list[Case] = []
    for e in ((), (2,), (2, 3)):
        out += [
            Case(
                kleros.layers.IndependentMixtureLogistic,
                {"event_shape": e, "num_components": 3},
                lambda p: _ScipyMixture(p, stats.logistic),
                lambda p, y: _ScipyMixture(_tensors(p), stats.logistic).cdf(y),
                None,
                False,
                ref_sf=lambda p, y: _ScipyMixture(_tensors(p), stats.logistic).sf(y),
            ),
        ]
    return out


CASES = _cases()
