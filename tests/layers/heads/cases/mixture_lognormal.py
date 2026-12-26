"""The cases of the heads in ``kleros.layers.heads.mixture_lognormal``."""

import numpy as np
from scipy import stats

import kleros
from cases._case import Case, _ScipyMixture, _tensors


def _cases() -> list[Case]:
    out: list[Case] = []
    for e in ((), (2,), (2, 3)):
        out += [
            Case(
                kleros.layers.IndependentMixtureLogNormal,
                {"event_shape": e, "num_components": 3},
                lambda p: _ScipyMixture(p, lambda m, s: stats.lognorm(s, scale=np.exp(m))),
                lambda p, y: _ScipyMixture(
                    _tensors(p), lambda m, s: stats.lognorm(s, scale=np.exp(m))
                ).cdf(y),
                None,
                False,
                ref_sf=lambda p, y: _ScipyMixture(
                    _tensors(p), lambda m, s: stats.lognorm(s, scale=np.exp(m))
                ).sf(y),
                positive_support=True,
                log_target=True,
            ),
        ]
    return out


CASES = _cases()
