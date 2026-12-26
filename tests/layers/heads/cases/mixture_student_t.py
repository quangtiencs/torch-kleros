"""The cases of the heads in ``kleros.layers.heads.mixture_student_t``."""

from scipy import stats

import kleros
from cases._case import Case, _ScipyMixture, _tensors


def _cases() -> list[Case]:
    out: list[Case] = []
    for e in ((), (2,), (2, 3)):
        out += [
            Case(
                kleros.layers.IndependentMixtureStudentT,
                {"event_shape": e, "num_components": 3, "df": 4.0},
                lambda p: _ScipyMixture(p, lambda m, s: stats.t(4.0, m, s)),
                lambda p, y: _ScipyMixture(_tensors(p), lambda m, s: stats.t(4.0, m, s)).cdf(y),
                None,
                False,
                ref_sf=lambda p, y: _ScipyMixture(_tensors(p), lambda m, s: stats.t(4.0, m, s)).sf(
                    y
                ),
                quantile_tol=1e-4,
            ),
        ]
    return out


CASES = _cases()
