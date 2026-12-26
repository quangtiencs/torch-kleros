"""The cases of the heads in ``kleros.layers.heads.student_t_learned_df``."""

import torch.distributions as td
from scipy import stats

import kleros
from cases._case import Case


def _cases() -> list[Case]:
    out: list[Case] = []
    for e in ((), (2,), (2, 3)):
        out.append(
            Case(
                kleros.layers.IndependentStudentTLearnedDf,
                {"event_shape": e},
                lambda p: td.StudentT(p["df"], p["loc"], p["scale"]),
                lambda p, y: stats.t.cdf(y, p["df"], p["loc"], p["scale"]),
                lambda p, q: stats.t.ppf(q, p["df"], p["loc"], p["scale"]),
                True,
            )
        )
    return out


CASES = _cases()
