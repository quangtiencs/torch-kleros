"""The cases of the heads in ``kleros.layers.heads.student_t``."""

import torch.distributions as td
from scipy import stats

import kleros
from cases._case import Case


def _cases() -> list[Case]:
    out: list[Case] = []
    for e in ((), (2,), (2, 3)):
        for df in (4.0, 1.5, 0.8):
            out.append(
                Case(
                    kleros.layers.IndependentStudentT,
                    {"event_shape": e, "df": df},
                    lambda p, df=df: td.StudentT(df, p["loc"], p["scale"]),
                    lambda p, y, df=df: stats.t.cdf(y, df, p["loc"], p["scale"]),
                    lambda p, q, df=df: stats.t.ppf(q, df, p["loc"], p["scale"]),
                    True,
                )
            )
    return out


CASES = _cases()
