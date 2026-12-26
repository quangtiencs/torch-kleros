"""The cases of the heads in ``kleros.layers.heads.dagum``."""

import numpy as np
from scipy import stats

import kleros
from cases._case import Case, InfiniteMomentsReference, _np


def _cases() -> list[Case]:
    out: list[Case] = []
    for e in ((), (2,), (2, 3)):
        out += [
            Case(
                kleros.layers.IndependentDagum,
                {"event_shape": e},
                lambda p: InfiniteMomentsReference(
                    stats.burr(_np(p)["concentration"], _np(p)["shape"], scale=_np(p)["scale"])
                ),
                lambda p, y: stats.burr.cdf(y, p["concentration"], p["shape"], scale=p["scale"]),
                lambda p, q: stats.burr.ppf(q, p["concentration"], p["shape"], scale=p["scale"]),
                True,
                positive_support=True,
                # 1 - (1 + z^-a)^-p from its logs: scipy's sf rounds to 0 in the far tail.
                ref_sf=lambda p, y: (
                    -np.expm1(
                        -p["shape"]
                        * np.logaddexp(0.0, -p["concentration"] * np.log(y / p["scale"]))
                    )
                ),
                mean_exists=lambda p: p["concentration"] > 1,
                lower_exists=lambda p: (p["concentration"] > 0.5) & (p["shape"] <= 20),
                scale_statistic="geometric",
            ),
        ]
    return out


CASES = _cases()
