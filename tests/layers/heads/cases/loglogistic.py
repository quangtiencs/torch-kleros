"""The cases of the heads in ``kleros.layers.heads.loglogistic``."""

import numpy as np
from scipy import special, stats

import kleros
from cases._case import Case, InfiniteMomentsReference, _np


def _cases() -> list[Case]:
    out: list[Case] = []
    for e in ((), (2,), (2, 3)):
        out += [
            Case(
                kleros.layers.IndependentLogLogistic,
                {"event_shape": e},
                lambda p: InfiniteMomentsReference(
                    stats.fisk(_np(p)["concentration"], scale=_np(p)["scale"])
                ),
                lambda p, y: stats.fisk.cdf(y, p["concentration"], scale=p["scale"]),
                lambda p, q: stats.fisk.ppf(q, p["concentration"], scale=p["scale"]),
                True,
                positive_support=True,
                # scipy's sf rounds to 0 beyond y^c = 1e16, where a tail index near 1
                # still holds most of the excess.
                ref_sf=lambda p, y: special.expit(-p["concentration"] * np.log(y / p["scale"])),
                mean_exists=lambda p: p["concentration"] > 1,
                lower_exists=lambda p: p["concentration"] > 0.5,
                scale_statistic="geometric",
            ),
        ]
    return out


CASES = _cases()
