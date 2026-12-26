"""The cases of the heads in ``kleros.layers.heads.hurdle_lognormal``."""

import numpy as np
from scipy import stats

import kleros
from cases._case import Case, _GateReference, _tensors


def _lognorm(q):
    return stats.lognorm(q["scale"], scale=np.exp(q["loc"]))


def _cases() -> list[Case]:
    out: list[Case] = []
    for e in ((), (2,), (2, 3)):
        out += [
            Case(
                kleros.layers.IndependentHurdleLogNormal,
                {"event_shape": e},
                lambda p: _GateReference(p, _lognorm, True),
                lambda p, y: _GateReference(_tensors(p), _lognorm, True).cdf(y),
                None,
                False,
                torch_equivalent=False,
                log_target=True,
                zero_atom=True,
            ),
        ]
    return out


CASES = _cases()
