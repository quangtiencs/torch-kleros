"""The cases of the heads in ``kleros.layers.heads.hurdle_gamma``."""

from scipy import stats

import kleros
from cases._case import Case, _GateReference, _tensors


def _gamma(q):
    return stats.gamma(q["concentration"], scale=q["scale"])


def _cases() -> list[Case]:
    out: list[Case] = []
    for e in ((), (2,), (2, 3)):
        out += [
            Case(
                kleros.layers.IndependentHurdleGamma,
                {"event_shape": e},
                lambda p: _GateReference(p, _gamma, True),
                lambda p, y: _GateReference(_tensors(p), _gamma, True).cdf(y),
                None,
                False,
                torch_equivalent=False,
                zero_atom=True,
                quantile_tol=1e-4,
            ),
        ]
    return out


CASES = _cases()
