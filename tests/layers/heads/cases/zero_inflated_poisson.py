"""The cases of the heads in ``kleros.layers.heads.zero_inflated_poisson``."""

from scipy import stats

import kleros
from cases._case import Case, _GateReference, _tensors


def _poisson(q):
    return stats.poisson(q["rate"])


def _cases() -> list[Case]:
    out: list[Case] = []
    for e in ((), (2,), (2, 3)):
        out += [
            Case(
                kleros.layers.IndependentZeroInflatedPoisson,
                {"event_shape": e},
                lambda p: _GateReference(p, _poisson, False),
                lambda p, y: _GateReference(_tensors(p), _poisson, False).cdf(y),
                lambda p, q: _GateReference(_tensors(p), _poisson, False).ppf(q),
                True,
                torch_equivalent=False,
                discrete=True,
            ),
        ]
    return out


CASES = _cases()
