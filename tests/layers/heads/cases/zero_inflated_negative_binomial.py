"""The cases of the heads in ``kleros.layers.heads.zero_inflated_negative_binomial``."""

from scipy import stats

import kleros
from cases._case import Case, _GateReference, _tensors


def _nbinom(q):
    r, mu = q["concentration"], q["rate"]
    return stats.nbinom(r, r / (r + mu))


def _cases() -> list[Case]:
    out: list[Case] = []
    for e in ((), (2,), (2, 3)):
        out += [
            Case(
                kleros.layers.IndependentZeroInflatedNegativeBinomial,
                {"event_shape": e},
                lambda p: _GateReference(p, _nbinom, False),
                lambda p, y: _GateReference(_tensors(p), _nbinom, False).cdf(y),
                lambda p, q: _GateReference(_tensors(p), _nbinom, False).ppf(q),
                True,
                torch_equivalent=False,
                discrete=True,
            ),
        ]
    return out


CASES = _cases()
