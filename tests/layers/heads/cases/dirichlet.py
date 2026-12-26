"""The cases of the heads in ``kleros.layers.heads.dirichlet``."""

import numpy as np
import torch.distributions as td
from scipy import stats

import kleros
from cases._case import Case


def _dirichlet_marginal(p: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    a = p["concentration"]
    return a, a.sum(-1, keepdims=True) - a


def _cases() -> list[Case]:
    out: list[Case] = []
    for shape in ((2,), (4,), (2, 3)):
        out.append(
            Case(
                kleros.layers.Dirichlet,
                {"event_shape": shape},
                lambda p: td.Dirichlet(p["concentration"]),
                lambda p, y: stats.beta.cdf(y, *_dirichlet_marginal(p)),
                lambda p, q: stats.beta.ppf(q, *_dirichlet_marginal(p)),
                False,
                positive_support=True,
                support_end=1.0,
                quantile_tol=1e-4,
                # The cdf of one element needs the whole concentration vector.
                extra={"marginal": lambda p: dict(zip("ab", _dirichlet_marginal(p), strict=True))},
                ref_sf=lambda m, y: stats.beta.sf(y, m["a"], m["b"]),
            )
        )
    return out


CASES = _cases()
