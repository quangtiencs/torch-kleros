"""The cases of the heads in ``kleros.layers.heads.stable``."""

import numpy as np
import torch
from scipy import stats

import kleros
from cases._case import Case, ScipyReference, _np

# alpha and beta per element of the stable cases: both sides of alpha = 1, skewed both ways.
_STABLE_SHAPES = {
    (): ([1.3], [0.4]),
    (2,): ([0.8, 1.7], [-0.5, 0.3]),
    (2, 3): ([0.6, 1.1, 1.5, 1.9, 0.9, 1.3], [0.2, -0.7, 0.5, 0.0, 0.9, -0.3]),
}


def _stable_init(head: kleros.layers.DistributionHead) -> None:
    from kleros.layers.heads.stable import raw_from_alpha

    alpha, beta = _STABLE_SHAPES[head.event_shape]
    with torch.no_grad():
        a = torch.tensor(alpha, dtype=torch.float64).reshape(head.event_shape)
        head.alpha_raw.copy_(raw_from_alpha(a))  # type: ignore[operator]
        head.beta_raw.copy_(torch.atanh(torch.tensor(beta).reshape(head.event_shape)))  # type: ignore[operator]


def _levy_stable(q: dict[str, np.ndarray]):
    """scipy's stable distribution in its default S1, from S0 distribution parameters.

    S0(alpha, beta, scale, loc) is S1 with loc - beta scale tan(pi alpha / 2), alpha != 1.
    By default scipy interpolates within 0.005 of zeta and of alpha = 1, which costs it
    1e-4 there; without those shortcuts it agrees with mpmath to 1e-13 at the values the
    contract draws. test_stable.py compares the head with mpmath where scipy fails.
    """
    a, b, s = q["alpha"], q["beta"], q["scale"]
    frozen = stats.levy_stable(a, b, loc=q["loc"] - b * s * np.tan(np.pi * a / 2), scale=s)
    frozen.dist.piecewise_x_tol_near_zeta = 0.0
    frozen.dist.piecewise_alpha_tol_near_one = 0.0
    return frozen


class _StableReference(ScipyReference):
    def __init__(self, p) -> None:
        super().__init__(_levy_stable(_np(p)))


def _stable_case(e: tuple[int, ...]) -> Case:
    return Case(
        kleros.layers.IndependentStable,
        {"event_shape": e},
        _StableReference,
        lambda p, y: _levy_stable(p).cdf(y),
        None,
        False,
        torch_equivalent=False,
        quartile_stats=True,
        extra={"init": _stable_init},
    )


def _cases() -> list[Case]:
    out: list[Case] = []
    out += [_stable_case(e) for e in ((), (2,), (2, 3))]
    return out


CASES = _cases()
