"""The cases of the heads in ``kleros.layers.heads.truncated_normal``."""

import numpy as np
import torch
from scipy import stats

import kleros
from cases._case import Case, ScipyReference


def _truncnorm(p, low: float, high: float):
    q = {k: v.detach().double().numpy() if isinstance(v, torch.Tensor) else v for k, v in p.items()}
    a, b = (low - q["loc"]) / q["scale"], (high - q["loc"]) / q["scale"]
    return stats.truncnorm(a, b, q["loc"], q["scale"])


def _truncnorm_mass_ok(low: float, high: float):
    """float32 is accurate when the interval keeps at least 0.1 % of the parent mass."""

    def ok(q: dict[str, np.ndarray]) -> np.ndarray:
        a, b = (low - q["loc"]) / q["scale"], (high - q["loc"]) / q["scale"]
        return (stats.norm.cdf(b) - stats.norm.cdf(a)) >= 1e-3

    return ok


def _cases() -> list[Case]:
    out: list[Case] = []
    for e in ((), (2,), (2, 3)):
        out += [
            Case(
                kleros.layers.IndependentTruncatedNormal,
                {"event_shape": e, "low": -1.0, "high": 2.5},
                lambda p: ScipyReference(_truncnorm(p, -1.0, 2.5)),
                lambda p, y: _truncnorm(p, -1.0, 2.5).cdf(y),
                lambda p, q: _truncnorm(p, -1.0, 2.5).ppf(q),
                True,
                torch_equivalent=False,
                bounded=True,
                float32_valid=_truncnorm_mass_ok(-1.0, 2.5),
            ),
            Case(
                kleros.layers.IndependentTruncatedNormal,
                {"event_shape": e, "low": 0.0},
                lambda p: ScipyReference(_truncnorm(p, 0.0, np.inf)),
                lambda p, y: _truncnorm(p, 0.0, np.inf).cdf(y),
                lambda p, q: _truncnorm(p, 0.0, np.inf).ppf(q),
                True,
                torch_equivalent=False,
                bounded=True,
                float32_valid=_truncnorm_mass_ok(0.0, np.inf),
            ),
        ]
    return out


CASES = _cases()
