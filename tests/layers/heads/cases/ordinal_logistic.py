"""The cases of the heads in ``kleros.layers.heads.ordinal_logistic``."""

import numpy as np
import torch
import torch.distributions as td

import kleros
from cases._case import Case, Params, _expit


def _ordinal_cumulative(p) -> np.ndarray:
    """P(y <= k) for k = 0, ..., K - 2, from the cutpoints, in float64."""
    q = {k: v.detach().double().numpy() if isinstance(v, torch.Tensor) else v for k, v in p.items()}
    return _expit(q["cutpoints"] - q["loc"][..., None])


def _ordinal_probs(p: Params) -> torch.Tensor:
    cum = _ordinal_cumulative(p)
    zeros, ones = np.zeros_like(cum[..., :1]), np.ones_like(cum[..., :1])
    return torch.as_tensor(np.diff(np.concatenate([zeros, cum, ones], -1), axis=-1))


def _ordinal_cdf(p: dict[str, np.ndarray], y: np.ndarray) -> np.ndarray:
    cum = _ordinal_cumulative(p)
    k = np.floor(y)
    index = np.clip(k, 0, cum.shape[-1] - 1).astype(int)[..., None]
    value = np.take_along_axis(cum, index, -1)[..., 0]
    return np.where(k < 0, 0.0, np.where(k >= cum.shape[-1], 1.0, value))


def _ordinal_ppf(p: dict[str, np.ndarray], q: float) -> np.ndarray:
    return (_ordinal_cumulative(p) < q).sum(-1).astype(float)


def _cases() -> list[Case]:
    out: list[Case] = []
    for kwargs in (
        {"num_categories": 4, "event_shape": ()},
        {"num_categories": 3, "event_shape": (2,)},
    ):
        out.append(
            Case(
                kleros.layers.IndependentOrdinalLogistic,
                kwargs,
                lambda p: td.Categorical(probs=_ordinal_probs(p)),
                _ordinal_cdf,
                _ordinal_ppf,
                True,
                discrete=True,
                ordered_classes=True,
            )
        )
    return out


CASES = _cases()
