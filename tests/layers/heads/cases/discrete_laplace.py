"""The cases of the heads in ``kleros.layers.heads.discrete_laplace``."""

import numpy as np
import torch

import kleros
from cases._case import Case, Params, _np


class _DiscreteLaplaceReference:
    """Asymmetric discrete Laplace reference: difference of two geometric variables."""

    def __init__(self, p: Params) -> None:
        q = _np(p)
        self.s1, self.s2 = q["rate_pos"], q["rate_neg"]
        self.p1, self.p2 = self.s1 / (1 + self.s1), self.s2 / (1 + self.s2)

    def log_prob(self, y: torch.Tensor) -> torch.Tensor:
        v = y.detach().double().numpy()
        valid = np.isfinite(v) & (v == np.floor(v))
        k = np.where(valid, v, 0.0)
        lp = -np.log(1 + self.s1 + self.s2) + np.where(
            k >= 0, k * np.log(self.p1), (-k) * np.log(self.p2)
        )
        return torch.as_tensor(np.where(valid, lp, -np.inf))

    def sample(self) -> torch.Tensor:
        rng = np.random.default_rng(1)
        g1 = rng.geometric(1 / (1 + self.s1)) - 1
        g2 = rng.geometric(1 / (1 + self.s2)) - 1
        return torch.as_tensor((g1 - g2).astype(np.float64))

    @property
    def mean(self) -> torch.Tensor:
        return torch.as_tensor(self.s1 - self.s2)

    @property
    def stddev(self) -> torch.Tensor:
        return torch.as_tensor(np.sqrt(self.s1 * (1 + self.s1) + self.s2 * (1 + self.s2)))


def _discrete_laplace_cdf(p: dict[str, np.ndarray], y: np.ndarray) -> np.ndarray:
    s1, s2 = p["rate_pos"], p["rate_neg"]
    p1, p2 = s1 / (1 + s1), s2 / (1 + s2)
    k = np.floor(y)
    denom = 1 + s1 + s2
    lower = ((1 + s2) / denom) * np.power(p2, np.maximum(-k, 1.0))
    upper = 1 - (s1 / denom) * np.power(p1, np.maximum(k, 0.0))
    return np.where(k < 0, lower, upper)


def _discrete_laplace_ppf(p: dict[str, np.ndarray], q: float) -> np.ndarray:
    s1, s2 = p["rate_pos"], p["rate_neg"]
    p1, p2 = s1 / (1 + s1), s2 / (1 + s2)
    denom = 1 + s1 + s2
    f_neg1 = s2 / denom
    f_zero = (1 + s2) / denom
    k_neg = np.minimum(
        np.ceil(-np.log(np.clip(q * denom / (1 + s2), 1e-300, 1.0)) / np.log(p2)), -1
    )
    k_pos = np.maximum(np.ceil(np.log(np.clip((1 - q) * denom / s1, 1e-300, 1.0)) / np.log(p1)), 1)
    return np.where(q <= f_neg1, k_neg, np.where(q <= f_zero, 0.0, k_pos))


def _cases() -> list[Case]:
    out: list[Case] = []
    for e in ((), (3,)):
        out.append(
            Case(
                kleros.layers.IndependentDiscreteLaplace,
                {"event_shape": e},
                _DiscreteLaplaceReference,
                _discrete_laplace_cdf,
                _discrete_laplace_ppf,
                True,
                discrete=True,
                torch_equivalent=False,
            )
        )
    return out


CASES = _cases()
