"""The cases of the heads in ``kleros.layers.heads.beta_binomial``."""

import numpy as np
import torch
from scipy import stats

import kleros
from cases._case import Case, Params, _np


def _beta_shapes(p: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    return p["proportion"] * p["concentration"], (1 - p["proportion"]) * p["concentration"]


class _BetaBinomialReference:
    """scipy's beta-binomial, a discrete reference with the methods the tests use."""

    def __init__(self, p: Params) -> None:
        q = _np(p)
        self.n = q["total_count"]
        self.a, self.b = _beta_shapes(q)

    def log_prob(self, y: torch.Tensor) -> torch.Tensor:
        return torch.as_tensor(
            stats.betabinom.logpmf(y.detach().double().numpy(), self.n, self.a, self.b)
        )

    def sample(self) -> torch.Tensor:
        rng = np.random.default_rng(1)
        return torch.as_tensor(
            stats.betabinom.rvs(self.n, self.a, self.b, random_state=rng)
        ).double()

    @property
    def mean(self) -> torch.Tensor:
        return torch.as_tensor(stats.betabinom.mean(self.n, self.a, self.b))

    @property
    def stddev(self) -> torch.Tensor:
        return torch.as_tensor(stats.betabinom.std(self.n, self.a, self.b))

    def entropy(self) -> torch.Tensor:
        return torch.as_tensor(stats.betabinom.entropy(self.n, self.a, self.b))


def _cases() -> list[Case]:
    out: list[Case] = []
    out.append(
        Case(
            kleros.layers.IndependentBetaBinomial,
            {"event_shape": (), "total_count": 15},
            _BetaBinomialReference,
            lambda p, y: stats.betabinom.cdf(y, p["total_count"], *_beta_shapes(p)),
            lambda p, q: stats.betabinom.ppf(q, p["total_count"], *_beta_shapes(p)),
            True,
            discrete=True,
            torch_equivalent=False,
        )
    )
    return out


CASES = _cases()
