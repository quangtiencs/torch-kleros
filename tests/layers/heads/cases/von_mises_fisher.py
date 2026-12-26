"""The cases of the heads in ``kleros.layers.heads.von_mises_fisher``."""

import numpy as np
import torch
from scipy import special, stats

import kleros
from cases._case import Case, Params, _no_cdf, _np


class _VonMisesFisherReference:
    """scipy's von Mises-Fisher distribution, row by row."""

    def __init__(self, p: Params) -> None:
        q = _np(p)
        self.mu, self.k = q["loc"], q["concentration"]
        self.d = self.mu.shape[-1]

    def log_prob(self, y: torch.Tensor) -> torch.Tensor:
        yy = y.detach().double().numpy()
        out = np.empty(yy.shape[:-1])
        for i in np.ndindex(out.shape):
            out[i] = stats.vonmises_fisher(self.mu[i], self.k[i]).logpdf(yy[i])
        return torch.as_tensor(out)

    def sample(self) -> torch.Tensor:
        rng = np.random.default_rng(1)
        out = np.empty(self.mu.shape)
        for i in np.ndindex(self.k.shape):
            out[i] = stats.vonmises_fisher(self.mu[i], self.k[i]).rvs(random_state=rng)
        return torch.as_tensor(out)

    def _ratio(self) -> np.ndarray:
        nu = self.d / 2 - 1
        return special.ive(nu + 1, self.k) / special.ive(nu, self.k)

    @property
    def mean(self) -> torch.Tensor:
        return torch.as_tensor(self._ratio()[..., None] * self.mu)

    @property
    def stddev(self) -> torch.Tensor:
        # TFP's covariance: h / k I + (1 - d h / k - h^2) mu mu^T, h = A(k).
        h, k = self._ratio()[..., None], self.k[..., None]
        return torch.as_tensor(np.sqrt(h / k + (1 - self.d * h / k - h * h) * self.mu**2))


def _cases() -> list[Case]:
    out: list[Case] = []
    for shape in ((2,), (3,), (2, 5)):
        out.append(
            Case(
                kleros.layers.VonMisesFisher,
                {"event_shape": shape},
                _VonMisesFisherReference,
                _no_cdf,
                None,
                False,
                torch_equivalent=False,
                directional=True,
            )
        )
    return out


CASES = _cases()
