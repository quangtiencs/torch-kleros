"""The cases of the heads in ``kleros.layers.heads.power_spherical``."""

import numpy as np
import torch
from scipy import special

import kleros
from cases._case import Case, Params, _no_cdf, _np


def _uniform_perpendicular(mu: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Uniform unit vectors orthogonal to each row of ``mu``, by projection."""
    g = rng.standard_normal(mu.shape)
    g = g - (g * mu).sum(-1, keepdims=True) * mu
    return g / np.linalg.norm(g, axis=-1, keepdims=True)


class _PowerSphericalReference:
    """The power spherical density of De Cao and Aziz (2020), with scipy, row by row."""

    def __init__(self, p: Params) -> None:
        q = _np(p)
        self.mu, self.k = q["loc"], q["concentration"]
        self.d = self.mu.shape[-1]

    def log_prob(self, y: torch.Tensor) -> torch.Tensor:
        t = (self.mu * y.detach().double().numpy()).sum(-1)
        b = (self.d - 1) / 2
        a = b + self.k
        log_norm = (
            (a + b) * np.log(2) + b * np.log(np.pi) + special.gammaln(a) - special.gammaln(a + b)
        )
        return torch.as_tensor(self.k * np.log1p(t) - log_norm)

    def sample(self) -> torch.Tensor:
        rng = np.random.default_rng(1)
        b = (self.d - 1) / 2
        s = rng.beta(b + self.k, b)
        t = (2 * s - 1)[..., None]
        v = _uniform_perpendicular(self.mu, rng)
        y = t * self.mu + np.sqrt(1 - t * t) * v
        return torch.as_tensor(y / np.linalg.norm(y, axis=-1, keepdims=True))

    @property
    def mean(self) -> torch.Tensor:
        return torch.as_tensor((self.k / (self.k + self.d - 1))[..., None] * self.mu)

    @property
    def stddev(self) -> torch.Tensor:
        # TFP's covariance: (2k + d - 1) / ((k + d - 1)^2 (k + d)) ((k + d - 1) I - k mu mu^T).
        k, d = self.k[..., None], self.d
        c = (2 * k + d - 1) / ((k + d - 1) ** 2 * (k + d))
        return torch.as_tensor(np.sqrt(c * ((k + d - 1) - k * self.mu**2)))


def _cases() -> list[Case]:
    out: list[Case] = []
    for shape in ((3,), (2, 4)):
        out.append(
            Case(
                kleros.layers.PowerSpherical,
                {"event_shape": shape},
                _PowerSphericalReference,
                _no_cdf,
                None,
                False,
                torch_equivalent=False,
                directional=True,
                quantile_tol=1e-4,
            )
        )
    return out


CASES = _cases()
