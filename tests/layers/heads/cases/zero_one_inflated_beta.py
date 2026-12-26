"""The cases of the heads in ``kleros.layers.heads.zero_one_inflated_beta``."""

import numpy as np
import torch
from scipy import stats

import kleros
from cases._case import Case, Params, _np


class _ZOIBReference:
    """Zero-one-inflated beta reference from scipy.stats.beta."""

    def __init__(self, p: Params) -> None:
        q = _np(p)
        logits = q["gate_logits"]
        w = np.exp(logits - logits.max(-1, keepdims=True))
        w /= w.sum(-1, keepdims=True)
        self.p0, self.pm, self.p1 = w[..., 0], w[..., 1], w[..., 2]
        self.mu, self.phi = q["proportion"], q["concentration"]
        self.a, self.b = self.mu * self.phi, (1 - self.mu) * self.phi

    def log_prob(self, y: torch.Tensor) -> torch.Tensor:
        v = y.detach().double().numpy()
        interior = (v > 0) & (v < 1)
        v_safe = np.where(interior, v, 0.5)
        lp_beta = stats.beta.logpdf(v_safe, self.a, self.b)
        lp = np.where(
            v == 0, np.log(self.p0), np.where(v == 1, np.log(self.p1), np.log(self.pm) + lp_beta)
        )
        return torch.as_tensor(np.where((v >= 0) & (v <= 1), lp, -np.inf))

    def sample(self) -> torch.Tensor:
        rng = np.random.default_rng(1)
        u = rng.random(self.p0.shape)
        draws = rng.beta(self.a, self.b)
        return torch.as_tensor(
            np.where(u < self.p0, 0.0, np.where(u >= self.p0 + self.pm, 1.0, draws))
        )

    @property
    def mean(self) -> torch.Tensor:
        return torch.as_tensor(self.p1 + self.pm * self.mu)

    @property
    def stddev(self) -> torch.Tensor:
        m = self.p1 + self.pm * self.mu
        v_beta = self.mu * (1 - self.mu) / (1 + self.phi)
        var = self.p0 * m**2 + self.p1 * (1 - m) ** 2 + self.pm * (v_beta + (self.mu - m) ** 2)
        return torch.as_tensor(np.sqrt(var))


def _zoib_cdf(p: dict[str, np.ndarray], y: np.ndarray) -> np.ndarray:
    logits = p["gate_logits"]
    w = np.exp(logits - logits.max(-1, keepdims=True))
    w /= w.sum(-1, keepdims=True)
    p0, pm = w[..., 0], w[..., 1]
    a, b = p["proportion"] * p["concentration"], (1 - p["proportion"]) * p["concentration"]
    c = p0 + pm * stats.beta.cdf(np.clip(y, 0.0, 1.0), a, b)
    return np.where(y < 0, 0.0, np.where(y >= 1, 1.0, c))


def _zoib_ppf(p: dict[str, np.ndarray], q: float) -> np.ndarray:
    logits = p["gate_logits"]
    w = np.exp(logits - logits.max(-1, keepdims=True))
    w /= w.sum(-1, keepdims=True)
    p0, pm = w[..., 0], w[..., 1]
    a, b = p["proportion"] * p["concentration"], (1 - p["proportion"]) * p["concentration"]
    level = np.clip((q - p0) / np.where(pm > 0, pm, 1.0), 1e-12, 1 - 1e-12)
    yq = stats.beta.ppf(level, a, b)
    return np.where(q <= p0, 0.0, np.where(q >= p0 + pm, 1.0, yq))


def _cases() -> list[Case]:
    out: list[Case] = []
    for e in ((), (3,)):
        out.append(
            Case(
                kleros.layers.IndependentZeroOneInflatedBeta,
                {"event_shape": e},
                _ZOIBReference,
                _zoib_cdf,
                _zoib_ppf,
                False,
                torch_equivalent=False,
                support_end=1.0,
                quantile_tol=1e-4,
            )
        )
    return out


CASES = _cases()
