"""The cases of the heads in ``kleros.layers.heads.tweedie``."""

import numpy as np
import torch
from scipy import special

import kleros
from cases._case import Case, _np, _tensors


class TweedieReference:
    """Compound Poisson-gamma reference: the series over every j that matters, in float64.

    ``log f(y) = logsumexp_j [log Pois(j; lam) + log Gamma(y; j alpha, gamma)]`` with
    ``gammaln`` over ``j`` from 1 to ``max(lam, j*) + 40 sqrt(max(lam, j*)) + 60``, where
    the terms are below e^-700 of the largest; the cdf weights ``P(j alpha, y / gamma)``.
    """

    def __init__(self, p, power: float) -> None:
        q = _np(p)
        self.mu, self.lam, self.power = q["rate"], q["event_rate"], power
        self.alpha = (2 - power) / (power - 1)
        self.gamma = self.mu / (self.lam * self.alpha)

    def _j(self, y: np.ndarray) -> np.ndarray:
        mode = self.lam * (np.maximum(y, 0.0) / self.mu) ** (2 - self.power)
        top = np.maximum(self.lam, mode).max(initial=1.0)
        return np.arange(1, int(top + 40 * np.sqrt(top) + 60), dtype=np.float64)

    def _log_pois(self, j: np.ndarray, lam: np.ndarray) -> np.ndarray:
        return -lam + j * np.log(lam) - special.gammaln(j + 1)

    def log_prob(self, y: torch.Tensor) -> torch.Tensor:
        v = y.detach().double().numpy()
        j = self._j(v)
        shape = np.broadcast_shapes(v.shape, self.lam.shape)
        lam, g, v = (np.broadcast_to(a, shape)[..., None] for a in (self.lam, self.gamma, v))
        a = j * self.alpha
        with np.errstate(divide="ignore", invalid="ignore"):
            vs = np.where(v > 0, v, 1.0)
            dens = (a - 1) * np.log(vs / g) - vs / g - special.gammaln(a) - np.log(g)
            lp = special.logsumexp(self._log_pois(j, lam) + dens, axis=-1)
        lp = np.where(v[..., 0] > 0, lp, np.where(v[..., 0] == 0, -lam[..., 0], -np.inf))
        return torch.as_tensor(lp)

    def cdf(self, y: np.ndarray) -> np.ndarray:
        j = self._j(y)
        shape = np.broadcast_shapes(y.shape, self.lam.shape)
        lam, g, v = (np.broadcast_to(a, shape)[..., None] for a in (self.lam, self.gamma, y))
        weights = np.exp(self._log_pois(j, lam))
        above = (weights * special.gammainc(j * self.alpha, np.maximum(v, 0.0) / g)).sum(-1)
        c = np.exp(-lam[..., 0]) + above
        return np.where(y < 0, 0.0, np.minimum(c, 1.0))

    def sample(self) -> torch.Tensor:
        rng = np.random.default_rng(1)
        n = rng.poisson(self.lam)
        amount = rng.gamma(np.maximum(n * self.alpha, 1e-300), self.gamma)
        return torch.as_tensor(np.where(n > 0, amount, 0.0))

    @property
    def mean(self) -> torch.Tensor:
        return torch.as_tensor(self.mu)

    @property
    def stddev(self) -> torch.Tensor:
        return torch.as_tensor(self.mu / np.sqrt(self.lam * (2 - self.power)))


def _tweedie_case(e: tuple[int, ...]) -> Case:
    # One power per event shape: near both ends and in the middle of (1, 2).
    power = {(): 1.5, (2,): 1.2}.get(e, 1.8)
    return Case(
        kleros.layers.IndependentTweedie,
        {"event_shape": e, "power": power},
        lambda p: TweedieReference(p, power),
        lambda p, y: TweedieReference(_tensors(p), power).cdf(y),
        None,
        False,
        torch_equivalent=False,
        zero_atom=True,
        no_quantiles=True,
    )


def _cases() -> list[Case]:
    out: list[Case] = []
    out += [_tweedie_case(e) for e in ((), (2,), (2, 3))]
    return out


CASES = _cases()
