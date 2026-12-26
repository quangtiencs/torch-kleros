"""The cases of the heads in ``kleros.layers.heads.discretized_logistic``."""

import numpy as np
import torch
from scipy import special

import kleros
from cases._case import Case, _expit


def _discretized_logistic_case(
    event_shape: tuple[int, ...], num_components: int, low: int, high: int
) -> Case:
    def cdf(p: dict[str, np.ndarray], y: np.ndarray) -> np.ndarray:
        return _DiscretizedLogisticReference(p, low, high).cdf(y)

    def ppf(p: dict[str, np.ndarray], q: float) -> np.ndarray:
        return _DiscretizedLogisticReference(p, low, high).ppf(q)

    return Case(
        kleros.layers.IndependentMixtureDiscretizedLogistic,
        {"event_shape": event_shape, "num_components": num_components, "low": low, "high": high},
        lambda p: _DiscretizedLogisticReference(p, low, high),
        cdf,
        ppf,
        True,
        discrete=True,
        torch_equivalent=False,
        bounded=True,
    )


class _DiscretizedLogisticReference:
    """The discretized logistic mixture in numpy float64, from its definition.

    Each cell's mass is a difference of logistic cdfs taken on the side of the cell where
    both are small, so that float64 keeps the tails.
    """

    def __init__(self, p, low: int, high: int) -> None:
        q = {
            k: np.asarray(v.detach().double() if isinstance(v, torch.Tensor) else v)
            for k, v in p.items()
        }
        self.w = np.exp(special.log_softmax(q["logits"], -1))
        self.loc, self.scale = q["loc"], q["scale"]
        self.low, self.high = low, high
        self.values = np.arange(low, high + 1, dtype=np.float64)

    def log_masses(self) -> np.ndarray:
        """Log masses ``[..., n]`` over ``low, ..., high``; the end values in log space."""
        j = self.values
        a = (j - 0.5 - self.loc[..., None]) / self.scale[..., None]
        b = (j + 0.5 - self.loc[..., None]) / self.scale[..., None]
        inner = np.where(a >= 0, _expit(-a) - _expit(-b), _expit(b) - _expit(a))
        with np.errstate(divide="ignore"):
            comp = np.log(inner)
        comp = np.where(j == self.low, -np.logaddexp(0, -b), comp)
        comp = np.where(j == self.high, -np.logaddexp(0, a), comp)
        return special.logsumexp(np.log(self.w)[..., None] + comp, axis=-2)

    def masses(self) -> np.ndarray:
        return np.exp(self.log_masses())

    def log_prob(self, y: torch.Tensor) -> torch.Tensor:
        v = y.detach().double().numpy()
        valid = np.isfinite(v) & (v == np.floor(v)) & (v >= self.low) & (v <= self.high)
        index = np.where(valid, v - self.low, 0).astype(int)[..., None]
        lp = np.take_along_axis(self.log_masses(), index, -1)[..., 0]
        return torch.as_tensor(np.where(valid, lp, -np.inf))

    def cdf(self, y: np.ndarray) -> np.ndarray:
        k = np.floor(y)
        inside = np.clip(k, self.low, self.high - 1)
        z = (inside[..., None] + 0.5 - self.loc) / self.scale
        value = (self.w * _expit(z)).sum(-1)
        return np.where(k < self.low, 0.0, np.where(k >= self.high, 1.0, value))

    def ppf(self, q: float) -> np.ndarray:
        cum = np.cumsum(self.masses(), -1)[..., :-1]
        return self.low + (cum < q).sum(-1).astype(float)

    def sample(self) -> torch.Tensor:
        u = np.random.default_rng(1).uniform(size=self.loc.shape[:-1])
        cum = np.cumsum(self.masses(), -1)[..., :-1]
        return torch.as_tensor(self.low + (cum < u[..., None]).sum(-1).astype(np.float64))

    @property
    def mean(self) -> torch.Tensor:
        return torch.as_tensor((self.masses() * self.values).sum(-1))

    @property
    def stddev(self) -> torch.Tensor:
        m = self.masses()
        mean = (m * self.values).sum(-1, keepdims=True)
        return torch.as_tensor(np.sqrt((m * (self.values - mean) ** 2).sum(-1)))

    def entropy(self) -> torch.Tensor:
        log_m = self.log_masses()
        return torch.as_tensor(-(np.exp(log_m) * log_m).sum(-1))


def _cases() -> list[Case]:
    out: list[Case] = []
    # Mass on both end values; test_discretized_logistic.py covers the range of two values.
    out += [_discretized_logistic_case(e, 3, -2, 5) for e in ((), (3,))]
    out.append(_discretized_logistic_case((2, 3), 1, 0, 4))
    return out


CASES = _cases()
