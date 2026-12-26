"""The cases of the heads in ``kleros.layers.heads.censored_normal``."""

import mpmath
import numpy as np
import torch
from scipy import stats

import kleros
from cases._case import Case, Params


class _CensoredReference:
    """Tobit reference from scipy: atoms at the bounds, the normal density inside."""

    def __init__(self, p: Params, low: float, high: float) -> None:
        self.loc = p["loc"].detach().double().numpy()
        self.scale = p["scale"].detach().double().numpy()
        self.low, self.high = low, high

    def log_prob(self, y: torch.Tensor) -> torch.Tensor:
        v = y.detach().double().numpy()
        a, b = (self.low - self.loc) / self.scale, (self.high - self.loc) / self.scale
        lp = stats.norm.logpdf(v, self.loc, self.scale)
        lp = np.where(v == self.low, stats.norm.logcdf(a), lp)
        lp = np.where(v == self.high, stats.norm.logsf(b), lp)
        return torch.as_tensor(np.where((v < self.low) | (v > self.high), -np.inf, lp))

    def sample(self) -> torch.Tensor:
        draw = np.random.default_rng(1).normal(self.loc, self.scale)
        return torch.as_tensor(np.clip(draw, self.low, self.high))

    def _moments(self) -> tuple[np.ndarray, np.ndarray]:
        """Closed-form moments of the clipped normal in 400-digit arithmetic (mpmath).

        High precision makes the cancellations of the float formulas harmless, so this
        measures the stability of the head; scipy's truncnorm loses digits in deep tails.
        """
        mpmath.mp.dps = 400  # cancellations reach 1e-286 for nearly degenerate cases
        low = mpmath.mpf(self.low) if np.isfinite(self.low) else None
        high = mpmath.mpf(self.high) if np.isfinite(self.high) else None

        def one(loc: float, scale: float) -> tuple[float, float]:
            mu, sd = mpmath.mpf(loc), mpmath.mpf(scale)
            a = (low - mu) / sd if low is not None else -mpmath.inf
            b = (high - mu) / sd if high is not None else mpmath.inf
            pa = mpmath.npdf(a) if low is not None else 0
            pb = mpmath.npdf(b) if high is not None else 0
            p_low = mpmath.ncdf(a) if low is not None else 0
            p_high = 1 - mpmath.ncdf(b) if high is not None else 0
            m0 = mpmath.ncdf(b) - mpmath.ncdf(a)
            m1 = pa - pb
            m2 = m0 + (a * pa if low is not None else 0) - (b * pb if high is not None else 0)
            mean = mu * m0 + sd * m1 + (low * p_low if low is not None else 0)
            mean += high * p_high if high is not None else 0
            d = mu - mean
            var = d * d * m0 + 2 * sd * d * m1 + sd * sd * m2
            var += p_low * (low - mean) ** 2 if low is not None else 0
            var += p_high * (high - mean) ** 2 if high is not None else 0
            return float(mean), float(var)

        out = np.vectorize(one, otypes=[float, float])(self.loc, self.scale)
        return out[0], out[1]

    @property
    def mean(self) -> torch.Tensor:
        return torch.as_tensor(self._moments()[0])

    @property
    def stddev(self) -> torch.Tensor:
        return torch.as_tensor(np.sqrt(self._moments()[1]))


def _censored_cdf(p: dict[str, np.ndarray], y: np.ndarray, low: float, high: float):
    c = stats.norm.cdf(y, p["loc"], p["scale"])
    return np.where(y < low, 0.0, np.where(y >= high, 1.0, c))


def _censored_ppf(p: dict[str, np.ndarray], q: float, low: float, high: float):
    return np.clip(stats.norm.ppf(q, p["loc"], p["scale"]), low, high)


def _cases() -> list[Case]:
    out: list[Case] = []
    for e in ((), (2,), (2, 3)):
        out += [
            Case(
                kleros.layers.IndependentCensoredNormal,
                {"event_shape": e, "low": -1.0, "high": 1.5},
                lambda p: _CensoredReference(p, -1.0, 1.5),
                lambda p, y: _censored_cdf(p, y, -1.0, 1.5),
                lambda p, q: _censored_ppf(p, q, -1.0, 1.5),
                True,
                torch_equivalent=False,
                bounded=True,
            ),
            Case(
                kleros.layers.IndependentCensoredNormal,
                {"event_shape": e, "low": 0.0},
                lambda p: _CensoredReference(p, 0.0, np.inf),
                lambda p, y: _censored_cdf(p, y, 0.0, np.inf),
                lambda p, q: _censored_ppf(p, q, 0.0, np.inf),
                True,
                torch_equivalent=False,
                bounded=True,
            ),
        ]
    return out


CASES = _cases()
