"""The cases of the heads in ``kleros.layers.heads.spline_quantile``."""

import numpy as np
import torch

import kleros
from cases._case import Case


class _SplineReference:
    """A piecewise-linear quantile function with exponential tails, branch by branch.

    The knots are rebuilt from ``loc`` and ``gaps``, and every formula is written on the
    knots themselves with one explicit branch per piece, in float64. The head works on
    offsets from ``loc`` without a branch, so the two share no formula.
    """

    def __init__(self, p, levels: tuple[float, ...]) -> None:
        q = {k: np.asarray(v.detach().double() if torch.is_tensor(v) else v) for k, v in p.items()}
        self.a = np.asarray(levels, dtype=np.float64)
        m = int(np.argmin(np.abs(self.a - 0.5)))
        gaps = q["gaps"]
        down = -np.cumsum(gaps[..., :m][..., ::-1], -1)[..., ::-1]
        up = np.cumsum(gaps[..., m:], -1)
        zero = np.zeros_like(gaps[..., :1])
        self.k = q["loc"][..., None] + np.concatenate([down, zero, up], -1)
        self.s_l, self.s_r = q["left_scale"], q["right_scale"]

    def ppf(self, u) -> np.ndarray:
        a, k = self.a, self.k
        u = np.broadcast_to(np.asarray(u, dtype=np.float64), self.s_l.shape)
        out = np.where(
            u < a[0],
            k[..., 0] + self.s_l * np.log(u / a[0]),
            k[..., -1] - self.s_r * np.log((1 - u) / (1 - a[-1])),
        )
        for i in range(len(a) - 1):
            inside = (u >= a[i]) & (u <= a[i + 1])
            piece = k[..., i] + (k[..., i + 1] - k[..., i]) * (u - a[i]) / (a[i + 1] - a[i])
            out = np.where(inside, piece, out)
        return out

    def cdf(self, y) -> np.ndarray:
        a, k = self.a, self.k
        y = np.asarray(y, dtype=np.float64)
        out = np.where(
            y < k[..., 0],
            a[0] * np.exp(np.minimum(y - k[..., 0], 0) / self.s_l),
            1 - (1 - a[-1]) * np.exp(-np.maximum(y - k[..., -1], 0) / self.s_r),
        )
        for i in range(len(a) - 1):
            inside = (y >= k[..., i]) & (y < k[..., i + 1])
            piece = a[i] + (a[i + 1] - a[i]) * (y - k[..., i]) / (k[..., i + 1] - k[..., i])
            out = np.where(inside, piece, out)
        return out

    def log_prob(self, y: torch.Tensor) -> torch.Tensor:
        a, k = self.a, self.k
        v = y.detach().double().numpy()
        out = np.where(
            v < k[..., 0],
            np.log(a[0] / self.s_l) + np.minimum(v - k[..., 0], 0) / self.s_l,
            np.log((1 - a[-1]) / self.s_r) - np.maximum(v - k[..., -1], 0) / self.s_r,
        )
        for i in range(len(a) - 1):
            inside = (v >= k[..., i]) & (v < k[..., i + 1])
            out = np.where(inside, np.log((a[i + 1] - a[i]) / (k[..., i + 1] - k[..., i])), out)
        return torch.as_tensor(out)

    def sample(self) -> torch.Tensor:
        u = np.random.default_rng(1).uniform(size=self.s_l.shape)
        return torch.as_tensor(self.ppf(u))

    def _moment(self, power: int) -> np.ndarray:
        """Return ``E[y**power]`` for power 1 or 2, uncentred, piece by piece."""
        a, k = self.a, self.k
        lo, hi, w = k[..., :-1], k[..., 1:], np.diff(a)
        left, right = k[..., 0] - self.s_l, k[..., -1] + self.s_r
        if power == 1:
            return a[0] * left + (w * (lo + hi) / 2).sum(-1) + (1 - a[-1]) * right
        mid = (w * (lo * lo + lo * hi + hi * hi) / 3).sum(-1)
        tails = a[0] * (left**2 + self.s_l**2) + (1 - a[-1]) * (right**2 + self.s_r**2)
        return mid + tails

    @property
    def mean(self) -> torch.Tensor:
        return torch.as_tensor(self._moment(1))

    @property
    def stddev(self) -> torch.Tensor:
        return torch.as_tensor(np.sqrt(self._moment(2) - self._moment(1) ** 2))


def _spline_case(**kwargs: object) -> Case:
    levels = kleros.layers.IndependentSplineQuantile(**kwargs).levels
    return Case(
        kleros.layers.IndependentSplineQuantile,
        kwargs,
        lambda p: _SplineReference(p, levels),
        lambda p, y: _SplineReference(p, levels).cdf(y),
        lambda p, q: _SplineReference(p, levels).ppf(q),
        True,
        torch_equivalent=False,
    )


def _cases() -> list[Case]:
    out: list[Case] = []
    out += [_spline_case(event_shape=e) for e in ((), (2,), (2, 3))]
    out += [
        _spline_case(event_shape=2, num_knots=3),
        # Uneven levels without the median: loc is the knot at 0.4.
        _spline_case(event_shape=(), levels=(0.02, 0.1, 0.4, 0.7, 0.97)),
    ]
    return out


CASES = _cases()
