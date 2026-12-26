"""The cases of the heads in ``kleros.layers.heads.rational_quadratic_spline``."""

import numpy as np
import torch
from scipy import integrate

import kleros
from cases._case import Case


class _RationalSplineReference:
    """A rational-quadratic spline quantile function with exponential tails, in float64.

    The knots and their derivatives (in units of y per level) are rebuilt from the
    distribution parameters; each piece uses the formulas of Gregory and Delbourgo as
    Durkan et al. write them: the spline, its derivative and the inverse as the root of
    ``a xi^2 + b xi + c`` in their form. Moments and the entropy are scipy quadratures of
    the quantile function, so the head's closed forms share nothing with them.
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
        w = np.diff(self.a)
        self.slope = gaps / w
        inner = q["derivative_ratios"] * np.sqrt(self.slope[..., :-1] * self.slope[..., 1:])
        first = (self.s_l / self.a[0])[..., None]
        last = (self.s_r / (1 - self.a[-1]))[..., None]
        self.d = np.concatenate([first, inner, last], -1)

    def _piece(self, i: int):
        return (
            self.k[..., i],
            self.k[..., i + 1] - self.k[..., i],
            self.slope[..., i],
            self.d[..., i],
            self.d[..., i + 1],
        )

    def ppf(self, u) -> np.ndarray:
        a = self.a
        u = np.broadcast_to(np.asarray(u, dtype=np.float64), self.s_l.shape)
        out = np.where(
            u < a[0],
            self.k[..., 0] + self.s_l * np.log(u / a[0]),
            self.k[..., -1] - self.s_r * np.log((1 - u) / (1 - a[-1])),
        )
        for i in range(len(a) - 1):
            yk, dy, s, d0, d1 = self._piece(i)
            xi = (u - a[i]) / (a[i + 1] - a[i])
            t = xi * (1 - xi)
            piece = yk + dy * (s * xi**2 + d0 * t) / (s + (d1 + d0 - 2 * s) * t)
            out = np.where((u >= a[i]) & (u <= a[i + 1]), piece, out)
        return out

    def log_slope(self, u) -> np.ndarray:
        """Return ``log Q'(u)``, the negative log density at ``Q(u)``."""
        a = self.a
        u = np.broadcast_to(np.asarray(u, dtype=np.float64), self.s_l.shape)
        out = np.where(u < a[0], np.log(self.s_l / u), np.log(self.s_r / (1 - u)))
        for i in range(len(a) - 1):
            _, _, s, d0, d1 = self._piece(i)
            xi = (u - a[i]) / (a[i + 1] - a[i])
            t = xi * (1 - xi)
            dq = s * s * (d1 * xi**2 + 2 * s * t + d0 * (1 - xi) ** 2)
            dq = dq / (s + (d1 + d0 - 2 * s) * t) ** 2
            out = np.where((u >= a[i]) & (u <= a[i + 1]), np.log(dq), out)
        return out

    def _xi(self, i: int, y: np.ndarray) -> np.ndarray:
        yk, dy, s, d0, d1 = self._piece(i)
        dev = y - yk
        a = dy * (s - d0) + dev * (d1 + d0 - 2 * s)
        b = dy * d0 - dev * (d1 + d0 - 2 * s)
        c = -s * dev
        disc = np.maximum(b * b - 4 * a * c, 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.clip(2 * c / (-b - np.sqrt(disc)), 0, 1)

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
            out = np.where(inside, a[i] + (a[i + 1] - a[i]) * self._xi(i, y), out)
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
            _, _, s, d0, d1 = self._piece(i)
            xi = self._xi(i, v)
            t = xi * (1 - xi)
            dq = s * s * (d1 * xi**2 + 2 * s * t + d0 * (1 - xi) ** 2)
            dq = dq / (s + (d1 + d0 - 2 * s) * t) ** 2
            inside = (v >= k[..., i]) & (v < k[..., i + 1])
            out = np.where(inside, -np.log(dq), out)
        return torch.as_tensor(out)

    def sample(self) -> torch.Tensor:
        u = np.random.default_rng(1).uniform(size=self.s_l.shape)
        return torch.as_tensor(self.ppf(u))

    def element(self, idx: tuple[int, ...]) -> "_RationalSplineReference":
        """Return the reference of one element, with scalar distribution parameters."""
        one = _RationalSplineReference.__new__(_RationalSplineReference)
        one.a = self.a
        one.k, one.slope, one.d = self.k[idx], self.slope[idx], self.d[idx]
        one.s_l, one.s_r = self.s_l[idx], self.s_r[idx]
        return one

    def _quad(self, power: int) -> np.ndarray:
        """Return ``int_0^1 Q(u)^power du`` per element, by quadrature piece by piece."""
        edges = [0.0, *self.a, 1.0]
        out = np.zeros(self.s_l.shape)
        for idx in np.ndindex(self.s_l.shape):
            one = self.element(idx)
            out[idx] = sum(
                integrate.quad(
                    lambda u, one=one: float(one.ppf(u)) ** power,
                    lo,
                    hi,
                    limit=200,
                    epsabs=1e-14,
                    epsrel=1e-12,
                )[0]
                for lo, hi in zip(edges[:-1], edges[1:], strict=True)
            )
        return out

    @property
    def mean(self) -> torch.Tensor:
        return torch.as_tensor(self._quad(1))

    @property
    def stddev(self) -> torch.Tensor:
        m = self._quad(1)
        return torch.as_tensor(np.sqrt(self._quad(2) - m * m))


def _rational_spline_case(**kwargs: object) -> Case:
    levels = kleros.layers.IndependentRationalQuadraticSpline(**kwargs).levels
    return Case(
        kleros.layers.IndependentRationalQuadraticSpline,
        kwargs,
        lambda p: _RationalSplineReference(p, levels),
        lambda p, y: _RationalSplineReference(p, levels).cdf(y),
        lambda p, q: _RationalSplineReference(p, levels).ppf(q),
        True,
        torch_equivalent=False,
    )


def _cases() -> list[Case]:
    out: list[Case] = []
    out += [_rational_spline_case(event_shape=e, num_knots=7) for e in ((), (2,), (2, 3))]
    out += [
        _rational_spline_case(event_shape=2, num_knots=3),
        # Uneven levels without the median: loc is the knot at 0.4.
        _rational_spline_case(event_shape=(), levels=(0.02, 0.1, 0.4, 0.7, 0.97)),
    ]
    return out


CASES = _cases()
