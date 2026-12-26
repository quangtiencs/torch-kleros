"""The cases of the heads in ``kleros.layers.heads.histogram``."""

import math

import numpy as np
import torch
from scipy import stats

import kleros
from cases._case import Case


class _HistogramReference:
    """A density constant within equal bins, written bin by bin in float64.

    Every formula loops over the bins with an explicit branch, on the edges themselves; the
    head works in bin units with cumulative sums and gathers, so the two share no formula.
    """

    def __init__(self, p, low, high, k: int) -> None:
        logits = p["logits"]
        logits = np.asarray(logits.detach().double() if torch.is_tensor(logits) else logits)
        e = np.exp(logits - logits.max(-1, keepdims=True))
        self.pi = e / e.sum(-1, keepdims=True)
        low, high = np.asarray(low, dtype=np.float64), np.asarray(high, dtype=np.float64)
        self.edges = low[..., None] + (high - low)[..., None] * np.arange(k + 1) / k
        self.k = k

    def _edge(self, i: int) -> np.ndarray:
        return self.edges[..., i]

    def cdf(self, y) -> np.ndarray:
        y = np.asarray(y, dtype=np.float64)
        out = np.where(y >= self._edge(self.k), 1.0, 0.0)
        acc = np.zeros_like(self.pi[..., 0])
        for i in range(self.k):
            a, b = self._edge(i), self._edge(i + 1)
            inside = (y >= a) & (y < b)
            out = np.where(inside, acc + self.pi[..., i] * (y - a) / (b - a), out)
            acc = acc + self.pi[..., i]
        return out

    def ppf(self, q) -> np.ndarray:
        q = np.broadcast_to(np.asarray(q, dtype=np.float64), self.pi.shape[:-1])
        out = np.full(self.pi.shape[:-1], np.nan)
        acc = np.zeros_like(self.pi[..., 0])
        for i in range(self.k):
            a, b, m = self._edge(i), self._edge(i + 1), self.pi[..., i]
            inside = (q > acc) & (q <= acc + m) & (m > 0)
            out = np.where(inside, a + (q - acc) / np.where(m > 0, m, 1) * (b - a), out)
            acc = acc + m
        return out

    def log_prob(self, y: torch.Tensor) -> torch.Tensor:
        v = y.detach().double().numpy()
        out = np.full(np.broadcast_shapes(v.shape, self.pi.shape[:-1]), -np.inf)
        for i in range(self.k):
            a, b = self._edge(i), self._edge(i + 1)
            inside = (v >= a) & ((v < b) if i < self.k - 1 else (v <= b))
            out = np.where(inside, np.log(self.pi[..., i] / (b - a)), out)
        return torch.as_tensor(out)

    def sample(self) -> torch.Tensor:
        u = np.random.default_rng(1).uniform(size=self.pi.shape[:-1])
        return torch.as_tensor(self.ppf(u))

    @property
    def mean(self) -> torch.Tensor:
        a, b = self.edges[..., :-1], self.edges[..., 1:]
        return torch.as_tensor((self.pi * (a + b) / 2).sum(-1))

    @property
    def stddev(self) -> torch.Tensor:
        a, b = self.edges[..., :-1], self.edges[..., 1:]
        second = (self.pi * (a * a + a * b + b * b) / 3).sum(-1)
        return torch.as_tensor(np.sqrt(second - self.mean.numpy() ** 2))


def _histogram_case(e: tuple[int, ...], low, high, k: int) -> Case:
    kwargs = {"event_shape": e, "bounds": (low, high), "num_bins": k, "target_smoothing": "none"}
    return Case(
        kleros.layers.IndependentHistogram,
        kwargs,
        lambda p: _HistogramReference(p, low, high, k),
        lambda p, y: _HistogramReference(p, low, high, k).cdf(y),
        lambda p, q: _HistogramReference(p, low, high, k).ppf(q),
        True,
        torch_equivalent=False,
        # The excess reference integrates one element at a time, up to its own high.
        extra={"marginal": lambda p: _histogram_marginal(p, low, high)},
        ref_sf=lambda m, y: 1 - _HistogramReference(m, m["low"], m["high"], k).cdf(y),
    )


def _histogram_marginal(p, low, high) -> dict[str, np.ndarray]:
    shape = p["logits"].shape[:-1]
    as_np = [np.asarray(v, dtype=np.float64) for v in (low, high)]
    low_b, high_b = (np.broadcast_to(v, shape) for v in as_np)
    return {"logits": p["logits"], "low": low_b, "high": high_b}


class _TailedHistogramReference(_HistogramReference):
    """Bins with any edges whose outer two are generalised Pareto tails (design 0032).

    The inner bins are written bin by bin as above; each tail is ``scipy.stats.genpareto``
    of the distance beyond its inner edge, so the reference shares no tail formula with
    the head.
    """

    def __init__(self, p, edges, scale, shape) -> None:
        logits = p["logits"]
        logits = np.asarray(logits.detach().double() if torch.is_tensor(logits) else logits)
        e = np.exp(logits - logits.max(-1, keepdims=True))
        self.pi = e / e.sum(-1, keepdims=True)
        self.k = self.pi.shape[-1]
        self.edges = np.broadcast_to(
            np.asarray(edges, np.float64), self.pi.shape[:-1] + (self.k + 1,)
        )
        scale = np.broadcast_to(np.asarray(scale, np.float64), self.pi.shape[:-1] + (2,))
        shape = np.broadcast_to(np.asarray(shape, np.float64), self.pi.shape[:-1] + (2,))
        self.left = stats.genpareto(shape[..., 0], scale=scale[..., 0])
        self.right = stats.genpareto(shape[..., 1], scale=scale[..., 1])

    def cdf(self, y) -> np.ndarray:
        y = np.asarray(y, dtype=np.float64)
        e1, ek = self._edge(1), self._edge(self.k - 1)
        out = np.where(y >= ek, 1 - self.pi[..., -1] * self.right.sf(np.maximum(y - ek, 0)), 0.0)
        out = np.where(y < e1, self.pi[..., 0] * self.left.sf(np.maximum(e1 - y, 0)), out)
        acc = self.pi[..., 0]
        for i in range(1, self.k - 1):
            a, b = self._edge(i), self._edge(i + 1)
            inside = (y >= a) & (y < b)
            out = np.where(inside, acc + self.pi[..., i] * (y - a) / (b - a), out)
            acc = acc + self.pi[..., i]
        return out

    def ppf(self, q) -> np.ndarray:
        q = np.broadcast_to(np.asarray(q, dtype=np.float64), self.pi.shape[:-1])
        p0, pk = self.pi[..., 0], self.pi[..., -1]
        out = np.full(self.pi.shape[:-1], np.nan)
        acc = p0.copy()
        for i in range(1, self.k - 1):
            a, b, m = self._edge(i), self._edge(i + 1), self.pi[..., i]
            inside = (q > acc) & (q <= acc + m) & (m > 0)
            out = np.where(inside, a + (q - acc) / np.where(m > 0, m, 1) * (b - a), out)
            acc = acc + m
        with np.errstate(divide="ignore", invalid="ignore"):
            left = self._edge(1) - self.left.isf(np.minimum(q / p0, 1))
            right = self._edge(self.k - 1) + self.right.isf(np.minimum((1 - q) / pk, 1))
        out = np.where(q <= p0, left, out)
        return np.where(q > 1 - pk, right, out)

    def log_prob(self, y: torch.Tensor) -> torch.Tensor:
        v = y.detach().double().numpy()
        e1, ek = self._edge(1), self._edge(self.k - 1)
        with np.errstate(divide="ignore"):
            out = np.where(
                v >= ek,
                np.log(self.pi[..., -1]) + self.right.logpdf(np.maximum(v - ek, 0)),
                -np.inf,
            )
            out = np.where(
                v < e1, np.log(self.pi[..., 0]) + self.left.logpdf(np.maximum(e1 - v, 0)), out
            )
        for i in range(1, self.k - 1):
            a, b = self._edge(i), self._edge(i + 1)
            inside = (v >= a) & (v < b)
            out = np.where(inside, np.log(self.pi[..., i] / (b - a)), out)
        return torch.as_tensor(out)

    def _tail_moments(self, which, inner: np.ndarray, sign: float) -> tuple[np.ndarray, ...]:
        mean, var = which.stats(moments="mv")
        return inner + sign * mean, (inner + sign * mean) ** 2 + var

    @property
    def mean(self) -> torch.Tensor:
        a, b = self.edges[..., 1:-2], self.edges[..., 2:-1]
        inner = (self.pi[..., 1:-1] * (a + b) / 2).sum(-1)
        m0, _ = self._tail_moments(self.left, self._edge(1), -1.0)
        mk, _ = self._tail_moments(self.right, self._edge(self.k - 1), 1.0)
        return torch.as_tensor(inner + self.pi[..., 0] * m0 + self.pi[..., -1] * mk)

    @property
    def stddev(self) -> torch.Tensor:
        # Around the reference's own mean: the second moment of each piece, shifted.
        c = self.mean.numpy()
        a, b = self.edges[..., 1:-2] - c[..., None], self.edges[..., 2:-1] - c[..., None]
        second = (self.pi[..., 1:-1] * (a * a + a * b + b * b) / 3).sum(-1)
        _, s0 = self._tail_moments(self.left, self._edge(1) - c, -1.0)
        _, sk = self._tail_moments(self.right, self._edge(self.k - 1) - c, 1.0)
        return torch.as_tensor(np.sqrt(second + self.pi[..., 0] * s0 + self.pi[..., -1] * sk))


def _tailed_histogram_case(e: tuple[int, ...], spacing: str) -> Case:
    """Tails fitted to fixed training targets (quantile edges) or the exponential rule."""
    k = 8
    if spacing == "quantile":
        kwargs = {"event_shape": e, "bounds": "auto", "num_bins": k, "spacing": "quantile"}
        size = math.prod(e)
        g = torch.Generator().manual_seed(7)
        # One heavy tail (Student's t with 3 df, xi near 1/3) and one light (normal) per
        # pair of elements, shifted and scaled apart; skewed by a factor on one side.
        z = torch.randn(4000, size, generator=g, dtype=torch.float64)
        chi = (torch.randn(3, 4000, size, generator=g, dtype=torch.float64) ** 2).sum(0)
        heavy = z / torch.sqrt(chi / 3)
        cols = torch.arange(size)
        y = torch.where(cols % 2 == 0, heavy, z) * (1 + cols) + 10.0 * cols
        y = torch.where(y > 10.0 * cols, y * 1.5, y).reshape((4000, *e))

        def init(head) -> None:
            head.estimate_target_stats_(y)
    else:
        kwargs = {"event_shape": e, "bounds": (-1.0, 2.5), "num_bins": k}
        init = None
    kwargs.update(tails="gpd", target_smoothing="none")
    head = kleros.layers.IndependentHistogram(**kwargs)
    if init is not None:
        init(head)
    edges = head.edges.double().numpy()
    scale, shape = head.tail_scale.double().numpy(), head.tail_shape.double().numpy()

    def ref(p):
        return _TailedHistogramReference(p, edges, scale, shape)

    def marginal(p) -> dict[str, np.ndarray]:
        batch = p["logits"].shape[:-1]
        return {
            "logits": p["logits"],
            "edges": np.broadcast_to(edges, batch + edges.shape[-1:]),
            "scale": np.broadcast_to(scale, batch + (2,)),
            "shape": np.broadcast_to(shape, batch + (2,)),
        }

    return Case(
        kleros.layers.IndependentHistogram,
        kwargs,
        ref,
        lambda p, y: ref(p).cdf(y),
        lambda p, q: ref(p).ppf(q),
        True,
        torch_equivalent=False,
        extra={"marginal": marginal, **({"init": init} if init is not None else {})},
        ref_sf=lambda m, y: (
            1 - _TailedHistogramReference(m, m["edges"], m["scale"], m["shape"]).cdf(y)
        ),
    )


def _cases() -> list[Case]:
    out: list[Case] = []
    for e in ((), (2,), (2, 3)):
        out += [
            _histogram_case(e, -1.0, 2.5, 8),
        ]
    # Bounds per element, and the fewest bins.
    out.append(_histogram_case((2,), torch.tensor([-1.0, 0.0]), torch.tensor([2.5, 40.0]), 2))
    # Quantile edges with fitted tails, and fixed bounds with exponential tails (design 0032).
    out += [_tailed_histogram_case(e, "quantile") for e in ((), (2,), (2, 3))]
    out.append(_tailed_histogram_case((2,), "uniform"))
    return out


CASES = _cases()
