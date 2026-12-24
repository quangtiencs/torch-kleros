"""One entry per head: constructor kwargs plus independent references.

``test_contract.py`` runs every SPEC rule against every case here, so a new head is covered by
adding its entry.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import mpmath
import numpy as np
import torch
import torch.distributions as td
from scipy import integrate, special, stats

import kleros

Params = dict[str, torch.Tensor]


@dataclass(frozen=True)
class Case:
    cls: type[kleros.layers.DistributionHead]
    kwargs: dict[str, object]
    # torch.distributions reference with batch shape [B..., *E] (no Independent).
    reference: Callable[[Params], td.Distribution]
    # scipy cdf and ppf on numpy arrays of the params, elementwise.
    ref_cdf: Callable[[dict[str, np.ndarray], np.ndarray], np.ndarray]
    ref_ppf: Callable[[dict[str, np.ndarray], float], np.ndarray] | None
    closed_form_quantiles: bool
    positive_support: bool = False
    torch_equivalent: bool = True
    discrete: bool = False
    log_target: bool = False  # the head standardises log y (log-normal)
    nominal: bool = False  # labels without order: no cdf, no quantiles
    directional: bool = False  # unit vectors (design 0005): no cdf, no quantiles
    matrix: bool = False  # SPD matrices (Wishart, InverseWishart): no cdf, no quantiles
    bounded: bool = False  # low/high hyper-parameters in original units
    # An atom at 0 (from a gate, or the Tweedie head's no events): no NLL offset there.
    zero_atom: bool = False
    # A cdf but no quantiles, base_noise or transform_noise (Tweedie, design 0031, D7).
    no_quantiles: bool = False
    # The statistic estimate_target_stats_ sets target_scale to (Lévy: harmonic; log-logistic:
    # geometric, an estimate of the median where the mean may not exist).
    scale_statistic: str = "mean"  # of y for scale-only heads: "mean", "harmonic", "geometric"
    # Elements whose mean exists, where it depends on a distribution parameter (log-logistic:
    # concentration > 1); elsewhere the excess and the upper tail mean are inf and the lower
    # one NaN (design 0031, D2). Default: everywhere.
    mean_exists: Callable[[dict[str, np.ndarray]], np.ndarray] | None = None
    # Elements without a mean whose lower tail mean is still served (design 0033: the
    # log-logistic and Dagum heads for 1/2 < concentration <= 1); the others are NaN.
    lower_exists: Callable[[dict[str, np.ndarray]], np.ndarray] | None = None
    # estimate_target_stats_ uses the median and half the interquartile range (stable: the
    # mean and the variance need not exist).
    quartile_stats: bool = False
    # Owns its last layer (design 0002): raw is the features and there is no raw layout.
    last_layer: bool = False
    # Ordered classes (design 0003): a cdf and quantiles, but no mean or stddev.
    ordered_classes: bool = False
    # Elements whose float32 results the head documents as accurate (default: all).
    float32_valid: Callable[[dict[str, np.ndarray]], np.ndarray] | None = None
    quantile_tol: float = 1e-5  # |F(Q(q)) - q|: the "erf" tier, or 1e-4 for "special"
    # sample() inverts a special-function cdf by root finding for every draw (design 0009):
    # the statistical tests draw fewer samples, as for the served path.
    root_finding_sampler: bool = False
    # scipy survival function, where 1 - ref_cdf loses a heavy tail that the expected
    # excess still integrates (default: 1 - ref_cdf).
    ref_sf: Callable[[dict[str, np.ndarray], np.ndarray], np.ndarray] | None = None
    # Elements whose draws the dtype resolves, for the Monte Carlo check of the entropy
    # (default: all).
    mc_valid: Callable[[dict[str, np.ndarray]], np.ndarray] | None = None
    # The upper end of a support bounded by the family (1 for proportions), where the
    # integral of the survival function stops; ``high`` gives it for the bounded heads.
    support_end: float | None = None
    # A chain of conditionals that the head owns (design 0037): train_nll draws a random
    # order in training mode, and probs are the conditioner's, not the chain's marginals.
    any_order: bool = False
    extra: dict[str, object] = field(default_factory=dict)

    @property
    def id(self) -> str:
        args = ",".join(f"{k}={v}" for k, v in self.kwargs.items())
        return f"{self.cls.__name__}({args})"

    @property
    def event_shape(self) -> tuple[int, ...]:
        if "marginal" in self.kwargs:  # a copula: the shape of its marginal
            return self.kwargs["marginal"].event_shape  # type: ignore[attr-defined]
        e = self.kwargs.get("event_shape", ())
        return (e,) if isinstance(e, int) else tuple(e)  # type: ignore[arg-type]

    def make(self, **overrides: object) -> kleros.layers.DistributionHead:
        if self.last_layer:
            torch.manual_seed(0)  # the head's own weights: the same head on every make()
        kwargs = {**self.kwargs, **overrides}
        if "marginal" in kwargs and "min_positive" in kwargs:  # the marginal's floor
            m = kwargs["marginal"]
            sig = dict(m._signature_kwargs())  # type: ignore[attr-defined]
            kwargs["marginal"] = type(m)(**sig, min_positive=kwargs.pop("min_positive"))
        head = self.cls(**kwargs)
        init = self.extra.get("init")
        if init is not None:  # head-owned weights away from their start
            init(head)  # type: ignore[operator]
        if hasattr(head, "init_inducing_"):
            # A sparse GP head (design 0006): inducing points among features like the tests'
            # raw values, and a posterior away from the prior, so that loc and scales vary.
            g = torch.Generator().manual_seed(0)
            head.init_inducing_(torch.randn(64, head.in_features, generator=g), generator=g)
            with torch.no_grad():
                head.inducing_loc.normal_(generator=g)
                head.scale_tril_raw.add_(0.3 * torch.randn(head.scale_tril_raw.shape, generator=g))
        return head


class ScipyReference:
    """A scipy frozen distribution with the torch.distributions methods the tests use.

    For families that torch.distributions lacks; continuous only.
    """

    def __init__(self, frozen) -> None:
        self.frozen = frozen

    def log_prob(self, y: torch.Tensor) -> torch.Tensor:
        return torch.as_tensor(self.frozen.logpdf(y.detach().double().numpy()))

    def sample(self) -> torch.Tensor:
        return torch.as_tensor(self.frozen.rvs(random_state=np.random.default_rng(1)))

    @property
    def mean(self) -> torch.Tensor:
        return torch.as_tensor(self.frozen.mean())

    @property
    def stddev(self) -> torch.Tensor:
        return torch.as_tensor(self.frozen.std())


class InfiniteMomentsReference(ScipyReference):
    """A scipy reference whose missing moments are inf, as the heads serve them.

    scipy returns NaN for a mean or standard deviation that does not exist (the
    log-logistic with ``c <= 1``); the heads return ``inf`` element by element.
    """

    @property
    def mean(self) -> torch.Tensor:
        return torch.nan_to_num(super().mean, nan=math.inf)

    @property
    def stddev(self) -> torch.Tensor:
        return torch.nan_to_num(super().stddev, nan=math.inf)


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


class KumaraswamyReference(td.Kumaraswamy):
    """torch's Kumaraswamy with the log density in closed form.

    torch composes transforms, whose log density is off by 1e-6 near ``y = 1`` in
    float64; ``log(ab) + (a - 1) log y + (b - 1) log(1 - y^a)``, with
    ``log(1 - y^a) = log(-expm1(a log y))``, is exact there.
    """

    def log_prob(self, value: torch.Tensor) -> torch.Tensor:
        a, b = self.concentration1, self.concentration0
        log_y = torch.log(value)
        return torch.log(a * b) + (a - 1) * log_y + (b - 1) * torch.log(-torch.expm1(a * log_y))


class JohnsonSUReference(ScipyReference):
    """scipy's Johnson SU with moments from mpmath: scipy forms the variance in float64
    and overflows where the standard deviation is still finite (tailweight < 0.05)."""

    def __init__(self, p: dict[str, np.ndarray]) -> None:
        super().__init__(stats.johnsonsu(p["skewness"], p["tailweight"], p["loc"], p["scale"]))
        self.p = p

    @property
    def stddev(self) -> torch.Tensor:
        mpmath.mp.dps = 30

        def sd(g: float, d: float, s: float) -> float:
            w = mpmath.exp(1 / mpmath.mpf(d) ** 2)
            var = (w - 1) * (w * mpmath.cosh(2 * mpmath.mpf(g) / d) + 1) / 2
            return float(s * mpmath.sqrt(var))

        args = np.broadcast_arrays(self.p["skewness"], self.p["tailweight"], self.p["scale"])
        return torch.as_tensor(np.vectorize(sd)(*args))


def _np(p: Params) -> dict[str, np.ndarray]:
    return {k: v.detach().double().numpy() for k, v in p.items()}


def _truncnorm(p, low: float, high: float):
    q = {k: v.detach().double().numpy() if isinstance(v, torch.Tensor) else v for k, v in p.items()}
    a, b = (low - q["loc"]) / q["scale"], (high - q["loc"]) / q["scale"]
    return stats.truncnorm(a, b, q["loc"], q["scale"])


def _truncnorm_mass_ok(low: float, high: float):
    """float32 is accurate when the interval keeps at least 0.1 % of the parent mass."""

    def ok(q: dict[str, np.ndarray]) -> np.ndarray:
        a, b = (low - q["loc"]) / q["scale"], (high - q["loc"]) / q["scale"]
        return (stats.norm.cdf(b) - stats.norm.cdf(a)) >= 1e-3

    return ok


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


class _ScipyMixture:
    """Per-element mixture of scipy components, ``family(loc, scale)``, weights softmax."""

    def __init__(self, p: Params, family) -> None:
        q = _np(p)
        logits = q["logits"]
        self.w = np.exp(logits - logits.max(-1, keepdims=True))
        self.w /= self.w.sum(-1, keepdims=True)
        self.comp = family(q["loc"], q["scale"])

    def log_prob(self, y: torch.Tensor) -> torch.Tensor:
        v = y.detach().double().numpy()[..., None]
        with np.errstate(divide="ignore"):
            terms = np.log(self.w) + self.comp.logpdf(v)
        m = terms.max(-1, keepdims=True)
        m = np.where(np.isfinite(m), m, 0.0)
        return torch.as_tensor((m + np.log(np.exp(terms - m).sum(-1, keepdims=True)))[..., 0])

    def cdf(self, y: np.ndarray) -> np.ndarray:
        return (self.w * self.comp.cdf(y[..., None])).sum(-1)

    def sf(self, y: np.ndarray) -> np.ndarray:
        return (self.w * self.comp.sf(y[..., None])).sum(-1)

    def sample(self) -> torch.Tensor:
        rng = np.random.default_rng(1)
        u = rng.random(self.w.shape[:-1])[..., None]
        k = np.minimum((np.cumsum(self.w, -1) < u).sum(-1), self.w.shape[-1] - 1)
        draws = self.comp.rvs(random_state=rng)
        return torch.as_tensor(np.take_along_axis(draws, k[..., None], -1)[..., 0])

    @property
    def mean(self) -> torch.Tensor:
        return torch.as_tensor((self.w * self.comp.mean()).sum(-1))

    @property
    def stddev(self) -> torch.Tensor:
        m_k, v_k = self.comp.mean(), self.comp.var()
        m = (self.w * m_k).sum(-1, keepdims=True)
        return torch.as_tensor(np.sqrt((self.w * (v_k + (m_k - m) ** 2)).sum(-1)))


def _tensors(p) -> Params:
    return {k: torch.as_tensor(v) for k, v in p.items()}


class _GateReference:
    """Gate pi = sigmoid(gate_logits) plus a scipy base: hurdle (continuous) or zero-inflated."""

    def __init__(self, p: Params, base, continuous: bool) -> None:
        q = _np(p)
        self.pi = 1 / (1 + np.exp(-q.pop("gate_logits")))
        self.base = base(q)
        self.continuous = continuous

    def _base_log(self, v: np.ndarray) -> np.ndarray:
        return self.base.logpdf(v) if self.continuous else self.base.logpmf(v)

    def log_prob(self, y: torch.Tensor) -> torch.Tensor:
        v = y.detach().double().numpy()
        with np.errstate(divide="ignore", invalid="ignore"):
            inside = self._base_log(np.where(v > 0, v, 1.0)) + np.log1p(-self.pi)
            if self.continuous:
                zero = np.log(self.pi)
            else:
                zero = np.logaddexp(np.log(self.pi), np.log1p(-self.pi) + self._base_log(0.0))
        lp = np.where(v == 0, zero, np.where(v > 0, inside, -np.inf))
        return torch.as_tensor(lp)

    def cdf(self, y: np.ndarray) -> np.ndarray:
        c = self.pi + (1 - self.pi) * self.base.cdf(np.maximum(y, 0.0))
        return np.where(y < 0, 0.0, c)

    def ppf(self, q: float) -> np.ndarray:  # counts only: min{k : F(k) >= q}
        at_zero = self.pi + (1 - self.pi) * self.base.pmf(0)
        level = np.clip((q - self.pi) / (1 - self.pi), 0.0, 1.0)
        return np.where(q <= at_zero, 0.0, self.base.ppf(level))

    def sample(self) -> torch.Tensor:
        rng = np.random.default_rng(1)
        gate = rng.random(self.pi.shape) < self.pi
        return torch.as_tensor(np.where(gate, 0.0, self.base.rvs(random_state=rng)))

    @property
    def mean(self) -> torch.Tensor:
        return torch.as_tensor((1 - self.pi) * self.base.mean())

    @property
    def stddev(self) -> torch.Tensor:
        m, v = self.base.mean(), self.base.var()
        return torch.as_tensor(np.sqrt((1 - self.pi) * (v + self.pi * m * m)))


def _lognorm(q):
    return stats.lognorm(q["scale"], scale=np.exp(q["loc"]))


def _gamma(q):
    return stats.gamma(q["concentration"], scale=q["scale"])


def _poisson(q):
    return stats.poisson(q["rate"])


def _nbinom(q):
    r, mu = q["concentration"], q["rate"]
    return stats.nbinom(r, r / (r + mu))


def _mixture_cdf(p: dict[str, np.ndarray], y: np.ndarray) -> np.ndarray:
    logits = p["logits"]
    w = np.exp(logits - logits.max(-1, keepdims=True))
    w /= w.sum(-1, keepdims=True)
    return (w * stats.norm.cdf((y[..., None] - p["loc"]) / p["scale"])).sum(-1)


def _mixture_reference(p: Params) -> td.Distribution:
    return td.MixtureSameFamily(td.Categorical(logits=p["logits"]), td.Normal(p["loc"], p["scale"]))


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
            Case(
                kleros.layers.IndependentNormal,
                {"event_shape": e},
                lambda p: td.Normal(p["loc"], p["scale"]),
                lambda p, y: stats.norm.cdf(y, p["loc"], p["scale"]),
                lambda p, q: stats.norm.ppf(q, p["loc"], p["scale"]),
                True,
            ),
            Case(
                kleros.layers.IndependentLaplace,
                {"event_shape": e},
                lambda p: td.Laplace(p["loc"], p["scale"]),
                lambda p, y: stats.laplace.cdf(y, p["loc"], p["scale"]),
                lambda p, q: stats.laplace.ppf(q, p["loc"], p["scale"]),
                True,
            ),
            Case(
                kleros.layers.IndependentLogNormal,
                {"event_shape": e},
                lambda p: td.LogNormal(p["loc"], p["scale"]),
                lambda p, y: stats.lognorm.cdf(y, p["scale"], scale=np.exp(p["loc"])),
                lambda p, q: stats.lognorm.ppf(q, p["scale"], scale=np.exp(p["loc"])),
                True,
                positive_support=True,
                log_target=True,
            ),
            Case(
                kleros.layers.IndependentMixtureNormal,
                {"event_shape": e, "num_components": 3},
                _mixture_reference,
                _mixture_cdf,
                None,
                False,
            ),
            Case(
                kleros.layers.IndependentLogistic,
                {"event_shape": e},
                lambda p: ScipyReference(stats.logistic(*_np(p).values())),
                lambda p, y: stats.logistic.cdf(y, p["loc"], p["scale"]),
                lambda p, q: stats.logistic.ppf(q, p["loc"], p["scale"]),
                True,
            ),
            Case(
                kleros.layers.IndependentGumbel,
                {"event_shape": e},
                lambda p: td.Gumbel(p["loc"], p["scale"]),
                lambda p, y: stats.gumbel_r.cdf(y, p["loc"], p["scale"]),
                lambda p, q: stats.gumbel_r.ppf(q, p["loc"], p["scale"]),
                True,
            ),
            Case(
                kleros.layers.IndependentCauchy,
                {"event_shape": e},
                lambda p: td.Cauchy(p["loc"], p["scale"]),
                lambda p, y: stats.cauchy.cdf(y, p["loc"], p["scale"]),
                lambda p, q: stats.cauchy.ppf(q, p["loc"], p["scale"]),
                True,
            ),
            Case(
                kleros.layers.IndependentAsymmetricLaplace,
                {"event_shape": e},
                lambda p: ScipyReference(
                    stats.laplace_asymmetric(_np(p)["asymmetry"], _np(p)["loc"], _np(p)["scale"])
                ),
                lambda p, y: stats.laplace_asymmetric.cdf(y, p["asymmetry"], p["loc"], p["scale"]),
                lambda p, q: stats.laplace_asymmetric.ppf(q, p["asymmetry"], p["loc"], p["scale"]),
                True,
                torch_equivalent=False,
            ),
            Case(
                kleros.layers.IndependentJohnsonSU,
                {"event_shape": e},
                lambda p: JohnsonSUReference(_np(p)),
                lambda p, y: stats.johnsonsu.cdf(
                    y, p["skewness"], p["tailweight"], p["loc"], p["scale"]
                ),
                lambda p, q: stats.johnsonsu.ppf(
                    q, p["skewness"], p["tailweight"], p["loc"], p["scale"]
                ),
                True,
                torch_equivalent=False,
            ),
            Case(
                kleros.layers.IndependentBernoulli,
                {"event_shape": e},
                lambda p: td.Bernoulli(logits=p["logits"]),
                lambda p, y: stats.bernoulli.cdf(y, 1 / (1 + np.exp(-p["logits"]))),
                lambda p, q: stats.bernoulli.ppf(q, 1 / (1 + np.exp(-p["logits"]))),
                True,
                discrete=True,
            ),
            Case(
                kleros.layers.IndependentWeibull,
                {"event_shape": e},
                lambda p: td.Weibull(p["scale"], p["concentration"]),
                lambda p, y: stats.weibull_min.cdf(y, p["concentration"], scale=p["scale"]),
                lambda p, q: stats.weibull_min.ppf(q, p["concentration"], scale=p["scale"]),
                True,
                positive_support=True,
                ref_sf=lambda p, y: stats.weibull_min.sf(y, p["concentration"], scale=p["scale"]),
            ),
            Case(
                kleros.layers.IndependentLevy,
                {"event_shape": e},
                lambda p: td.InverseGamma(torch.full_like(p["scale"], 0.5), p["scale"] / 2),
                lambda p, y: stats.levy.cdf(y, scale=p["scale"]),
                lambda p, q: stats.levy.ppf(q, scale=p["scale"]),
                True,
                positive_support=True,
                scale_statistic="harmonic",
            ),
            Case(
                kleros.layers.IndependentLogLogistic,
                {"event_shape": e},
                lambda p: InfiniteMomentsReference(
                    stats.fisk(_np(p)["concentration"], scale=_np(p)["scale"])
                ),
                lambda p, y: stats.fisk.cdf(y, p["concentration"], scale=p["scale"]),
                lambda p, q: stats.fisk.ppf(q, p["concentration"], scale=p["scale"]),
                True,
                positive_support=True,
                # scipy's sf rounds to 0 beyond y^c = 1e16, where a tail index near 1
                # still holds most of the excess.
                ref_sf=lambda p, y: special.expit(-p["concentration"] * np.log(y / p["scale"])),
                mean_exists=lambda p: p["concentration"] > 1,
                lower_exists=lambda p: p["concentration"] > 0.5,
                scale_statistic="geometric",
            ),
            Case(
                kleros.layers.IndependentDagum,
                {"event_shape": e},
                lambda p: InfiniteMomentsReference(
                    stats.burr(_np(p)["concentration"], _np(p)["shape"], scale=_np(p)["scale"])
                ),
                lambda p, y: stats.burr.cdf(y, p["concentration"], p["shape"], scale=p["scale"]),
                lambda p, q: stats.burr.ppf(q, p["concentration"], p["shape"], scale=p["scale"]),
                True,
                positive_support=True,
                # 1 - (1 + z^-a)^-p from its logs: scipy's sf rounds to 0 in the far tail.
                ref_sf=lambda p, y: (
                    -np.expm1(
                        -p["shape"]
                        * np.logaddexp(0.0, -p["concentration"] * np.log(y / p["scale"]))
                    )
                ),
                mean_exists=lambda p: p["concentration"] > 1,
                lower_exists=lambda p: (p["concentration"] > 0.5) & (p["shape"] <= 20),
                scale_statistic="geometric",
            ),
            Case(
                kleros.layers.IndependentGamma,
                {"event_shape": e},
                lambda p: td.Gamma(p["concentration"], 1 / p["scale"]),
                lambda p, y: stats.gamma.cdf(y, p["concentration"], scale=p["scale"]),
                None,
                False,
                positive_support=True,
                quantile_tol=1e-4,
                ref_sf=lambda p, y: stats.gamma.sf(y, p["concentration"], scale=p["scale"]),
                # Beyond a concentration of 1e12 one float32 ulp of the mean is a sizeable
                # part of the spread: no method resolves the distribution (Notes).
                float32_valid=lambda p: p["concentration"] <= 1e12,
            ),
            Case(
                kleros.layers.IndependentKumaraswamy,
                {"event_shape": e},
                lambda p: KumaraswamyReference(p["concentration1"], p["concentration0"]),
                lambda p, y: -np.expm1(p["concentration0"] * np.log1p(-(y ** p["concentration1"]))),
                lambda p, q: (
                    (-np.expm1(np.log1p(-q) / p["concentration0"])) ** (1 / p["concentration1"])
                ),
                True,
                positive_support=True,
                support_end=1.0,
                ref_sf=lambda p, y: np.exp(
                    p["concentration0"] * np.log1p(-(y ** p["concentration1"]))
                ),
                # A small concentration0 puts mass within 2^-52 of 1, where float64 rounds
                # the draws: P(Y > 1 - 2^-52) is about (concentration1 2^-52)^concentration0.
                mc_valid=lambda p: (
                    p["concentration0"] * np.log(p["concentration1"] * 2.0**-52) < np.log(1e-4)
                ),
            ),
            Case(
                kleros.layers.IndependentBeta,
                {"event_shape": e},
                lambda p: td.Beta(
                    p["proportion"] * p["concentration"],
                    (1 - p["proportion"]) * p["concentration"],
                ),
                lambda p, y: stats.beta.cdf(
                    y,
                    p["proportion"] * p["concentration"],
                    (1 - p["proportion"]) * p["concentration"],
                ),
                None,
                False,
                positive_support=True,
                support_end=1.0,
                quantile_tol=1e-4,
                # A small beta puts mass within 2^-52 of 1, where float64 rounds the draws
                # and log_prob misses the peak of the density.
                mc_valid=lambda p: (
                    stats.beta.cdf(
                        2.0**-52,
                        (1 - p["proportion"]) * p["concentration"],
                        p["proportion"] * p["concentration"],
                    )
                    < 1e-4
                ),
            ),
            Case(
                kleros.layers.IndependentPoisson,
                {"event_shape": e},
                lambda p: td.Poisson(p["rate"]),
                lambda p, y: stats.poisson.cdf(y, p["rate"]),
                lambda p, q: stats.poisson.ppf(q, p["rate"]),
                True,
                discrete=True,
            ),
            Case(
                kleros.layers.IndependentNegativeBinomial,
                {"event_shape": e},
                lambda p: td.NegativeBinomial(
                    total_count=p["concentration"],
                    logits=torch.log(p["rate"]) - torch.log(p["concentration"]),
                ),
                lambda p, y: stats.nbinom.cdf(
                    y, p["concentration"], p["concentration"] / (p["concentration"] + p["rate"])
                ),
                lambda p, q: stats.nbinom.ppf(
                    q, p["concentration"], p["concentration"] / (p["concentration"] + p["rate"])
                ),
                True,
                discrete=True,
            ),
            Case(
                kleros.layers.IndependentCategorical,
                {"event_shape": e, "num_categories": 4},
                lambda p: td.Categorical(logits=p["logits"]),
                None,
                None,
                False,
                discrete=True,
                nominal=True,
            ),
            _histogram_case(e, -1.0, 2.5, 8),
            Case(
                kleros.layers.IndependentTruncatedNormal,
                {"event_shape": e, "low": -1.0, "high": 2.5},
                lambda p: ScipyReference(_truncnorm(p, -1.0, 2.5)),
                lambda p, y: _truncnorm(p, -1.0, 2.5).cdf(y),
                lambda p, q: _truncnorm(p, -1.0, 2.5).ppf(q),
                True,
                torch_equivalent=False,
                bounded=True,
                float32_valid=_truncnorm_mass_ok(-1.0, 2.5),
            ),
            Case(
                kleros.layers.IndependentTruncatedNormal,
                {"event_shape": e, "low": 0.0},
                lambda p: ScipyReference(_truncnorm(p, 0.0, np.inf)),
                lambda p, y: _truncnorm(p, 0.0, np.inf).cdf(y),
                lambda p, q: _truncnorm(p, 0.0, np.inf).ppf(q),
                True,
                torch_equivalent=False,
                bounded=True,
                float32_valid=_truncnorm_mass_ok(0.0, np.inf),
            ),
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
            Case(
                kleros.layers.IndependentMixtureLaplace,
                {"event_shape": e, "num_components": 3},
                lambda p: _ScipyMixture(p, stats.laplace),
                lambda p, y: _ScipyMixture(_tensors(p), stats.laplace).cdf(y),
                None,
                False,
                ref_sf=lambda p, y: _ScipyMixture(_tensors(p), stats.laplace).sf(y),
            ),
            Case(
                kleros.layers.IndependentMixtureLogistic,
                {"event_shape": e, "num_components": 3},
                lambda p: _ScipyMixture(p, stats.logistic),
                lambda p, y: _ScipyMixture(_tensors(p), stats.logistic).cdf(y),
                None,
                False,
                ref_sf=lambda p, y: _ScipyMixture(_tensors(p), stats.logistic).sf(y),
            ),
            Case(
                kleros.layers.IndependentMixtureLogNormal,
                {"event_shape": e, "num_components": 3},
                lambda p: _ScipyMixture(p, lambda m, s: stats.lognorm(s, scale=np.exp(m))),
                lambda p, y: _ScipyMixture(
                    _tensors(p), lambda m, s: stats.lognorm(s, scale=np.exp(m))
                ).cdf(y),
                None,
                False,
                ref_sf=lambda p, y: _ScipyMixture(
                    _tensors(p), lambda m, s: stats.lognorm(s, scale=np.exp(m))
                ).sf(y),
                positive_support=True,
                log_target=True,
            ),
            Case(
                kleros.layers.IndependentMixtureStudentT,
                {"event_shape": e, "num_components": 3, "df": 4.0},
                lambda p: _ScipyMixture(p, lambda m, s: stats.t(4.0, m, s)),
                lambda p, y: _ScipyMixture(_tensors(p), lambda m, s: stats.t(4.0, m, s)).cdf(y),
                None,
                False,
                ref_sf=lambda p, y: _ScipyMixture(_tensors(p), lambda m, s: stats.t(4.0, m, s)).sf(
                    y
                ),
                quantile_tol=1e-4,
            ),
            Case(
                kleros.layers.IndependentHurdleLogNormal,
                {"event_shape": e},
                lambda p: _GateReference(p, _lognorm, True),
                lambda p, y: _GateReference(_tensors(p), _lognorm, True).cdf(y),
                None,
                False,
                torch_equivalent=False,
                log_target=True,
                zero_atom=True,
            ),
            Case(
                kleros.layers.IndependentHurdleGamma,
                {"event_shape": e},
                lambda p: _GateReference(p, _gamma, True),
                lambda p, y: _GateReference(_tensors(p), _gamma, True).cdf(y),
                None,
                False,
                torch_equivalent=False,
                zero_atom=True,
                quantile_tol=1e-4,
            ),
            Case(
                kleros.layers.IndependentZeroInflatedPoisson,
                {"event_shape": e},
                lambda p: _GateReference(p, _poisson, False),
                lambda p, y: _GateReference(_tensors(p), _poisson, False).cdf(y),
                lambda p, q: _GateReference(_tensors(p), _poisson, False).ppf(q),
                True,
                torch_equivalent=False,
                discrete=True,
            ),
            Case(
                kleros.layers.IndependentZeroInflatedNegativeBinomial,
                {"event_shape": e},
                lambda p: _GateReference(p, _nbinom, False),
                lambda p, y: _GateReference(_tensors(p), _nbinom, False).cdf(y),
                lambda p, q: _GateReference(_tensors(p), _nbinom, False).ppf(q),
                True,
                torch_equivalent=False,
                discrete=True,
            ),
        ]
        for df in (4.0, 1.5, 0.8):
            out.append(
                Case(
                    kleros.layers.IndependentStudentT,
                    {"event_shape": e, "df": df},
                    lambda p, df=df: td.StudentT(df, p["loc"], p["scale"]),
                    lambda p, y, df=df: stats.t.cdf(y, df, p["loc"], p["scale"]),
                    lambda p, q, df=df: stats.t.ppf(q, df, p["loc"], p["scale"]),
                    True,
                )
            )
        out.append(
            Case(
                kleros.layers.IndependentStudentTLearnedDf,
                {"event_shape": e},
                lambda p: td.StudentT(p["df"], p["loc"], p["scale"]),
                lambda p, y: stats.t.cdf(y, p["df"], p["loc"], p["scale"]),
                lambda p, q: stats.t.ppf(q, p["df"], p["loc"], p["scale"]),
                True,
            )
        )
    for link in ("probit", "cloglog", "cauchit"):
        out.append(
            Case(
                kleros.layers.IndependentBernoulli,
                {"event_shape": (2,), "link": link},
                lambda p: td.Bernoulli(logits=p["logits"]),
                lambda p, y: stats.bernoulli.cdf(y, 1 / (1 + np.exp(-p["logits"]))),
                lambda p, q: stats.bernoulli.ppf(q, 1 / (1 + np.exp(-p["logits"]))),
                True,
                discrete=True,
            )
        )
    # A temperature other than 1 (design 0029): forward, init_bias_ and the exports divide by it.
    for link in ("logit", "probit"):
        out.append(
            Case(
                kleros.layers.IndependentBernoulli,
                {"event_shape": (2,), "link": link, "temperature": 2.5},
                lambda p: td.Bernoulli(logits=p["logits"]),
                lambda p, y: stats.bernoulli.cdf(y, 1 / (1 + np.exp(-p["logits"]))),
                lambda p, q: stats.bernoulli.ppf(q, 1 / (1 + np.exp(-p["logits"]))),
                True,
                discrete=True,
            )
        )
    out.append(
        Case(
            kleros.layers.IndependentCategorical,
            {"event_shape": (2,), "num_categories": 3, "temperature": 0.4},
            lambda p: td.Categorical(logits=p["logits"]),
            None,
            None,
            False,
            discrete=True,
            nominal=True,
        )
    )
    for size in (2, 3):
        out.append(
            Case(
                kleros.layers.MultivariateNormalTriL,
                {"event_shape": (size,)},
                lambda p: td.MultivariateNormal(p["loc"], scale_tril=p["scale_tril"]),
                lambda p, y: stats.norm.cdf(y, p["loc"], _row_norm(p["scale_tril"])),
                lambda p, q: stats.norm.ppf(q, p["loc"], _row_norm(p["scale_tril"])),
                True,
            )
        )
    for size, rank in ((3, 1), (4, 2)):
        out.append(
            Case(
                kleros.layers.MultivariateNormalLowRank,
                {"event_shape": (size,), "rank": rank},
                lambda p: td.LowRankMultivariateNormal(
                    p["loc"], p["cov_factor"], p["scale_diag"] ** 2
                ),
                lambda p, y: stats.norm.cdf(y, p["loc"], _lowrank_sigma(p)),
                lambda p, q: stats.norm.ppf(q, p["loc"], _lowrank_sigma(p)),
                True,
            )
        )
    for size, df in ((3, 4.0), (2, 1.5)):
        out.append(
            Case(
                kleros.layers.MultivariateStudentTTriL,
                {"event_shape": (size,), "df": df},
                lambda p, df=df: _MultivariateTReference(p, df, _np(p)["scale_tril"]),
                lambda p, y, df=df: stats.t.cdf(y, df, p["loc"], _row_norm(p["scale_tril"])),
                lambda p, q, df=df: stats.t.ppf(q, df, p["loc"], _row_norm(p["scale_tril"])),
                True,
                torch_equivalent=False,
            )
        )
    for size, rank, df in ((4, 2, 5.0),):
        out.append(
            Case(
                kleros.layers.MultivariateStudentTLowRank,
                {"event_shape": (size,), "df": df, "rank": rank},
                lambda p, df=df: _MultivariateTReference(p, df, _lowrank_tril(_np(p))),
                lambda p, y, df=df: stats.t.cdf(y, df, p["loc"], _lowrank_sigma(p)),
                lambda p, q, df=df: stats.t.ppf(q, df, p["loc"], _lowrank_sigma(p)),
                True,
                torch_equivalent=False,
            )
        )
    for marginal, rank, scipy_marginal, positive in (
        (
            lambda: kleros.layers.IndependentGamma(event_shape=3),
            1,
            lambda q: stats.gamma(q["concentration"], scale=q["scale"]),
            True,
        ),
        (
            lambda: kleros.layers.IndependentStudentT(event_shape=4, df=3.0),
            2,
            lambda q: stats.t(3.0, q["loc"], q["scale"]),
            False,
        ),
    ):
        out.append(
            Case(
                kleros.layers.GaussianCopulaLowRank,
                {"marginal": marginal(), "rank": rank},
                lambda p, f=scipy_marginal: _CopulaReference(p, f),
                lambda p, y, f=scipy_marginal: f(p).cdf(y),
                lambda p, q, f=scipy_marginal: f(p).ppf(q),
                True,
                torch_equivalent=False,
                positive_support=positive,
                root_finding_sampler=True,
            )
        )
    for marginal, rank, df, scipy_marginal, positive in (
        (
            lambda: kleros.layers.IndependentWeibull(event_shape=3),
            1,
            5.0,
            lambda q: stats.weibull_min(q["concentration"], scale=q["scale"]),
            True,
        ),
        (
            lambda: kleros.layers.IndependentNormal(event_shape=4),
            2,
            4.0,
            lambda q: stats.norm(q["loc"], q["scale"]),
            False,
        ),
    ):
        out.append(
            Case(
                kleros.layers.StudentTCopulaLowRank,
                {"marginal": marginal(), "df": df, "rank": rank},
                lambda p, f=scipy_marginal, df=df: _StudentTCopulaReference(p, f, df),
                lambda p, y, f=scipy_marginal: f(p).cdf(y),
                lambda p, q, f=scipy_marginal: f(p).ppf(q),
                True,
                torch_equivalent=False,
                positive_support=positive,
                root_finding_sampler=True,
            )
        )
    for size, k in ((2, 1), (3, 3)):
        out.append(
            Case(
                kleros.layers.MixtureMultivariateNormalDiag,
                {"event_shape": (size,), "num_components": k},
                lambda p: td.MixtureSameFamily(
                    td.Categorical(logits=p["logits"]),
                    td.Independent(
                        td.Normal(p["loc"].movedim(-1, -2), p["scale"].movedim(-1, -2)), 1
                    ),
                ),
                lambda p, y: _mixture_cdf({**p, "logits": p["logits"][..., None, :]}, y),
                None,
                False,
                ref_sf=lambda p, y: 1 - _mixture_cdf(p, y),
                extra={
                    "marginal": lambda p: {
                        **p,
                        "logits": np.broadcast_to(p["logits"][..., None, :], p["loc"].shape),
                    }
                },
            )
        )
    for shape in ((2,), (4,), (2, 3)):
        out.append(
            Case(
                kleros.layers.Dirichlet,
                {"event_shape": shape},
                lambda p: td.Dirichlet(p["concentration"]),
                lambda p, y: stats.beta.cdf(y, *_dirichlet_marginal(p)),
                lambda p, q: stats.beta.ppf(q, *_dirichlet_marginal(p)),
                False,
                positive_support=True,
                support_end=1.0,
                quantile_tol=1e-4,
                # The cdf of one element needs the whole concentration vector.
                extra={"marginal": lambda p: dict(zip("ab", _dirichlet_marginal(p), strict=True))},
                ref_sf=lambda m, y: stats.beta.sf(y, m["a"], m["b"]),
            )
        )
    for e in ((), (3,)):
        out.append(
            Case(
                kleros.layers.IndependentVonMises,
                {"event_shape": e},
                _VonMisesReference,
                _vonmises_cdf,
                None,
                False,
            )
        )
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
    for e, df in (((), 4.0), ((3,), 4.0), ((), 1.5)):
        out.append(
            Case(
                kleros.layers.IndependentSkewStudentT,
                {"event_shape": e, "df": df},
                lambda p, df=df: _SkewStudentTReference(p, df),
                lambda p, y, df=df: _skew_student_t_cdf(p, y, df),
                lambda p, q, df=df: _skew_student_t_ppf(p, q, df),
                False,
                torch_equivalent=False,
                quantile_tol=1e-4,
            )
        )
    for shape, df in (((2, 2), 5.0), ((3, 3), 6.0)):
        out.append(
            Case(
                kleros.layers.Wishart,
                {"event_shape": shape, "df": df},
                lambda p, df=df: td.Wishart(
                    df=torch.full(
                        p["scale_tril"].shape[:-2],
                        df,
                        dtype=p["scale_tril"].dtype,
                        device=p["scale_tril"].device,
                    ),
                    scale_tril=p["scale_tril"],
                ),
                _no_cdf,
                None,
                False,
                matrix=True,
            )
        )
    for shape, df in (((2, 2), 12.0), ((3, 3), 14.0)):
        out.append(
            Case(
                kleros.layers.InverseWishart,
                {"event_shape": shape, "df": df},
                lambda p, df=df: _InverseWishartReference(p, df),
                _no_cdf,
                None,
                False,
                torch_equivalent=False,
                matrix=True,
            )
        )
    for e in ((), (3,)):
        out.append(
            Case(
                kleros.layers.IndependentRightCensoredWeibull,
                {"event_shape": e},
                lambda p: td.Weibull(p["scale"], p["concentration"]),
                lambda p, y: stats.weibull_min.cdf(y, p["concentration"], scale=p["scale"]),
                lambda p, q: stats.weibull_min.ppf(q, p["concentration"], scale=p["scale"]),
                True,
                positive_support=True,
                torch_equivalent=False,
            )
        )
    for e in ((), (3,)):
        out.append(
            Case(
                kleros.layers.IndependentRightCensoredLogNormal,
                {"event_shape": e},
                lambda p: td.LogNormal(p["loc"], p["scale"]),
                lambda p, y: stats.lognorm.cdf(y, p["scale"], scale=np.exp(p["loc"])),
                lambda p, q: stats.lognorm.ppf(q, p["scale"], scale=np.exp(p["loc"])),
                True,
                positive_support=True,
                log_target=True,
                torch_equivalent=False,
            )
        )
    for e in ((), (3,)):
        out.append(
            Case(
                kleros.layers.IndependentDiscreteLaplace,
                {"event_shape": e},
                _DiscreteLaplaceReference,
                _discrete_laplace_cdf,
                _discrete_laplace_ppf,
                True,
                discrete=True,
                torch_equivalent=False,
            )
        )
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
    for kwargs in (
        {"in_features": 5, "event_shape": ()},
        {"in_features": 4, "event_shape": (3,), "shared_covariance": False},
        {"in_features": 4, "event_shape": (2,), "covariance": "diagonal"},
    ):
        out.append(
            Case(
                kleros.layers.VariationalRegressionNormal,
                kwargs,
                lambda p: td.Normal(p["loc"], _predictive_scale(p)),
                lambda p, y: stats.norm.cdf(y, p["loc"], _predictive_scale(p)),
                lambda p, q: stats.norm.ppf(q, p["loc"], _predictive_scale(p)),
                True,
                last_layer=True,
            )
        )
    for kwargs in (
        {"in_features": 5, "event_shape": (), "num_inducing": 7},
        {"in_features": 4, "event_shape": (2,), "num_inducing": 3, "kernel": "matern32"},
    ):
        out.append(
            Case(
                kleros.layers.SparseGPRegressionNormal,
                kwargs,
                lambda p: td.Normal(p["loc"], _predictive_scale(p)),
                lambda p, y: stats.norm.cdf(y, p["loc"], _predictive_scale(p)),
                lambda p, q: stats.norm.ppf(q, p["loc"], _predictive_scale(p)),
                True,
                last_layer=True,
            )
        )
    # df = 2 a0 + num_train / kl_weight = 2 + 8 = 10.
    out.append(
        Case(
            kleros.layers.VariationalRegressionStudentT,
            {"in_features": 5, "num_train": 8, "event_shape": (2,)},
            lambda p: td.StudentT(10.0, p["loc"], _predictive_scale(p)),
            lambda p, y: stats.t.cdf(y, 10.0, p["loc"], _predictive_scale(p)),
            lambda p, q: stats.t.ppf(q, 10.0, p["loc"], _predictive_scale(p)),
            True,
            last_layer=True,
        )
    )
    for kwargs in (
        {"in_features": 5, "num_categories": 3, "event_shape": ()},
        {"in_features": 4, "num_categories": 4, "event_shape": (2,), "covariance": "diagonal"},
    ):
        out.append(
            Case(
                kleros.layers.VariationalDiscriminativeClassificationCategorical,
                kwargs,
                lambda p: td.Categorical(logits=_mean_field_logits(p)),
                None,
                None,
                False,
                discrete=True,
                nominal=True,
                last_layer=True,
            )
        )
    out.append(
        Case(
            kleros.layers.VariationalGenerativeClassificationCategorical,
            {"in_features": 5, "num_categories": 3},
            lambda p: td.Categorical(logits=p["logits"]),
            None,
            None,
            False,
            discrete=True,
            nominal=True,
            last_layer=True,
        )
    )
    for kwargs in (
        {"in_features": 5, "num_categories": 3, "num_inducing": 7},
        {
            "in_features": 4,
            "num_categories": 2,
            "num_inducing": 4,
            "kernel": "matern52",
            "expected_nll": "delta",
        },
    ):
        out.append(
            Case(
                kleros.layers.SparseGPClassificationCategorical,
                kwargs,
                lambda p: td.Categorical(logits=_mean_field_logits(p)),
                None,
                None,
                False,
                discrete=True,
                nominal=True,
                last_layer=True,
            )
        )
    for kwargs in (
        {"num_categories": 4, "event_shape": ()},
        {"num_categories": 3, "event_shape": (2,)},
    ):
        out.append(
            Case(
                kleros.layers.IndependentOrdinalLogistic,
                kwargs,
                lambda p: td.Categorical(probs=_ordinal_probs(p)),
                _ordinal_cdf,
                _ordinal_ppf,
                True,
                discrete=True,
                ordered_classes=True,
            )
        )
    for kwargs in (
        {"event_shape": (), "total_count": 12},
        {"event_shape": (3,), "total_count": 40},
    ):
        out.append(
            Case(
                kleros.layers.IndependentBinomial,
                kwargs,
                lambda p: td.Binomial(total_count=p["total_count"], logits=p["logits"]),
                lambda p, y: stats.binom.cdf(y, p["total_count"], _expit(p["logits"])),
                lambda p, q: stats.binom.ppf(q, p["total_count"], _expit(p["logits"])),
                True,
                discrete=True,
            )
        )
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
    # Mass on both end values; test_discretized_logistic.py covers the range of two values.
    out += [_discretized_logistic_case(e, 3, -2, 5) for e in ((), (3,))]
    out.append(_discretized_logistic_case((2, 3), 1, 0, 4))
    out += [_any_order_case(3, 3), _any_order_case(4, 2)]
    out += [_stable_case(e) for e in ((), (2,), (2, 3))]
    out += [_tweedie_case(e) for e in ((), (2,), (2, 3))]
    out += [_spline_case(event_shape=e) for e in ((), (2,), (2, 3))]
    out += [
        _spline_case(event_shape=2, num_knots=3),
        # Uneven levels without the median: loc is the knot at 0.4.
        _spline_case(event_shape=(), levels=(0.02, 0.1, 0.4, 0.7, 0.97)),
    ]
    out += [_rational_spline_case(event_shape=e, num_knots=7) for e in ((), (2,), (2, 3))]
    out += [
        _rational_spline_case(event_shape=2, num_knots=3),
        # Uneven levels without the median: loc is the knot at 0.4.
        _rational_spline_case(event_shape=(), levels=(0.02, 0.1, 0.4, 0.7, 0.97)),
    ]
    # Bounds per element, and the fewest bins.
    out.append(_histogram_case((2,), torch.tensor([-1.0, 0.0]), torch.tensor([2.5, 40.0]), 2))
    # Quantile edges with fitted tails, and fixed bounds with exponential tails (design 0032).
    out += [_tailed_histogram_case(e, "quantile") for e in ((), (2,), (2, 3))]
    out.append(_tailed_histogram_case((2,), "uniform"))
    return out


# alpha and beta per element of the stable cases: both sides of alpha = 1, skewed both ways.
_STABLE_SHAPES = {
    (): ([1.3], [0.4]),
    (2,): ([0.8, 1.7], [-0.5, 0.3]),
    (2, 3): ([0.6, 1.1, 1.5, 1.9, 0.9, 1.3], [0.2, -0.7, 0.5, 0.0, 0.9, -0.3]),
}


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


def _stable_init(head: kleros.layers.DistributionHead) -> None:
    from kleros.layers.heads.stable import raw_from_alpha

    alpha, beta = _STABLE_SHAPES[head.event_shape]
    with torch.no_grad():
        a = torch.tensor(alpha, dtype=torch.float64).reshape(head.event_shape)
        head.alpha_raw.copy_(raw_from_alpha(a))  # type: ignore[operator]
        head.beta_raw.copy_(torch.atanh(torch.tensor(beta).reshape(head.event_shape)))  # type: ignore[operator]


def _levy_stable(q: dict[str, np.ndarray]):
    """scipy's stable distribution in its default S1, from S0 distribution parameters.

    S0(alpha, beta, scale, loc) is S1 with loc - beta scale tan(pi alpha / 2), alpha != 1.
    By default scipy interpolates within 0.005 of zeta and of alpha = 1, which costs it
    1e-4 there; without those shortcuts it agrees with mpmath to 1e-13 at the values the
    contract draws. test_stable.py compares the head with mpmath where scipy fails.
    """
    a, b, s = q["alpha"], q["beta"], q["scale"]
    frozen = stats.levy_stable(a, b, loc=q["loc"] - b * s * np.tan(np.pi * a / 2), scale=s)
    frozen.dist.piecewise_x_tol_near_zeta = 0.0
    frozen.dist.piecewise_alpha_tol_near_one = 0.0
    return frozen


class _StableReference(ScipyReference):
    def __init__(self, p) -> None:
        super().__init__(_levy_stable(_np(p)))


def _stable_case(e: tuple[int, ...]) -> Case:
    return Case(
        kleros.layers.IndependentStable,
        {"event_shape": e},
        _StableReference,
        lambda p, y: _levy_stable(p).cdf(y),
        None,
        False,
        torch_equivalent=False,
        quartile_stats=True,
        extra={"init": _stable_init},
    )


def _expit(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x))


def _beta_shapes(p: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    return p["proportion"] * p["concentration"], (1 - p["proportion"]) * p["concentration"]


def _lowrank_tril(q: dict[str, np.ndarray]) -> np.ndarray:
    """Cholesky factor of W W' + diag(d^2), in float64."""
    w, d = q["cov_factor"], q["scale_diag"]
    eye = np.eye(d.shape[-1])
    return np.linalg.cholesky(w @ np.swapaxes(w, -1, -2) + eye * (d * d)[..., None, :])


class _CopulaReference:
    """The Gaussian copula from scipy's marginal and multivariate normal, in float64."""

    def __init__(self, p: Params, marginal) -> None:
        q = _np(p)
        self.dist = marginal(q)
        w, d = q["cov_factor"], q["scale_diag"]
        norm = np.sqrt((w * w).sum(-1) + d * d)
        w, d = w / norm[..., None], d / norm
        eye = np.eye(d.shape[-1])
        self.corr = w @ np.swapaxes(w, -1, -2) + eye * (d * d)[..., None, :]

    def _scores(self, y: np.ndarray) -> np.ndarray:
        log_f, log_s = self.dist.logcdf(y), self.dist.logsf(y)
        return np.where(log_f < log_s, special.ndtri_exp(log_f), -special.ndtri_exp(log_s))

    def log_prob(self, y: torch.Tensor) -> torch.Tensor:
        yy = y.detach().double().numpy()
        z = self._scores(yy)
        # minus sum_i log phi(z_i) = |z|^2 / 2 + E log sqrt(2 pi)
        out = (
            self.dist.logpdf(yy).sum(-1)
            + 0.5 * (z * z).sum(-1)
            + z.shape[-1] * 0.5 * math.log(2 * math.pi)
        )
        for i in np.ndindex(out.shape):
            out[i] += stats.multivariate_normal.logpdf(z[i], cov=self.corr[i])
        return torch.as_tensor(out)

    def sample(self) -> torch.Tensor:
        rng = np.random.default_rng(1)
        lower = np.linalg.cholesky(self.corr)
        z = (lower @ rng.standard_normal(self.corr.shape[:-1])[..., None])[..., 0]
        return torch.as_tensor(self.dist.ppf(special.ndtr(z)))

    @property
    def mean(self) -> torch.Tensor:
        return torch.as_tensor(self.dist.mean())

    @property
    def stddev(self) -> torch.Tensor:
        return torch.as_tensor(self.dist.std())


class _MultivariateTReference:
    """scipy's multivariate t, row by row, with the methods the tests use."""

    def __init__(self, p: Params, df: float, lower: np.ndarray) -> None:
        self.loc, self.df, self.lower = _np(p)["loc"], df, lower

    def log_prob(self, y: torch.Tensor) -> torch.Tensor:
        yy = y.detach().double().numpy()
        out = np.empty(yy.shape[:-1])
        for i in np.ndindex(out.shape):
            shape = self.lower[i] @ self.lower[i].T
            out[i] = stats.multivariate_t.logpdf(yy[i], self.loc[i], shape, df=self.df)
        return torch.as_tensor(out)

    def sample(self) -> torch.Tensor:
        rng = np.random.default_rng(1)
        eps = rng.standard_normal(self.loc.shape)
        w = rng.gamma(self.df / 2, 2 / self.df, self.loc.shape[:-1])
        x = (self.lower @ eps[..., None])[..., 0] / np.sqrt(w)[..., None]
        return torch.as_tensor(self.loc + x)

    @property
    def mean(self) -> torch.Tensor:
        return torch.as_tensor(self.loc)

    @property
    def stddev(self) -> torch.Tensor:
        sigma = np.sqrt((self.lower**2).sum(-1))
        return torch.as_tensor(sigma * np.sqrt(self.df / (self.df - 2)))


def _any_order_init(head: kleros.layers.DistributionHead) -> None:
    """Weights from a fixed generator: the reference rebuilds the same head."""
    g = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for w in head.parameters():
            w.copy_(torch.randn(w.shape, generator=g, dtype=w.dtype))


def _any_order_case(e: int, c: int) -> Case:
    kwargs = {"event_shape": e, "num_categories": c, "hidden_size": 8}

    def reference(p: Params) -> "_AnyOrderReference":
        head = kleros.layers.AnyOrderCategorical(**kwargs)
        _any_order_init(head)
        return _AnyOrderReference(head, p)

    return Case(
        kleros.layers.AnyOrderCategorical,
        kwargs,
        reference,  # type: ignore[arg-type]
        None,
        None,
        False,
        torch_equivalent=False,
        discrete=True,
        nominal=True,
        any_order=True,
        extra={"init": _any_order_init},
    )


class _AnyOrderReference:
    """The chain of AnyOrderCategorical in numpy float64, one row and one label at a time."""

    def __init__(self, head: kleros.layers.DistributionHead, params: Params) -> None:
        def arr(t: torch.Tensor) -> np.ndarray:
            return t.detach().double().numpy()

        self.e, self.c = head.event_shape[0], head.num_categories
        self.emb = arr(head.embedding).reshape(self.e, self.c + 1, -1)
        self.w1, self.b1 = arr(head.hidden.weight), arr(head.hidden.bias)
        self.w2, self.b2 = arr(head.output.weight), arr(head.output.bias)
        context = arr(params["context"])
        self.batch = context.shape[:-1]
        self.context = context.reshape(-1, context.shape[-1])

    def log_conditional(self, row: int, tokens: list[int]) -> np.ndarray:
        """log p(y_i = k | the labels whose token is not C), as [E, C]."""
        u = self.context[row] + sum(self.emb[j, t] for j, t in enumerate(tokens))
        u = u * special.expit(u)
        v = self.w1 @ u + self.b1
        v = v * special.expit(v)
        logits = (self.w2 @ v + self.b2).reshape(self.e, self.c)
        return logits - special.logsumexp(logits, axis=-1, keepdims=True)

    def log_prob(self, y: torch.Tensor) -> torch.Tensor:
        flat = y.detach().double().numpy().reshape(-1, self.e)
        out = np.empty(len(flat))
        for row, labels in enumerate(flat):
            if not np.all((labels >= 0) & (labels < self.c) & (labels == np.floor(labels))):
                out[row] = -np.inf
                continue
            tokens, total = [self.c] * self.e, 0.0
            for i in range(self.e):
                total += self.log_conditional(row, tokens)[i, int(labels[i])]
                tokens[i] = int(labels[i])
            out[row] = total
        return torch.as_tensor(out.reshape(self.batch))

    def sample(self) -> torch.Tensor:
        rng = np.random.default_rng(1)
        out = np.empty((len(self.context), self.e))
        for row in range(len(self.context)):
            tokens = [self.c] * self.e
            for i in range(self.e):
                probs = np.exp(self.log_conditional(row, tokens)[i])
                tokens[i] = int(rng.choice(self.c, p=probs / probs.sum()))
            out[row] = tokens
        return torch.as_tensor(out.reshape(self.batch + (self.e,)))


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


def _ordinal_cumulative(p) -> np.ndarray:
    """P(y <= k) for k = 0, ..., K - 2, from the cutpoints, in float64."""
    q = {k: v.detach().double().numpy() if isinstance(v, torch.Tensor) else v for k, v in p.items()}
    return _expit(q["cutpoints"] - q["loc"][..., None])


def _ordinal_probs(p: Params) -> torch.Tensor:
    cum = _ordinal_cumulative(p)
    zeros, ones = np.zeros_like(cum[..., :1]), np.ones_like(cum[..., :1])
    return torch.as_tensor(np.diff(np.concatenate([zeros, cum, ones], -1), axis=-1))


def _ordinal_cdf(p: dict[str, np.ndarray], y: np.ndarray) -> np.ndarray:
    cum = _ordinal_cumulative(p)
    k = np.floor(y)
    index = np.clip(k, 0, cum.shape[-1] - 1).astype(int)[..., None]
    value = np.take_along_axis(cum, index, -1)[..., 0]
    return np.where(k < 0, 0.0, np.where(k >= cum.shape[-1], 1.0, value))


def _ordinal_ppf(p: dict[str, np.ndarray], q: float) -> np.ndarray:
    return (_ordinal_cumulative(p) < q).sum(-1).astype(float)


def _predictive_scale(p):
    """sqrt(noise^2 + epistemic^2), for tensors or numpy arrays."""
    if isinstance(p["noise_scale"], torch.Tensor):
        return torch.sqrt(p["noise_scale"] ** 2 + p["epistemic_scale"] ** 2)
    return np.sqrt(p["noise_scale"] ** 2 + p["epistemic_scale"] ** 2)


def _mean_field_logits(p: Params) -> torch.Tensor:
    """The mean-field logits of design 0002: logits / sqrt(1 + (pi/8) K/(K-1) v)."""
    k = p["logits"].shape[-1]
    v = p["epistemic_scale"] ** 2
    return p["logits"] / torch.sqrt(1 + math.pi / 8 * k / (k - 1) * v)[..., None]


class _VonMisesReference:
    """scipy densities (torch approximates log I0 to about 1e-7) and torch samples, with
    the mean direction wrapped to [-pi, pi) as the head serves it."""

    def __init__(self, p: Params) -> None:
        self.d = td.VonMises(p["loc"], p["concentration"])
        self.q = _np(p)
        self.mean = torch.remainder(p["loc"] + math.pi, 2 * math.pi) - math.pi

    def log_prob(self, y: torch.Tensor) -> torch.Tensor:
        v = y.detach().double().numpy()
        return torch.as_tensor(stats.vonmises.logpdf(v, self.q["concentration"], self.q["loc"]))

    def sample(self) -> torch.Tensor:
        return self.d.sample()


def _vonmises_cdf(p: dict[str, np.ndarray], y: np.ndarray) -> np.ndarray:
    # scipy cuts the circle opposite loc; the head cuts it opposite the mean direction m.
    m = np.remainder(p["loc"] + np.pi, 2 * np.pi) - np.pi
    d = -(np.remainder(m - y + np.pi, 2 * np.pi) - np.pi)  # in (-pi, pi]
    return stats.vonmises.cdf(m + d, p["concentration"], loc=m)


def _no_cdf(p: dict[str, np.ndarray], y: np.ndarray) -> np.ndarray:
    raise AssertionError("directions have no cdf")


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


def _dirichlet_marginal(p: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    a = p["concentration"]
    return a, a.sum(-1, keepdims=True) - a


def _row_norm(m: np.ndarray) -> np.ndarray:
    return np.sqrt((m * m).sum(-1))


def _lowrank_sigma(p: dict[str, np.ndarray]) -> np.ndarray:
    return np.sqrt((p["cov_factor"] ** 2).sum(-1) + p["scale_diag"] ** 2)


class _SkewStudentTReference:
    """Fernandez-Steel skew Student-t reference from scipy.stats.t."""

    def __init__(self, p: Params, df: float) -> None:
        q = _np(p)
        self.loc, self.scale, self.g, self.df = q["loc"], q["scale"], q["asymmetry"], df

    def log_prob(self, y: torch.Tensor) -> torch.Tensor:
        v = y.detach().double().numpy()
        z = (v - self.loc) / self.scale
        u = np.where(z >= 0, z / self.g, z * self.g)
        lp = np.log(2 * self.g / (1 + self.g**2)) - np.log(self.scale) + stats.t.logpdf(u, self.df)
        return torch.as_tensor(lp)

    def sample(self) -> torch.Tensor:
        rng = np.random.default_rng(1)
        p0 = 1 / (1 + self.g**2)
        u = rng.random(self.loc.shape)
        t = np.abs(stats.t.rvs(self.df, size=self.loc.shape, random_state=rng))
        z = np.where(u < p0, -t / self.g, self.g * t)
        return torch.as_tensor(self.loc + self.scale * z)

    @property
    def mean(self) -> torch.Tensor:
        nu = self.df
        c = stats.t.pdf(0.0, nu)
        m1 = 2 * nu * c / (nu - 1)
        return torch.as_tensor(self.loc + self.scale * m1 * (self.g - 1 / self.g))

    def entropy(self) -> torch.Tensor:
        stretch = np.log((1 + self.g**2) / (2 * self.g))
        return torch.as_tensor(np.log(self.scale) + stretch + stats.t.entropy(self.df))

    @property
    def stddev(self) -> torch.Tensor:
        nu = self.df
        c = stats.t.pdf(0.0, nu)
        m1 = 2 * nu * c / (nu - 1)
        m2 = nu / (nu - 2)
        var = (m2 - m1**2) * (self.g - 1 / self.g) ** 2 + m2
        return torch.as_tensor(self.scale * np.sqrt(var))


def _skew_student_t_cdf(p: dict[str, np.ndarray], y: np.ndarray, df: float) -> np.ndarray:
    z = (y - p["loc"]) / p["scale"]
    g = p["asymmetry"]
    p0 = 1 / (1 + g**2)
    lower = 2 * p0 * stats.t.cdf(g * z, df)
    upper = 1 - 2 * (1 - p0) * stats.t.sf(z / g, df)
    return np.where(z < 0, lower, upper)


def _skew_student_t_ppf(p: dict[str, np.ndarray], q: float, df: float) -> np.ndarray:
    g = p["asymmetry"]
    p0 = 1 / (1 + g**2)
    lower = p["loc"] + p["scale"] / g * stats.t.ppf(np.minimum(q / (2 * p0), 0.5), df)
    upper = p["loc"] + p["scale"] * g * stats.t.isf(np.minimum((1 - q) / (2 * (1 - p0)), 0.5), df)
    return np.where(q <= p0, lower, upper)


class _InverseWishartReference:
    """scipy's invwishart, matrix by matrix."""

    def __init__(self, p: Params, df: float) -> None:
        self.lower = _np(p)["scale_tril"]
        self.df = df
        self.dim = self.lower.shape[-1]

    def log_prob(self, y: torch.Tensor) -> torch.Tensor:
        yy = y.detach().double().numpy()
        out = np.empty(yy.shape[:-2])
        for i in np.ndindex(out.shape):
            psi = self.lower[i] @ self.lower[i].T
            out[i] = stats.invwishart.logpdf(yy[i], df=self.df, scale=psi)
        return torch.as_tensor(out)

    def sample(self) -> torch.Tensor:
        rng = np.random.default_rng(1)
        out = np.empty(self.lower.shape)
        for i in np.ndindex(self.lower.shape[:-2]):
            psi = self.lower[i] @ self.lower[i].T
            out[i] = stats.invwishart.rvs(df=self.df, scale=psi, random_state=rng)
        return torch.as_tensor(out)

    @property
    def mean(self) -> torch.Tensor:
        psi = self.lower @ np.swapaxes(self.lower, -1, -2)
        return torch.as_tensor(psi / (self.df - self.dim - 1))

    @property
    def stddev(self) -> torch.Tensor:
        psi = self.lower @ np.swapaxes(self.lower, -1, -2)
        diag = np.diagonal(psi, axis1=-2, axis2=-1)
        nu, dim = self.df, self.dim
        denom = (nu - dim) * (nu - dim - 1) ** 2 * (nu - dim - 3)
        var = (
            (nu - dim + 1) * psi**2 + (nu - dim - 1) * diag[..., :, None] * diag[..., None, :]
        ) / denom
        return torch.as_tensor(np.sqrt(var))


class _DiscreteLaplaceReference:
    """Asymmetric discrete Laplace reference: difference of two geometric variables."""

    def __init__(self, p: Params) -> None:
        q = _np(p)
        self.s1, self.s2 = q["rate_pos"], q["rate_neg"]
        self.p1, self.p2 = self.s1 / (1 + self.s1), self.s2 / (1 + self.s2)

    def log_prob(self, y: torch.Tensor) -> torch.Tensor:
        v = y.detach().double().numpy()
        valid = np.isfinite(v) & (v == np.floor(v))
        k = np.where(valid, v, 0.0)
        lp = -np.log(1 + self.s1 + self.s2) + np.where(
            k >= 0, k * np.log(self.p1), (-k) * np.log(self.p2)
        )
        return torch.as_tensor(np.where(valid, lp, -np.inf))

    def sample(self) -> torch.Tensor:
        rng = np.random.default_rng(1)
        g1 = rng.geometric(1 / (1 + self.s1)) - 1
        g2 = rng.geometric(1 / (1 + self.s2)) - 1
        return torch.as_tensor((g1 - g2).astype(np.float64))

    @property
    def mean(self) -> torch.Tensor:
        return torch.as_tensor(self.s1 - self.s2)

    @property
    def stddev(self) -> torch.Tensor:
        return torch.as_tensor(np.sqrt(self.s1 * (1 + self.s1) + self.s2 * (1 + self.s2)))


def _discrete_laplace_cdf(p: dict[str, np.ndarray], y: np.ndarray) -> np.ndarray:
    s1, s2 = p["rate_pos"], p["rate_neg"]
    p1, p2 = s1 / (1 + s1), s2 / (1 + s2)
    k = np.floor(y)
    denom = 1 + s1 + s2
    lower = ((1 + s2) / denom) * np.power(p2, np.maximum(-k, 1.0))
    upper = 1 - (s1 / denom) * np.power(p1, np.maximum(k, 0.0))
    return np.where(k < 0, lower, upper)


def _discrete_laplace_ppf(p: dict[str, np.ndarray], q: float) -> np.ndarray:
    s1, s2 = p["rate_pos"], p["rate_neg"]
    p1, p2 = s1 / (1 + s1), s2 / (1 + s2)
    denom = 1 + s1 + s2
    f_neg1 = s2 / denom
    f_zero = (1 + s2) / denom
    k_neg = np.minimum(
        np.ceil(-np.log(np.clip(q * denom / (1 + s2), 1e-300, 1.0)) / np.log(p2)), -1
    )
    k_pos = np.maximum(np.ceil(np.log(np.clip((1 - q) * denom / s1, 1e-300, 1.0)) / np.log(p1)), 1)
    return np.where(q <= f_neg1, k_neg, np.where(q <= f_zero, 0.0, k_pos))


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


class _StudentTCopulaReference:
    """Student-t copula reference from scipy.stats.multivariate_t."""

    def __init__(self, p: Params, marginal, df: float) -> None:
        q = _np(p)
        w, d = q.pop("cov_factor"), q.pop("scale_diag")
        norm = np.sqrt((w * w).sum(-1) + d * d)
        self.w, self.d = w / norm[..., None], d / norm
        self.corr = self.w @ np.swapaxes(self.w, -1, -2) + np.einsum(
            "...i,ij->...ij", self.d**2, np.eye(self.d.shape[-1])
        )
        self.marginal = marginal(q)
        self.df = df

    def log_prob(self, y: torch.Tensor) -> torch.Tensor:
        yy = y.detach().double().numpy()
        lp = self.marginal.logpdf(yy).sum(-1)
        u = np.clip(self.marginal.cdf(yy), 1e-15, 1 - 1e-15)
        t = stats.t.ppf(u, self.df)
        out = np.empty(yy.shape[:-1])
        for i in np.ndindex(out.shape):
            joint_t = stats.multivariate_t.logpdf(t[i], shape=self.corr[i], df=self.df)
            marg_t = stats.t.logpdf(t[i], self.df).sum()
            out[i] = lp[i] + joint_t - marg_t
        return torch.as_tensor(out)

    def sample(self) -> torch.Tensor:
        rng = np.random.default_rng(1)
        f = rng.standard_normal(self.w.shape[:-2] + (self.w.shape[-1],))
        g = rng.standard_normal(self.d.shape)
        w = rng.gamma(self.df / 2, 2 / self.df, self.d.shape[:-1])
        t = ((self.w @ f[..., None])[..., 0] + self.d * g) / np.sqrt(w)[..., None]
        return torch.as_tensor(self.marginal.ppf(stats.t.cdf(t, self.df)))

    @property
    def mean(self) -> torch.Tensor:
        return torch.as_tensor(self.marginal.mean())

    @property
    def stddev(self) -> torch.Tensor:
        return torch.as_tensor(self.marginal.std())


CASES = _cases()
IDS = [c.id for c in CASES]


def random_params(
    head: kleros.layers.DistributionHead,
    batch: tuple[int, ...] = (64,),
    dtype: torch.dtype = torch.float64,
    seed: int = 0,
    spread: float = 1.0,
) -> Params:
    g = torch.Generator().manual_seed(seed)
    raw = torch.randn(batch + (head.input_size,), generator=g, dtype=dtype) * spread
    with torch.no_grad():  # last-layer heads have weights; the references need plain values
        return head(raw)


def ref_target(case: Case, params: Params, seed: int = 1) -> torch.Tensor:
    torch.manual_seed(seed)
    return case.reference(params).sample()


def numpy_params(params: Params) -> dict[str, np.ndarray]:
    return {k: v.detach().double().numpy() for k, v in params.items()}
