"""The Case record, shared references and helpers of the head cases."""

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.distributions as td
from scipy import stats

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
    # Elements without a mean whose lower tail mean is still served (designs 0033, 0045:
    # the log-logistic head, and the Dagum head for shape <= 20); the others are NaN.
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
    # E[(Y - k)+] of one element in closed form, where even the survival function's
    # integral misses the mass of a heavy tail (default: that integral).
    ref_excess: Callable[[dict[str, np.ndarray], float], float] | None = None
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


def _np(p: Params) -> dict[str, np.ndarray]:
    return {k: v.detach().double().numpy() for k, v in p.items()}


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


def _mixture_cdf(p: dict[str, np.ndarray], y: np.ndarray) -> np.ndarray:
    logits = p["logits"]
    w = np.exp(logits - logits.max(-1, keepdims=True))
    w /= w.sum(-1, keepdims=True)
    return (w * stats.norm.cdf((y[..., None] - p["loc"]) / p["scale"])).sum(-1)


def _expit(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x))


def _no_cdf(p: dict[str, np.ndarray], y: np.ndarray) -> np.ndarray:
    raise AssertionError("directions have no cdf")


def _row_norm(m: np.ndarray) -> np.ndarray:
    return np.sqrt((m * m).sum(-1))


def _lowrank_sigma(p: dict[str, np.ndarray]) -> np.ndarray:
    return np.sqrt((p["cov_factor"] ** 2).sum(-1) + p["scale_diag"] ** 2)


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
