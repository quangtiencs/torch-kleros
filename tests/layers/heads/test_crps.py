"""The closed-form CRPS of the families of design 0011.

Each head is compared with quadrature of the definition, the integral of
``(F(x) - 1{x >= y})^2``, with the cdf from scipy; then come the accuracy claims of the
design's appendix A (float32, narrow distributions, large raw values, gradients).
"""

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pytest
import torch
from scipy import integrate, special, stats

import kleros

F32, F64 = torch.float32, torch.float64
Params = dict[str, torch.Tensor]
Row = dict[str, "float | np.ndarray"]
# Scores above it are not compared in float32, which ends at 3.4e38; the gradient of a
# score in a scale is the score times a factor.
REPRESENTABLE = 1e30


@dataclass(frozen=True)
class Case:
    name: str
    kwargs: dict[str, object]
    # Returns the cdf, the survival function and the kinks of the cdf of one row.
    scipy: Callable[[Row], tuple[Callable[[float], float], Callable[[float], float], tuple]]
    support: tuple[float, float] = (-math.inf, math.inf)

    @property
    def id(self) -> str:
        args = ",".join(f"{k}={v}" for k, v in self.kwargs.items())
        return f"{self.name}({args})"

    def head(self, **extra: object) -> kleros.layers.DistributionHead:
        return getattr(kleros.layers, self.name)(**self.kwargs, **extra)


def _frozen(make: Callable[[Row], object], kinks: Callable[[Row], tuple] = lambda r: ()):
    def build(row: Row):
        dist = make(row)
        return dist.cdf, dist.sf, kinks(row)

    return build


def _at_loc(row: Row) -> tuple:
    return (row["loc"],)


def _asymmetric_laplace(row: Row):
    loc, scale, k = row["loc"], row["scale"], row["asymmetry"]
    p0 = k * k / (1 + k * k)

    def lower(x: float) -> float:
        return p0 * math.exp((x - loc) / (scale * k))

    def upper(x: float) -> float:
        return (1 - p0) * math.exp(-(x - loc) * k / scale)

    return (
        lambda x: lower(x) if x < loc else 1 - upper(x),
        lambda x: 1 - lower(x) if x < loc else upper(x),
        (loc,),
    )


def _mixture_of(family):
    def build(row: Row):
        w = np.exp(row["logits"] - np.max(row["logits"]))
        w = w / w.sum()
        parts = family(row)
        return (
            lambda x: float((w * parts.cdf(x)).sum()),
            lambda x: float((w * parts.sf(x)).sum()),
            tuple(parts.median()),
        )

    return build


_mixture = _mixture_of(lambda row: stats.norm(row["loc"], row["scale"]))


def _histogram(low: float, high: float):
    def build(row: Row):
        pi = np.exp(row["logits"] - np.max(row["logits"]))
        pi = pi / pi.sum()
        edges = np.linspace(low, high, len(pi) + 1)
        upper = np.cumsum(pi)

        def cdf(x: float) -> float:
            if x <= low:
                return 0.0
            if x >= high:
                return 1.0
            i = min(int((x - low) / (edges[1] - edges[0])), len(pi) - 1)
            return float(upper[i] - pi[i] * (edges[i + 1] - x) / (edges[1] - edges[0]))

        return cdf, lambda x: 1.0 - cdf(x), tuple(edges)

    return build


def _bernoulli(row: Row):
    p = 1.0 / (1.0 + math.exp(-float(row["logits"])))
    q = 1.0 - p
    return (
        lambda x: 0.0 if x < 0.0 else (q if x < 1.0 else 1.0),
        lambda x: 1.0 if x < 0.0 else (p if x < 1.0 else 0.0),
        (0.0, 1.0),
    )


def _ordinal(row: Row):
    loc, cut = float(row["loc"]), row["cutpoints"]
    last = len(cut)

    def cdf(x: float) -> float:
        if x < 0.0:
            return 0.0
        if x >= last:
            return 1.0
        return 1.0 / (1.0 + math.exp(-(float(cut[math.floor(x)]) - loc)))

    return cdf, lambda x: 1.0 - cdf(x), tuple(float(k) for k in range(last + 1))


def _discrete_laplace(row: Row):
    s1, s2 = float(row["rate_pos"]), float(row["rate_neg"])
    d = 1 + s1 + s2
    p1, p2 = s1 / (1 + s1), s2 / (1 + s2)

    def cdf(x: float) -> float:
        k = math.floor(x)
        return (1 + s2) / d * p2 ** (-k) if k < 0 else 1 - s1 / d * p1**k

    def sf(x: float) -> float:
        k = math.floor(x)
        return 1 - (1 + s2) / d * p2 ** (-k) if k < 0 else s1 / d * p1**k

    r = int(40 * (1 + math.sqrt(s1 * (1 + s1) + s2 * (1 + s2))))
    return cdf, sf, tuple(float(k) for k in range(-r, r + 1))


def _hurdle(make: Callable[[Row], object]):
    def build(row: Row):
        pi = 1.0 / (1.0 + math.exp(-float(row["gate_logits"])))
        base = make(row)
        return (
            lambda x: pi + (1 - pi) * base.cdf(x),  # type: ignore[attr-defined]
            lambda x: (1 - pi) * base.sf(x),  # type: ignore[attr-defined]
            (0.0,),
        )

    return build


def _discretized_logistic(low: int, high: int):
    """The mixture's step cdf and its survival function, each from its own sigmoid."""

    def build(row: Row):
        logits = np.asarray(row["logits"], dtype=np.float64)
        w = np.exp(logits - logits.max())
        w = w / w.sum()
        loc, scale = np.asarray(row["loc"]), np.asarray(row["scale"])

        def z(x: float) -> np.ndarray:
            return (math.floor(x) + 0.5 - loc) / scale

        def cdf(x: float) -> float:
            if x < low:
                return 0.0
            return 1.0 if x >= high else float((w * special.expit(z(x))).sum())

        def sf(x: float) -> float:
            if x < low:
                return 1.0
            return 0.0 if x >= high else float((w * special.expit(-z(x))).sum())

        return cdf, sf, tuple(float(k) for k in range(low, high + 1))

    return build


def _counts(make: Callable[[Row], object]):
    def build(row: Row):
        dist = make(row)
        n = int(row["total_count"])
        return dist.cdf, dist.sf, tuple(float(k) for k in range(n + 1))  # type: ignore[attr-defined]

    return build


def _unbounded_counts(make: Callable[[Row], object], mean_sd: Callable[[Row], tuple]):
    def build(row: Row):
        dist = make(row)
        mean, sd = mean_sd(row)
        top = int(mean + 40 * (1 + sd))
        return dist.cdf, dist.sf, tuple(float(k) for k in range(top + 1))  # type: ignore[attr-defined]

    return build


def _zero_inflated(counts: Callable[[Row], tuple]):
    def build(row: Row):
        pi = 1.0 / (1.0 + math.exp(-float(row["gate_logits"])))
        cdf, sf, kinks = counts(row)
        return (
            lambda x: pi + (1 - pi) * cdf(x) if x >= 0 else 0.0,
            lambda x: (1 - pi) * sf(x) if x >= 0 else 1.0,
            kinks,
        )

    return build


def _nb_mean_sd(row: Row) -> tuple:
    mu, r = float(row["rate"]), float(row["concentration"])
    return mu, math.sqrt(mu * (1 + mu / r))


def _truncated(low: float, high: float):
    def build(row: Row):
        loc, scale = float(row["loc"]), float(row["scale"])
        dist = stats.truncnorm((low - loc) / scale, (high - loc) / scale, loc, scale)
        return dist.cdf, dist.sf, (loc,)

    return build


def _skew_student_t(df: float):
    def build(row: Row):
        loc, scale, g = float(row["loc"]), float(row["scale"]), float(row["asymmetry"])
        p0 = 1 / (1 + g * g)

        def cdf(x: float) -> float:
            z = (x - loc) / scale
            return (
                2 * p0 * stats.t.cdf(g * z, df)
                if z < 0
                else 1 - 2 * (1 - p0) * stats.t.sf(z / g, df)
            )

        def sf(x: float) -> float:
            z = (x - loc) / scale
            return (
                1 - 2 * p0 * stats.t.cdf(g * z, df)
                if z < 0
                else 2 * (1 - p0) * stats.t.sf(z / g, df)
            )

        return cdf, sf, (loc,)

    return build


def _beta(row: Row):
    mu, phi = float(row["proportion"]), float(row["concentration"])
    return stats.beta(mu * phi, (1 - mu) * phi)


def _zero_one_beta(row: Row):
    logits = np.asarray(row["gate_logits"], dtype=np.float64)
    p0, pm, p1 = np.exp(logits - logits.max()) / np.exp(logits - logits.max()).sum()
    base = _beta(row)

    def cdf(x: float) -> float:
        return 0.0 if x < 0 else (1.0 if x >= 1 else p0 + pm * base.cdf(x))

    def sf(x: float) -> float:
        return 1.0 if x < 0 else (0.0 if x >= 1 else p1 + pm * base.sf(x))

    return cdf, sf, (0.0, 1.0)


def _student_t(df: float):
    return _frozen(lambda r: stats.t(df, r["loc"], r["scale"]), _at_loc)


_NORMAL = _frozen(lambda r: stats.norm(r["loc"], r["scale"]), _at_loc)

CASES = [
    Case("IndependentNormal", {}, _NORMAL),
    Case("IndependentLaplace", {}, _frozen(lambda r: stats.laplace(r["loc"], r["scale"]), _at_loc)),
    Case("IndependentLogistic", {}, _frozen(lambda r: stats.logistic(r["loc"], r["scale"]))),
    Case("IndependentCauchy", {}, _frozen(lambda r: stats.cauchy(r["loc"], r["scale"]), _at_loc)),
    Case("IndependentGumbel", {}, _frozen(lambda r: stats.gumbel_r(r["loc"], r["scale"]), _at_loc)),
    Case("IndependentStudentT", {"df": 3.0}, _student_t(3.0)),
    Case("IndependentStudentT", {"df": 1.0}, _student_t(1.0)),
    Case("IndependentStudentT", {"df": 0.8}, _student_t(0.8)),
    Case("IndependentAsymmetricLaplace", {}, _asymmetric_laplace),
    Case("IndependentSkewStudentT", {"df": 4.0}, _skew_student_t(4.0)),
    Case("IndependentSkewStudentT", {"df": 1.5}, _skew_student_t(1.5)),
    Case(
        "IndependentTruncatedNormal",
        {"low": -0.5, "high": 1.5},
        _truncated(-0.5, 1.5),
        support=(-0.5, 1.5),
    ),
    Case(
        "IndependentTruncatedNormal",
        {"low": 0.0},
        _truncated(0.0, math.inf),
        support=(0.0, math.inf),
    ),
    Case(
        "IndependentTruncatedNormal",
        {"high": 0.5},
        _truncated(-math.inf, 0.5),
        support=(-math.inf, 0.5),
    ),
    Case(
        "IndependentLogNormal",
        {},
        _frozen(
            lambda r: stats.lognorm(r["scale"], scale=math.exp(r["loc"])),
            lambda r: (math.exp(r["loc"]),),
        ),
        support=(0.0, math.inf),
    ),
    # The cdf of the latent normal, integrated between the bounds only.
    Case("IndependentCensoredNormal", {"low": -0.5, "high": 1.5}, _NORMAL, support=(-0.5, 1.5)),
    Case("IndependentCensoredNormal", {"low": 0.0}, _NORMAL, support=(0.0, math.inf)),
    Case("IndependentCensoredNormal", {"high": 0.5}, _NORMAL, support=(-math.inf, 0.5)),
    Case(
        "IndependentGamma",
        {},
        _frozen(
            lambda r: stats.gamma(r["concentration"], scale=r["scale"]),
            lambda r: (r["concentration"] * r["scale"],),
        ),
        support=(0.0, math.inf),
    ),
    Case("IndependentMixtureNormal", {"num_components": 3}, _mixture),
    Case(
        "IndependentMixtureLaplace",
        {"num_components": 3},
        _mixture_of(lambda row: stats.laplace(row["loc"], row["scale"])),
    ),
    Case(
        "IndependentMixtureLogNormal",
        {"num_components": 3},
        _mixture_of(lambda row: stats.lognorm(row["scale"], scale=np.exp(row["loc"]))),
        support=(0.0, math.inf),
    ),
    Case("IndependentHistogram", {"bounds": (-1.0, 2.5), "num_bins": 8}, _histogram(-1.0, 2.5)),
    Case("IndependentBernoulli", {}, _bernoulli, support=(0.0, 1.0)),
    Case("IndependentBernoulli", {"link": "probit"}, _bernoulli, support=(0.0, 1.0)),
    Case("IndependentBernoulli", {"link": "cloglog"}, _bernoulli, support=(0.0, 1.0)),
    Case("IndependentBernoulli", {"link": "cauchit"}, _bernoulli, support=(0.0, 1.0)),
    Case("IndependentOrdinalLogistic", {"num_categories": 5}, _ordinal, support=(0.0, 4.0)),
    Case("IndependentDiscreteLaplace", {}, _discrete_laplace),
    Case(
        "IndependentHurdleGamma",
        {},
        _hurdle(lambda r: stats.gamma(r["concentration"], scale=r["scale"])),
        support=(0.0, math.inf),
    ),
    Case(
        "IndependentHurdleLogNormal",
        {},
        _hurdle(lambda r: stats.lognorm(r["scale"], scale=math.exp(r["loc"]))),
        support=(0.0, math.inf),
    ),
    Case(
        "IndependentBinomial",
        {"total_count": 20.0},
        _counts(lambda r: stats.binom(int(r["total_count"]), 1 / (1 + math.exp(-r["logits"])))),
        support=(0.0, 20.0),
    ),
    Case(
        "IndependentPoisson",
        {},
        _unbounded_counts(
            lambda r: stats.poisson(r["rate"]),
            lambda r: (float(r["rate"]), math.sqrt(float(r["rate"]))),
        ),
        support=(0.0, math.inf),
    ),
    Case(
        "IndependentNegativeBinomial",
        {},
        _unbounded_counts(
            lambda r: stats.nbinom(
                r["concentration"], r["concentration"] / (r["concentration"] + r["rate"])
            ),
            _nb_mean_sd,
        ),
        support=(0.0, math.inf),
    ),
    Case(
        "IndependentZeroInflatedPoisson",
        {},
        _zero_inflated(
            _unbounded_counts(
                lambda r: stats.poisson(r["rate"]),
                lambda r: (float(r["rate"]), math.sqrt(float(r["rate"]))),
            )
        ),
        support=(0.0, math.inf),
    ),
    Case(
        "IndependentZeroInflatedNegativeBinomial",
        {},
        _zero_inflated(
            _unbounded_counts(
                lambda r: stats.nbinom(
                    r["concentration"], r["concentration"] / (r["concentration"] + r["rate"])
                ),
                _nb_mean_sd,
            )
        ),
        support=(0.0, math.inf),
    ),
    Case(
        "IndependentWeibull",
        {},
        _frozen(lambda r: stats.weibull_min(r["concentration"], scale=r["scale"])),
        support=(0.0, math.inf),
    ),
    Case("IndependentBeta", {}, _frozen(_beta), support=(0.0, 1.0)),
    Case("IndependentZeroOneInflatedBeta", {}, _zero_one_beta, support=(0.0, 1.0)),
    Case(
        "IndependentMixtureDiscretizedLogistic",
        {"num_components": 3, "low": -3, "high": 6},
        _discretized_logistic(-3, 6),
        support=(-3.0, 6.0),
    ),
    Case(
        "IndependentBetaBinomial",
        {"total_count": 30.0},
        _counts(
            lambda r: stats.betabinom(
                int(r["total_count"]),
                r["proportion"] * r["concentration"],
                (1 - r["proportion"]) * r["concentration"],
            )
        ),
        support=(0.0, 30.0),
    ),
]
EVERY_HEAD = pytest.mark.parametrize("case", CASES, ids=lambda c: c.id)


def _draw(case: Case, rows: int, spread: float = 1.0, dtype: torch.dtype = F64, seed: int = 0):
    """Return a head, distribution parameters from raw values of scale ``spread``, and targets."""
    head = case.head().to(dtype)
    g = torch.Generator().manual_seed(seed)
    raw = spread * torch.randn(rows, head.input_size, dtype=dtype, generator=g)
    p = head(raw)
    return head, raw, p, head.sample(p, generator=g)


def _scale(p: Params) -> torch.Tensor:
    """Return a scale of the distribution, per row."""
    if "cutpoints" in p:  # ordered classes: one class
        return torch.ones(p["loc"].shape[:1], dtype=F64)
    if "proportion" in p and "total_count" not in p:  # on [0, 1]: the beta's spread
        mu, phi = p["proportion"].double(), p["concentration"].double()
        return torch.sqrt(mu * (1 - mu) / (1 + phi))
    if "rate" in p:  # unbounded counts: one count or the standard deviation
        mu = p["rate"].double()
        r = p["concentration"].double() if "concentration" in p else torch.full_like(mu, math.inf)
        return torch.clamp(torch.sqrt(mu * (1 + mu / r)), min=1.0)
    if "total_count" in p:  # counts of trials: one count
        return torch.ones(p["total_count"].shape[:1], dtype=F64)
    if "rate_pos" in p:  # discrete Laplace: its standard deviation
        s1, s2 = p["rate_pos"].double(), p["rate_neg"].double()
        return torch.sqrt(s1 * (1 + s1) + s2 * (1 + s2))
    if "scale" not in p:
        # Bernoulli has unit range; histogram has bin width 3.5 / 8.
        val = 1.0 if p["logits"].ndim == 1 else 3.5 / 8
        return torch.full(p["logits"].shape[:1], val, dtype=F64)
    s = p["scale"].double()
    return s.amin(-1) if "logits" in p else s


def _cast(p: Params, dtype: torch.dtype) -> Params:
    return {k: v.to(dtype) for k, v in p.items()}


def _representable(case: Case, p: Params) -> torch.Tensor:
    """Rows whose score float32 can form: the Weibull's factor Gamma(1 + 1/k) overflows below
    a concentration of 0.03, whatever the scale (its documented limit)."""
    if case.name == "IndependentWeibull":
        return p["concentration"].detach() > 0.03
    return torch.ones(next(iter(p.values())).shape[:1], dtype=torch.bool)


def _quadrature(case: Case, row: Row, y: float) -> float:
    cdf, sf, kinks = case.scipy(row)
    lo, hi = case.support
    y = min(max(y, lo), hi)
    knots = sorted({k for k in kinks if lo < k < hi} | ({y} if lo < y < hi else set()))
    edges = [lo, *knots, hi]
    total = 0.0
    for a, b in zip(edges[:-1], edges[1:], strict=True):
        f = (lambda x: cdf(x) ** 2) if b <= y else (lambda x: sf(x) ** 2)
        total += integrate.quad(f, a, b, limit=500, epsabs=0, epsrel=1e-12)[0]
    return total


# ---------------------------------------------------------------- the closed forms


def test_the_heads_with_a_closed_form() -> None:
    """Exactly these heads have a score: no subclass or composed head inherits the flag."""
    have = {n for n in dir(kleros.layers) if getattr(getattr(kleros.layers, n), "has_crps", False)}
    assert have == {case.name for case in CASES} | {
        "IndependentSplineQuantile",
        # Its score is the excess and the deficit of its own pieces: tested in
        # test_rational_quadratic_spline.py against quadrature, in float32 and at large raw.
        "IndependentRationalQuadraticSpline",
        "IndependentVonMises",  # the circular score, tested on its own below
        # Its score and its gradient in df: tested in test_student_t_learned_df.py
        # against mpmath.
        "IndependentStudentTLearnedDf",
    }


@EVERY_HEAD
def test_crps_matches_the_integral_definition(case: Case) -> None:
    head, _, p, y = _draw(case, rows=16)
    crps = head.crps(p, y)
    assert crps.shape == y.shape and crps.dtype == F64
    for i in range(len(y)):
        row = {k: (v[i].item() if v[i].ndim == 0 else v[i].detach().numpy()) for k, v in p.items()}
        want = _quadrature(case, row, float(y[i]))
        # A censored score is 0 when the latent normal lies beyond a bound.
        np.testing.assert_allclose(float(crps[i]), want, rtol=1e-6, atol=1e-9 * float(_scale(p)[i]))


@EVERY_HEAD
def test_crps_is_non_negative_and_its_gradient_in_y_is_2f_minus_1(case: Case) -> None:
    head, _, p, y = _draw(case, rows=400)
    if case.name == "IndependentGamma":
        # Below 1e-7 of the mean the two terms of the gradient in y cancel (design 0011).
        y = torch.maximum(y, 1e-3 * head.mean(p))
    if case.name == "IndependentCensoredNormal":
        # The score has a kink where the cdf jumps: at a bound.
        lo, hi = case.support
        latent = p["loc"] + 0.5 * p["scale"]
        y = latent.clamp(max(lo, -1e9) + 0.01, min(hi, 1e9) - 0.01)
    if case.name == "IndependentBernoulli":
        # The step cdf jumps at 0 and 1; test away from the jumps (below, inside, above).
        y = torch.linspace(-0.75, 1.75, len(y), dtype=F64)
        y = torch.where((y.abs() < 0.05) | ((y - 1).abs() < 0.05), y + 0.1, y)
    if case.name in (
        "IndependentOrdinalLogistic",
        "IndependentDiscreteLaplace",
        "IndependentBinomial",
        "IndependentBetaBinomial",
        "IndependentMixtureDiscretizedLogistic",
        "IndependentPoisson",
        "IndependentNegativeBinomial",
        "IndependentZeroInflatedPoisson",
        "IndependentZeroInflatedNegativeBinomial",
    ):
        # Step cdfs jump at the integers; test between them, beyond the classes too.
        y = y + 0.37 if case.name != "IndependentOrdinalLogistic" else y
        if case.name == "IndependentOrdinalLogistic":
            y = torch.linspace(-1.5, 5.5, len(y), dtype=F64)
            y = torch.where((y - y.round()).abs() < 0.05, y + 0.1, y)
    if case.name == "IndependentZeroOneInflatedBeta":
        # The cdf jumps at the atoms 0 and 1: test inside and beyond the bounds.
        inside = (y > 0) & (y < 1)
        y = torch.where(inside, y, torch.linspace(-0.5, 1.5, len(y), dtype=F64))
        y = torch.where((y.abs() < 0.02) | ((y - 1).abs() < 0.02), y + 0.05, y)
    if case.name.startswith("IndependentHurdle"):
        # The cdf jumps at the zeros of the gate: test the positive part.
        y = torch.where(y > 0, y, head.mean(p))
    y = y.clone().requires_grad_()
    crps = head.crps(p, y)
    (grad,) = torch.autograd.grad(crps.sum(), y)
    assert torch.all(crps >= 0)
    torch.testing.assert_close(grad, 2 * head.cdf(p, y.detach()) - 1, rtol=0, atol=1e-5)


@EVERY_HEAD
def test_crps_in_float32(case: Case) -> None:
    head, _, p64, y64 = _draw(case, rows=4000, seed=1)
    p32, y32 = _cast(p64, F32), y64.to(F32)
    y32 = torch.where(head._in_support(y32), y32, head.safe_value(p32))
    want = head.crps(_cast(p32, F64), y32.double())
    got = head.crps(p32, y32)
    keep = _representable(case, p32)
    assert got.dtype == F32 and torch.all(got[keep] >= 0)
    atol = 1e-5 * _scale(p32)
    assert torch.all(((got.double() - want).abs() <= 1e-4 * want + atol)[keep])


@EVERY_HEAD
def test_crps_at_large_raw_values(case: Case) -> None:
    """Finite scores and gradients at raw values of scale 10, wherever float32 holds the score."""
    head, raw, _, _ = _draw(case, rows=4000, spread=10.0, dtype=F32, seed=4)
    raw = raw.requires_grad_()
    p = head(raw)
    with torch.no_grad():
        # A generator of its own, not the global one, whose state depends on the tests that
        # ran before in the same process. Seed 0 draws targets at which both negative
        # binomial heads had an infinite gradient before 0.24.3.
        y = head.sample(p, generator=torch.Generator().manual_seed(0))
        reference = head.crps(_cast(p, F64), y.double())
        # The backward of softplus multiplies the gradient by exp(raw) before dividing, so
        # a gradient of 1e31 in a scale overflows float32 at raw = 18: keep a margin.
        keep = torch.isfinite(reference) & (reference < REPRESENTABLE / 100)
        keep &= _representable(case, p)
    crps = head.crps(p, y)
    (grad,) = torch.autograd.grad(crps[keep].sum(), raw)
    assert int(keep.sum()) > 2000
    assert torch.isfinite(crps[keep]).all() and torch.all(crps[keep] >= 0)
    assert torch.isfinite(grad[keep]).all()


@EVERY_HEAD
def test_crps_has_a_finite_gradient_at_the_safe_value(case: Case) -> None:
    """A masked target is replaced by ``safe_value``; its gradient must not be NaN."""
    head, raw, _, _ = _draw(case, rows=64, dtype=F32)
    raw = raw.requires_grad_()
    p = head(raw)
    crps = head.crps(p, head.safe_value(p))
    (grad,) = torch.autograd.grad(crps.sum(), raw)
    assert torch.isfinite(crps).all() and torch.isfinite(grad).all()


@pytest.mark.parametrize("name", ["IndependentNormal", "IndependentLaplace", "IndependentGumbel"])
def test_crps_follows_the_target_statistics(name: str) -> None:
    """A head with statistics scores ``loc + scale * y`` as ``scale`` times the plain score."""
    plain = getattr(kleros.layers, name)().double()
    scaled = getattr(kleros.layers, name)(target_loc=250000.0, target_scale=4.0).double()
    raw = torch.randn(32, plain.input_size, dtype=F64, generator=torch.Generator().manual_seed(0))
    p, q = plain(raw), scaled(raw)
    y = plain.sample(p, generator=torch.Generator().manual_seed(1))
    torch.testing.assert_close(
        scaled.crps(q, 250000.0 + 4 * y), 4 * plain.crps(p, y), rtol=1e-9, atol=0
    )


# ---------------------------------------------------------------- identities between families


def _location_scale(rows: int = 200) -> tuple[Params, torch.Tensor]:
    g = torch.Generator().manual_seed(3)
    p = {
        "loc": torch.randn(rows, dtype=F64, generator=g),
        "scale": torch.exp(torch.randn(rows, dtype=F64, generator=g)),
    }
    return p, p["loc"] + 3 * p["scale"] * torch.randn(rows, dtype=F64, generator=g)


def test_student_t_at_one_degree_of_freedom_is_the_cauchy_score() -> None:
    p, y = _location_scale()
    cauchy = kleros.layers.IndependentCauchy().crps(p, y)
    torch.testing.assert_close(
        kleros.layers.IndependentStudentT(df=1.0).crps(p, y), cauchy, rtol=1e-12, atol=0
    )
    # The formula has a removable singularity at 1: both sides of it agree with the limit.
    for df in (1 - 1e-6, 1 + 1e-6):
        near = kleros.layers.IndependentStudentT(df=df).crps(p, y)
        torch.testing.assert_close(near, cauchy, rtol=1e-5, atol=0)


def test_student_t_tends_to_the_normal_score() -> None:
    p, y = _location_scale()
    normal = kleros.layers.IndependentNormal().crps(p, y)
    torch.testing.assert_close(
        kleros.layers.IndependentStudentT(df=1e7).crps(p, y), normal, rtol=1e-5, atol=0
    )


def test_student_t_score_is_infinite_at_half_a_degree_of_freedom() -> None:
    p, y = _location_scale(4)
    head = kleros.layers.IndependentStudentT(df=0.5)
    assert head.has_crps
    with pytest.raises(ValueError, match=r"infinite for df <= 1/2, got df=0.5; use df > 1/2"):
        head.crps(p, y)
    with pytest.raises(ValueError, match="infinite for df <= 1/2"):
        kleros.losses.CRPSLoss(head, validate=False)(p, y)


def test_asymmetric_laplace_without_asymmetry_is_the_laplace_score() -> None:
    p, y = _location_scale()
    want = kleros.layers.IndependentLaplace().crps(p, y)
    q = {**p, "asymmetry": torch.ones_like(y)}
    torch.testing.assert_close(kleros.layers.IndependentAsymmetricLaplace().crps(q, y), want)


def test_a_mixture_of_equal_components_is_the_normal_score() -> None:
    p, y = _location_scale()
    want = kleros.layers.IndependentNormal().crps(p, y)
    for k in (1, 3):
        q = {
            "logits": torch.linspace(-1, 1, k, dtype=F64).expand(len(y), k),
            "loc": p["loc"][:, None].expand(-1, k),
            "scale": p["scale"][:, None].expand(-1, k),
        }
        head = kleros.layers.IndependentMixtureNormal(num_components=k)
        torch.testing.assert_close(head.crps(q, y), want, rtol=1e-9, atol=0)


def test_censoring_far_away_is_the_normal_score() -> None:
    p, y = _location_scale()
    want = kleros.layers.IndependentNormal().crps(p, y)
    head = kleros.layers.IndependentCensoredNormal(low=-1e6, high=1e6)
    torch.testing.assert_close(head.crps(p, y), want, rtol=1e-9, atol=0)


def test_a_target_beyond_the_support_adds_its_distance() -> None:
    g = torch.Generator().manual_seed(0)
    censored = kleros.layers.IndependentCensoredNormal(low=-0.5, high=1.5).double()
    p = censored(torch.randn(50, 2, dtype=F64, generator=g))
    beyond = torch.rand(50, dtype=F64, generator=g)
    for bound, sign in ((-0.5, -1.0), (1.5, 1.0)):
        at = censored.crps(p, torch.full((50,), bound, dtype=F64))
        torch.testing.assert_close(censored.crps(p, bound + sign * beyond), at + beyond)
    for name in ("IndependentLogNormal", "IndependentGamma"):
        head = getattr(kleros.layers, name)().double()
        p = head(torch.randn(50, 2, dtype=F64, generator=g))
        near = head.crps(p, torch.full((50,), 1e-300, dtype=F64))
        torch.testing.assert_close(
            head.crps(p, torch.zeros(50, dtype=F64)), near, rtol=1e-9, atol=0
        )
        torch.testing.assert_close(head.crps(p, -beyond), near + beyond, rtol=1e-9, atol=0)
    bernoulli = kleros.layers.IndependentBernoulli().double()
    p = bernoulli(torch.randn(50, 1, dtype=F64, generator=g))
    for bound, sign in ((0.0, -1.0), (1.0, 1.0)):
        at = bernoulli.crps(p, torch.full((50,), bound, dtype=F64))
        torch.testing.assert_close(bernoulli.crps(p, bound + sign * beyond), at + beyond)


def test_cauchy_score_is_finite_although_the_mean_is_not() -> None:
    head = kleros.layers.IndependentCauchy()
    p = {"loc": torch.zeros(3, dtype=F64), "scale": torch.ones(3, dtype=F64)}
    y = torch.tensor([0.0, 1.0, 1e6], dtype=F64)
    want = torch.tensor(
        [
            2 * math.log(2.0) / math.pi,
            0.5 + math.log(2.0) / math.pi,
            (2 / math.pi) * (1e6 * math.atan(1e6) - 0.5 * math.log1p(1e12) + math.log(2.0)),
        ],
        dtype=F64,
    )
    torch.testing.assert_close(head.crps(p, y), want, rtol=1e-12, atol=0)


# ---------------------------------------------------------------- centred forms (appendix A3)


def _relative(head, p64: Params, y64: torch.Tensor) -> float:
    p32, y32 = _cast(p64, F32), y64.to(F32)
    want = head.crps(_cast(p32, F64), y32.double())
    got = head.crps(p32, y32).double()
    assert torch.all(got >= 0)
    return float(((got - want).abs() / torch.maximum(want, 1e-3 * _scale(p32))).max())


@pytest.mark.parametrize("width", [1e-2, 1e-4, 1e-6])
def test_narrow_log_normal_keeps_its_accuracy(width: float) -> None:
    """The published form subtracts terms 1 / width times the score: 6e-2 at 1e-4."""
    head = kleros.layers.IndependentLogNormal()
    g = torch.Generator().manual_seed(2)
    # loc = 0, so that log y is as accurate as y and the error is the formula's.
    p = {
        "loc": torch.zeros(4000, dtype=F64),
        "scale": width * (0.5 + torch.rand(4000, dtype=F64, generator=g)),
    }
    assert _relative(head, p, head.sample(p, generator=g)) < 1e-5


def test_wide_log_normal_keeps_its_accuracy() -> None:
    """Both forms on each side of the switch at scale = 1, and scales up to 12."""
    head = kleros.layers.IndependentLogNormal()
    g = torch.Generator().manual_seed(2)
    scale = torch.cat(
        [torch.linspace(0.9, 1.1, 2000, dtype=F64), torch.linspace(1.1, 12.0, 2000, dtype=F64)]
    )
    p = {"loc": torch.randn(4000, dtype=F64, generator=g), "scale": scale}
    y = head.sample(p, generator=g)
    assert _relative(head, p, y) < 1e-4
    # The two forms agree where they meet.
    q = {"loc": p["loc"][:2000], "scale": torch.full((2000,), 1.0, dtype=F64)}
    below = {"loc": q["loc"], "scale": torch.full((2000,), 1.0 - 1e-12, dtype=F64)}
    torch.testing.assert_close(
        head.crps(q, y[:2000]), head.crps(below, y[:2000]), rtol=1e-9, atol=0
    )


def test_concentrated_gamma_keeps_its_accuracy() -> None:
    """Relative spread 0.01: 7e-6, where the published form is wrong by 2e-2 in float32.

    The largest error is below the largest change that rounding y to float32 makes
    (design 0011, addendum).
    """
    head = kleros.layers.IndependentGamma()
    g = torch.Generator().manual_seed(2)
    p = {
        "concentration": (0.5 + torch.rand(4000, dtype=F64, generator=g)) * 1e4,
        "scale": torch.exp(torch.randn(4000, dtype=F64, generator=g)),
    }
    assert _relative(head, p, head.sample(p, generator=g)) < 1e-5


@pytest.mark.parametrize("width", [1e-2, 1e-4])
def test_narrow_censored_normal_keeps_its_accuracy(width: float) -> None:
    """The latent normal far beyond a bound: the published form goes negative."""
    head = kleros.layers.IndependentCensoredNormal(low=-0.5, high=1.5)
    g = torch.Generator().manual_seed(2)
    p = {
        "loc": torch.randn(4000, dtype=F64, generator=g),
        "scale": width * (0.5 + torch.rand(4000, dtype=F64, generator=g)),
    }
    assert _relative(head, p, head.sample(p, generator=g)) < 1e-4


def test_mixture_score_at_a_large_location() -> None:
    """Every argument is a difference, so a shift of 250000 costs nothing but y's rounding."""
    head = kleros.layers.IndependentMixtureNormal(
        num_components=3, target_loc=250000.0, target_scale=0.5
    ).double()
    g = torch.Generator().manual_seed(3)
    p = head(torch.randn(2000, head.input_size, dtype=F64, generator=g))
    assert _relative(head, p, head.sample(p, generator=g)) < 1e-4


# ---------------------------------------------------------------- CRPSLoss


def test_crps_loss_trains_every_head_with_a_closed_form() -> None:
    for case in CASES:
        head, raw, _, y = _draw(case, rows=32, dtype=F32)
        raw = raw.requires_grad_()
        loss = kleros.losses.CRPSLoss(head)(head(raw), y)
        (grad,) = torch.autograd.grad(loss, raw)
        assert loss.ndim == 0 and torch.isfinite(loss) and torch.isfinite(grad).all(), case.id


def test_crps_loss_unit_of_a_log_target() -> None:
    """Statistics of log y: the unit of y is exp(target_loc) * target_scale."""
    head = kleros.layers.IndependentLogNormal(target_loc=3.0, target_scale=0.25).double()
    g = torch.Generator().manual_seed(0)
    p = head(torch.randn(64, 2, dtype=F64, generator=g))
    y = head.sample(p, generator=g)
    want = head.crps(p, y) / (math.exp(3.0) * 0.25)
    torch.testing.assert_close(kleros.losses.CRPSLoss(head, "none", validate=False)(p, y), want)
    # The loss of exp(3) * y under the shifted head is the loss of y under the plain one.
    plain = kleros.layers.IndependentLogNormal(target_scale=0.25).double()
    q = {"loc": p["loc"] - 3.0, "scale": p["scale"]}
    torch.testing.assert_close(
        kleros.losses.CRPSLoss(plain, "none", validate=False)(q, y / math.exp(3.0)), want
    )


def test_crps_loss_unit_of_a_scale_only_head() -> None:
    head = kleros.layers.IndependentGamma(target_scale=40.0).double()
    g = torch.Generator().manual_seed(0)
    p = head(torch.randn(64, 2, dtype=F64, generator=g))
    y = head.sample(p, generator=g)
    loss = kleros.losses.CRPSLoss(head, "none", validate=False)(p, y)
    torch.testing.assert_close(loss, head.crps(p, y) / 40.0)


def test_crps_loss_masks_a_nan_target_of_every_head() -> None:
    for case in CASES:
        head, raw, _, y = _draw(case, rows=16, dtype=F32)
        raw = raw.requires_grad_()
        mask = torch.arange(16) % 2 == 0
        y = torch.where(mask, y, torch.full_like(y, torch.nan))
        loss = kleros.losses.CRPSLoss(head)(head(raw), y, mask=mask)
        (grad,) = torch.autograd.grad(loss, raw)
        assert torch.isfinite(loss) and torch.isfinite(grad).all(), case.id
        assert torch.all(grad[~mask] == 0), case.id


# ---------------------------------------------------------------- the circular score


def _circular_reference(kappa: float, delta: float) -> float:
    """pi/4 - (4/pi) sum_odd (A_n cos(n delta) - A_n^2 / 2) / n^2, A_n from scipy, float64."""
    from scipy import special

    n = np.arange(1, 4001, 2, dtype=np.float64)
    amp = special.ive(n, kappa) / special.ive(0, kappa)
    return float(
        math.pi / 4 - (4 / math.pi) * np.sum((amp * np.cos(n * delta) - amp**2 / 2) / n**2)
    )


@pytest.mark.parametrize("kappa", [1e-6, 0.1, 1.0, 20.0, 49.9, 50.0, 300.0, 1e4])
def test_circular_crps_matches_the_fourier_series(kappa: float) -> None:
    """E d(X, y) - E d(X, X') / 2 with the arc distance, against a series built on scipy."""
    head = kleros.layers.IndependentVonMises()
    deltas = [0.0, 1e-3, 0.3, 1.0, 2.0, math.pi / 2, 3.0, math.pi - 1e-3, -2.5]
    y = torch.tensor(deltas, dtype=F64) + 1.2
    p = {"loc": torch.full_like(y, 1.2), "concentration": torch.full_like(y, kappa)}
    got = head.crps(p, y)
    want = torch.tensor([_circular_reference(kappa, d) for d in deltas], dtype=F64)
    torch.testing.assert_close(got, want, rtol=1e-9, atol=0)


def test_circular_crps_is_periodic_and_crosses_the_cut() -> None:
    head = kleros.layers.IndependentVonMises()
    p = {
        "loc": torch.tensor([math.pi - 0.1] * 3, dtype=F64),
        "concentration": torch.full((3,), 8.0, dtype=F64),
    }
    y = torch.tensor([-math.pi + 0.1, math.pi + 0.1, 3 * math.pi + 0.1], dtype=F64)
    got = head.crps(p, y)
    torch.testing.assert_close(got, got[:1].expand(3))
    # 0.2 rad away across the cut, not 2 pi - 0.2.
    near = head.crps(p, torch.tensor([math.pi - 0.3] * 3, dtype=F64))
    torch.testing.assert_close(got, near)


@pytest.mark.parametrize("kappa", [1e-3, 1.0, 30.0, 70.0, 1e3, 1e5])
def test_circular_crps_in_float32(kappa: float) -> None:
    head = kleros.layers.IndependentVonMises()
    g = torch.Generator().manual_seed(0)
    loc = (torch.rand(4000, generator=g) * 2 - 1) * math.pi
    y = loc + (torch.rand(4000, generator=g) * 2 - 1) * math.pi  # within half a turn
    k = torch.full_like(loc, kappa)
    got = head.crps({"loc": loc, "concentration": k}, y)
    want = head.crps({"loc": loc.double(), "concentration": k.double()}, y.double())
    floor = (
        1e-3 * math.sqrt(-2 * math.log(float(special_ratio(kappa))))
        if kappa < 1e4
        else 1e-3 / math.sqrt(kappa)
    )
    assert got.dtype == F32 and torch.all(got >= 0)
    assert ((got.double() - want).abs() / want.clamp(min=floor)).max() < 1e-5


def special_ratio(kappa: float) -> float:
    from scipy import special

    return float(special.ive(1, kappa) / special.ive(0, kappa))


@pytest.mark.parametrize("kappa", [0.5, 5.0, 49.0, 60.0, 2000.0])
def test_circular_crps_gradients(kappa: float) -> None:
    """Gradients in y, loc and the concentration against central differences, float64."""
    head = kleros.layers.IndependentVonMises()
    sd = math.sqrt(-2 * math.log(special_ratio(kappa)))
    deltas = torch.tensor([-2.0, -0.7, 0.2, 1.1, 2.9], dtype=F64) * min(sd, 1.0)
    y = (0.4 + deltas).requires_grad_()
    loc = torch.full_like(deltas, 0.4).requires_grad_()
    k = torch.full_like(deltas, kappa).requires_grad_()
    score = head.crps({"loc": loc, "concentration": k}, y)
    gy, gl, gk = torch.autograd.grad(score.sum(), (y, loc, k))
    torch.testing.assert_close(gl, -gy)
    h = 1e-6

    def at(dy: float = 0.0, dk: float = 0.0) -> torch.Tensor:
        with torch.no_grad():
            return head.crps({"loc": loc, "concentration": k + dk * kappa}, y + dy)

    torch.testing.assert_close(gy, (at(dy=h) - at(dy=-h)) / (2 * h), rtol=1e-5, atol=1e-8)
    torch.testing.assert_close(gk * kappa, (at(dk=h) - at(dk=-h)) / (2 * h), rtol=1e-4, atol=1e-8)


def test_circular_crps_is_finite_at_extreme_concentrations() -> None:
    head = kleros.layers.IndependentVonMises()
    k = torch.tensor([1e-30, 1e-19, 1e-6, 49.999, 50.0, 1e10, 3e38]).requires_grad_()
    y = torch.tensor([0.1, 3.0, -2.0, 0.5, -0.5, 1e-4, 3.1])
    score = head.crps({"loc": torch.zeros(7), "concentration": k}, y)
    (grad,) = torch.autograd.grad(score.sum(), k)
    assert torch.isfinite(score).all() and torch.all(score >= 0) and torch.isfinite(grad).all()


def test_crps_loss_trains_the_von_mises_head() -> None:
    head = kleros.layers.IndependentVonMises()
    g = torch.Generator().manual_seed(0)
    raw = (10 * torch.randn(64, head.input_size, generator=g)).requires_grad_()
    y = (torch.rand(64, generator=g) * 2 - 1) * math.pi
    loss = kleros.losses.CRPSLoss(head)(head(raw), y)
    (grad,) = torch.autograd.grad(loss, raw)
    assert torch.isfinite(loss) and torch.isfinite(grad).all()


# ---------------------------------------------------------------- the binomial heads


def _rps(cdf: np.ndarray, y: float) -> float:
    """sum_k (F(k) - 1{y <= k})^2 over k = 0..n - 1 for an integer y in [0, n]."""
    k = np.arange(len(cdf))
    return float(np.sum((cdf - (y <= k)) ** 2))


@pytest.mark.parametrize("n", [1, 7, 200, 10_000, 1_000_000])
def test_binomial_crps_against_the_sum_over_the_support(n: int) -> None:
    head = kleros.layers.IndependentBinomial()
    logits = torch.tensor([-12.0, -3.0, -0.2, 0.0, 1.5, 9.0], dtype=F64)
    p = 1 / (1 + np.exp(-logits.numpy()))
    rows = []
    for pk in p:
        mean, sd = n * pk, math.sqrt(n * pk * (1 - pk))
        for y in {0.0, float(n), round(mean), round(mean + 2 * sd), max(0, round(mean - 3 * sd))}:
            rows.append((pk, y))
    pk = np.array([r[0] for r in rows])
    y = torch.tensor([min(max(r[1], 0.0), n) for r in rows], dtype=F64)
    eta = torch.tensor(np.log(pk) - np.log1p(-pk), dtype=F64)
    got = head.crps({"logits": eta, "total_count": torch.full_like(y, n)}, y)
    k = np.arange(n)
    want = [_rps(stats.binom.cdf(k, n, pr), float(t)) for pr, t in zip(pk, y, strict=True)]
    sd = np.sqrt(n * pk * (1 - pk))
    np.testing.assert_allclose(got.numpy(), want, rtol=1e-8, atol=1e-12 * max(1.0, n))
    assert np.all(np.abs(got.numpy() - want) <= 1e-8 * np.maximum(want, 1e-3 * sd) + 1e-14)


def test_binomial_crps_far_from_the_mean_adds_the_distance() -> None:
    head = kleros.layers.IndependentBinomial()
    n = torch.full((3,), 1000.0, dtype=F64)
    eta = torch.zeros(3, dtype=F64)
    near = head.crps(
        {"logits": eta, "total_count": n}, torch.tensor([0.0, 1000.0, 500.0], dtype=F64)
    )
    far = head.crps(
        {"logits": eta, "total_count": n}, torch.tensor([-7.0, 1007.0, 500.0], dtype=F64)
    )
    torch.testing.assert_close(far - near, torch.tensor([7.0, 7.0, 0.0], dtype=F64))
    cdf = stats.binom.cdf(np.arange(1000), 1000, 0.5)
    np.testing.assert_allclose(near[0].item(), _rps(cdf, 0.0), rtol=1e-9)


def test_binomial_crps_with_no_trials_is_the_distance_to_zero() -> None:
    head = kleros.layers.IndependentBinomial()
    eta = torch.tensor([0.3, -2.0], requires_grad=True)
    score = head.crps({"logits": eta, "total_count": torch.zeros(2)}, torch.tensor([0.0, 2.0]))
    (grad,) = torch.autograd.grad(score.sum(), eta)
    torch.testing.assert_close(score, torch.tensor([0.0, 2.0]))
    assert torch.isfinite(grad).all()


def test_beta_binomial_crps_is_nan_beyond_the_table() -> None:
    head = kleros.layers.IndependentBetaBinomial(max_total_count=10)
    p = {
        "proportion": torch.full((2,), 0.3),
        "concentration": torch.full((2,), 4.0),
        "total_count": torch.tensor([10.0, 11.0]),
    }
    score = head.crps(p, torch.tensor([3.0, 3.0]))
    assert torch.isfinite(score[0]) and torch.isnan(score[1])


# ---------------------------------------------------------------- a mass at 0


@pytest.mark.parametrize(
    "name",
    [
        "IndependentHurdleGamma",
        "IndependentHurdleLogNormal",
        "IndependentZeroInflatedPoisson",
        "IndependentZeroInflatedNegativeBinomial",
    ],
)
@pytest.mark.parametrize("pi", [0.5, 0.999, 1 - 1e-5])
def test_score_at_zero_keeps_its_accuracy_as_the_mass_at_zero_grows(name: str, pi: float) -> None:
    """At y = 0 the score is (1 - pi)^2 CRPS_B(0): no cancellation of eps / (1 - pi)."""
    head = getattr(kleros.layers, name)()
    gate = math.log(pi) - math.log1p(-pi)
    values = {"gate_logits": gate, "loc": 0.3, "scale": 0.8, "concentration": 2.5, "rate": 4.0}
    p = {k: torch.full((3,), values[k]) for k in head.param_specs()}
    y = torch.tensor([0.0, 1.0, 3.0])
    got = head.crps(p, y).double()
    want = head.crps(_cast(p, F64), y.double())
    torch.testing.assert_close(got, want, rtol=1e-5, atol=0)


@pytest.mark.parametrize("df", [1.0, 0.8])
def test_skew_student_t_score_needs_df_above_one(df: float) -> None:
    head = kleros.layers.IndependentSkewStudentT(df=df)
    p = head(torch.zeros(2, head.input_size))
    with pytest.raises(ValueError, match="needs df > 1"):
        head.crps(p, torch.zeros(2))


def test_skew_student_t_without_asymmetry_is_the_student_t_score() -> None:
    p, y = _location_scale()
    want = kleros.layers.IndependentStudentT(df=3.0).crps(p, y)
    got = kleros.layers.IndependentSkewStudentT(df=3.0).crps(
        {**p, "asymmetry": torch.ones_like(y)}, y
    )
    torch.testing.assert_close(got, want, rtol=1e-12, atol=0)


def test_truncation_far_away_is_the_normal_score() -> None:
    p, y = _location_scale()
    want = kleros.layers.IndependentNormal().crps(p, y)
    head = kleros.layers.IndependentTruncatedNormal(low=-1e3, high=1e3)
    torch.testing.assert_close(head.crps(p, y), want, rtol=1e-10, atol=0)


def test_skew_student_t_gradient_stays_finite_where_the_argument_squared_overflows() -> None:
    head = kleros.layers.IndependentSkewStudentT(df=4.0)
    scale = torch.tensor([1e-6], requires_grad=True)
    asymmetry = torch.tensor([1e15], requires_grad=True)
    y = torch.tensor([-1e5], requires_grad=True)
    score = head.crps({"loc": torch.zeros(1), "scale": scale, "asymmetry": asymmetry}, y)
    grads = torch.autograd.grad(score.sum(), [scale, asymmetry, y])
    assert torch.isfinite(score).all() and all(torch.isfinite(g).all() for g in grads)
