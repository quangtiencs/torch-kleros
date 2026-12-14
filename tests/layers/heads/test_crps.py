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
from scipy import integrate, stats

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


def _mixture(row: Row):
    w = np.exp(row["logits"] - np.max(row["logits"]))
    w = w / w.sum()
    parts = stats.norm(row["loc"], row["scale"])
    return (
        lambda x: float((w * parts.cdf(x)).sum()),
        lambda x: float((w * parts.sf(x)).sum()),
        tuple(row["loc"]),
    )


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
    Case("IndependentHistogram", {"bounds": (-1.0, 2.5), "num_bins": 8}, _histogram(-1.0, 2.5)),
    Case("IndependentBernoulli", {}, _bernoulli, support=(0.0, 1.0)),
    Case("IndependentBernoulli", {"link": "probit"}, _bernoulli, support=(0.0, 1.0)),
    Case("IndependentBernoulli", {"link": "cloglog"}, _bernoulli, support=(0.0, 1.0)),
    Case("IndependentBernoulli", {"link": "cauchit"}, _bernoulli, support=(0.0, 1.0)),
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
    if "scale" not in p:
        # Bernoulli has unit range; histogram has bin width 3.5 / 8.
        val = 1.0 if p["logits"].ndim == 1 else 3.5 / 8
        return torch.full(p["logits"].shape[:1], val, dtype=F64)
    s = p["scale"].double()
    return s.amin(-1) if "logits" in p else s


def _cast(p: Params, dtype: torch.dtype) -> Params:
    return {k: v.to(dtype) for k, v in p.items()}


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
    assert have == {case.name for case in CASES} | {"IndependentSplineQuantile"}


@EVERY_HEAD
def test_crps_matches_the_integral_definition(case: Case) -> None:
    head, _, p, y = _draw(case, rows=16)
    crps = head.crps(p, y)
    assert crps.shape == y.shape and crps.dtype == F64
    for i in range(len(y)):
        row = {k: (v[i].item() if v[i].ndim == 0 else v[i].numpy()) for k, v in p.items()}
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
    assert got.dtype == F32 and torch.all(got >= 0)
    atol = 1e-5 * _scale(p32)
    assert torch.all((got.double() - want).abs() <= 1e-4 * want + atol)


@EVERY_HEAD
def test_crps_at_large_raw_values(case: Case) -> None:
    """Finite scores and gradients at raw values of scale 10, wherever float32 holds the score."""
    head, raw, _, _ = _draw(case, rows=4000, spread=10.0, dtype=F32, seed=4)
    raw = raw.requires_grad_()
    p = head(raw)
    with torch.no_grad():
        y = head.sample(p)
        reference = head.crps(_cast(p, F64), y.double())
        keep = torch.isfinite(reference) & (reference < REPRESENTABLE)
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
    """Relative spread 0.01: the published form is wrong by 2e-2 in float32."""
    head = kleros.layers.IndependentGamma()
    g = torch.Generator().manual_seed(2)
    p = {
        "concentration": (0.5 + torch.rand(4000, dtype=F64, generator=g)) * 1e4,
        "scale": torch.exp(torch.randn(4000, dtype=F64, generator=g)),
    }
    assert _relative(head, p, head.sample(p, generator=g)) < 1e-4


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
