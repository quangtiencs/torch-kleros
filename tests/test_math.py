"""Accuracy of the ONNX-safe special functions (design 0001, D7 and Q7), against scipy."""

import math

import mpmath
import numpy as np
import pytest
import torch
import torch.nn as nn
from scipy import special, stats

from kleros import _math

F32, F64 = torch.float32, torch.float64
LEVELS = np.concatenate([np.linspace(1e-4, 1 - 1e-4, 200), [1e-4, 1e-3, 0.01, 0.5, 0.99, 0.999]])


def _t(values, dtype) -> torch.Tensor:
    return torch.as_tensor(np.asarray(values, dtype=np.float64)).to(dtype)


# ---------------------------------------------------------------- gamma function


@pytest.mark.parametrize(("dtype", "rtol"), [(F64, 1e-13), (F32, 3e-6)])
def test_lgamma(dtype, rtol) -> None:
    # Relative to max(1, |lgamma|): absolute near the zeros at 1 and 2, where float32 has
    # its largest error (2.4e-6 near x = 3).
    x = np.concatenate([np.logspace(-3, 4, 500), np.linspace(0.3, 4, 371)])
    ref = np.array([math.lgamma(v) for v in x])
    got = _math.lgamma(_t(x, dtype)).double().numpy()
    assert np.max(np.abs(got - ref) / np.maximum(np.abs(ref), 1)) <= rtol


def test_stirling_remainder_and_phi_ratio() -> None:
    a = np.logspace(-2, 6, 300)
    mpmath.mp.dps = 40
    ref = [
        float(mpmath.loggamma(v) - ((v - 0.5) * mpmath.log(v) - v + mpmath.log(2 * mpmath.pi) / 2))
        for v in map(mpmath.mpf, a)
    ]
    got = _math.stirling_rem(_t(a, F64)).numpy()
    np.testing.assert_allclose(got, ref, rtol=1e-9, atol=1e-14)
    r = np.array([1e-30, 1e-3, 0.4, 0.5, 1 - 1e-9, 1.0, 1 + 1e-9, 3.0, 1e20])
    got = _math.phi_ratio(_t(r, F64), torch.ones(len(r), dtype=F64)).numpy()
    ref = np.array([float(mpmath.mpf(v) - 1 - mpmath.log(v)) for v in r])
    np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-300)


def test_phi_ratio_gradient_at_its_switch_points() -> None:
    """d/dnum (r - 1 - log r) = (1 - 1/r) / den on both sides of r = 0.5 and |r - 1| = 0.01."""
    r = torch.tensor([0.4, 0.5, 0.6, 0.99, 1.01, 2.0], dtype=F64, requires_grad=True)
    den = torch.full_like(r, 2.0)
    (grad,) = torch.autograd.grad(_math.phi_ratio(r * den, den).sum(), r)
    torch.testing.assert_close(grad, 1 - 1 / r.detach(), rtol=1e-12, atol=0)


def test_float32_stirling_remainder_below_the_switch() -> None:
    """Five shifts and the series at a + 5 (design 0024, Q4), against mpmath.

    The Lanczos form, which the series of the incomplete gamma and beta functions keep,
    loses 4.2e-6 on [1, 10) and 1.1e-6 below 1 in float32.
    """
    a = np.concatenate([np.logspace(-4, 0, 400), np.linspace(1, 10, 2000)[:-1], [10.0, 20.0]])
    mpmath.mp.dps = 40
    ref = np.array(
        [
            float(
                mpmath.loggamma(v) - ((v - 0.5) * mpmath.log(v) - v + mpmath.log(2 * mpmath.pi) / 2)
            )
            for v in map(mpmath.mpf, a)
        ]
    )
    got = _math.stirling_rem(_t(a, F32)).double().numpy()
    small = a < 1
    assert np.max(np.abs(got - ref)[small]) <= 8e-7
    assert np.max(np.abs(got - ref)[~small]) <= 5e-8
    kept = _math._stirling_rem_lanczos(_t(a, F32)).double().numpy()
    assert np.max(np.abs(kept - ref)[~small]) > 1e-6


# ---------------------------------------------------------------- normal distribution


def test_ndtr_relative_accuracy_in_the_lower_tail() -> None:
    z0 = np.linspace(-37, 8, 3001)
    for dtype, rel_tail, abs_all in ((F64, 2e-7, 1e-10), (F32, 6e-7, 2e-7)):
        zt = _t(z0, dtype)
        # Reference at the rounded input: rounding z alone changes Phi by z^2 ulp far out.
        z = zt.double().numpy()
        ref = special.ndtr(z)
        got = _math.ndtr(zt).double().numpy()
        tail = (z < -3) & (ref > 1e-30)  # float32 subnormals start at 1.2e-38
        assert np.max(np.abs(got[tail] - ref[tail]) / ref[tail]) <= rel_tail
        assert np.max(np.abs(got - ref)) <= abs_all


@pytest.mark.parametrize(("dtype", "atol"), [(F64, 1e-13), (F32, 2e-6)])
def test_ndtri(dtype, atol) -> None:
    p = np.array([1e-30, 1e-12, 1e-4, 0.01, 0.3, 0.5, 0.7, 0.99, 1 - 1e-4])
    p_upper = np.array([1 - 1e-30, 1 - 1e-12, 1 - 1e-4, 0.99, 0.7, 0.5, 0.3, 0.01, 1e-4])
    got = _math.ndtri(_t(p, dtype), _t(p_upper, dtype)).double().numpy()
    ref = np.where(p <= 0.5, special.ndtri(p), -special.ndtri(p_upper))
    np.testing.assert_allclose(got, ref, rtol=0, atol=atol)


# ---------------------------------------------------------------- incomplete gamma


GAMMA_SHAPES = [0.05, 0.1, 0.3, 1, 5, 30, 100, 299, 300, 1e3, 1e4, 1e5]


@pytest.mark.parametrize("dtype", [F64, F32])
def test_gammainc_at_quantiles(dtype) -> None:
    worst = 0.0
    for a in GAMMA_SHAPES:
        x = stats.gamma.ppf(LEVELS, a)
        x = x[x > 1e-30] if dtype == F32 else x  # float32 underflows below
        got = _math.gammainc(torch.full((len(x),), a, dtype=dtype), _t(x, dtype)).double().numpy()
        worst = max(worst, np.max(np.abs(got - special.gammainc(a, x))))
    assert worst <= 2e-5  # the series below a = 300 in float32; Temme's expansion above


@pytest.mark.parametrize("dtype", [F64, F32])
def test_gammainc_far_tails(dtype) -> None:
    """Brackets and count cdfs evaluate far beyond the quantile range (design Q7)."""
    x = np.logspace(-30, 7, 2001)
    for a in GAMMA_SHAPES:
        got = _math.gammainc(torch.full((len(x),), a, dtype=dtype), _t(x, dtype)).double().numpy()
        err = np.abs(got - special.gammainc(a, x))
        if dtype == F32:  # subtract the effect of rounding x to float32
            density = np.exp(special.xlogy(a, x) - x - special.gammaln(a))
            err = np.maximum(err - density * 1.2e-7, 0)
        assert np.all(np.isfinite(got)) and err.max() <= 2e-5, a


@pytest.mark.parametrize(("dtype", "rtol"), [(F64, 1e-14), (F32, 2e-6)])
@pytest.mark.parametrize(
    ("terms", "block"),
    [(1, 128), (128, 128), (129, 128), (255, 128), (511, 128), (255, 256), (511, 256)],
)
def test_series_blocks_match_the_full_sum(dtype, rtol, terms, block) -> None:
    """The block sums of design 0009 (D5) equal one cumulative sum, rounding aside."""
    g = torch.Generator().manual_seed(0)
    # Increments that grow, then decay: a peak inside the series, as in gammainc and betainc.
    start = 3 * torch.rand(50, 1, generator=g, dtype=F64)
    slope = 0.02 + 0.05 * torch.rand(50, 1, generator=g, dtype=F64)
    steps = (start - slope * torch.arange(terms, dtype=F64)).to(dtype)

    def log_step(n: torch.Tensor) -> torch.Tensor:
        return steps[:, n.long()]

    like = torch.zeros(50, dtype=dtype)
    log_sum, last = _math.log_sum_exp_series_blocks(like, log_step, terms, block)
    full = torch.cumsum(steps.double(), -1)
    torch.testing.assert_close(last.double(), full[:, -1], rtol=rtol, atol=0)
    torch.testing.assert_close(log_sum.double(), _math.log_sum_exp_series(full), rtol=rtol, atol=0)


@pytest.mark.parametrize("dtype", [F64, F32])
def test_newton_root_value_and_implicit_gradient(dtype) -> None:
    """Normal quantiles from the cdf: the root and its gradient in the location, scale, level."""
    loc = torch.tensor([-3.0, 0.0, 2.0, 50.0], dtype=dtype, requires_grad=True)
    scale = torch.tensor([0.1, 1.0, 3.0, 20.0], dtype=dtype, requires_grad=True)
    q = torch.tensor([1e-4, 0.3, 0.9, 1 - 1e-4], dtype=dtype, requires_grad=True)

    def cdf(x: torch.Tensor) -> torch.Tensor:
        return _math.ndtr((x - loc) / scale)

    def fn(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = (x - loc) / scale
        return cdf(x) - q, torch.exp(-0.5 * z * z) / (math.sqrt(2 * math.pi) * scale)

    lo, hi = (loc - 10 * scale).detach(), (loc + 10 * scale).detach()
    x = _math.newton_root(fn, cdf, lo, hi, q, (loc + 0 * q).detach(), 20)
    z = torch.tensor(special.ndtri(q.detach().double().numpy()), dtype=dtype)
    # float32: the cdf resolves q to an ulp, which moves x by 2e-6 relative at q = 1 - 1e-4.
    torch.testing.assert_close(x, loc + scale * z, rtol=1e-5 if dtype == F32 else 1e-12, atol=0)
    grads = torch.autograd.grad(x.sum(), (loc, scale, q))
    density = torch.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)
    tol = {"rtol": 1e-4 if dtype == F32 else 1e-10, "atol": 0.0}
    torch.testing.assert_close(grads[0], torch.ones_like(loc), **tol)
    torch.testing.assert_close(grads[1], z, **tol)
    torch.testing.assert_close(grads[2], scale.detach() / density, **tol)


@pytest.mark.parametrize("dtype", [F64, F32])
def test_halley_root_value_and_implicit_gradient(dtype) -> None:
    """As with Newton: normal quantiles, and their gradients in location, scale and level."""
    loc = torch.tensor([-3.0, 0.0, 2.0, 50.0], dtype=dtype, requires_grad=True)
    scale = torch.tensor([0.1, 1.0, 3.0, 20.0], dtype=dtype, requires_grad=True)
    q = torch.tensor([1e-4, 0.3, 0.9, 1 - 1e-4], dtype=dtype, requires_grad=True)

    def cdf(x: torch.Tensor) -> torch.Tensor:
        return _math.ndtr((x - loc) / scale)

    def fn(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = (x - loc) / scale
        density = torch.exp(-0.5 * z * z) / (math.sqrt(2 * math.pi) * scale)
        return cdf(x) - q, density, -z / scale * density

    lo, hi = (loc - 10 * scale).detach(), (loc + 10 * scale).detach()
    x = _math.halley_root(fn, cdf, lo, hi, q, (loc + 0 * q).detach(), 20)
    z = torch.tensor(special.ndtri(q.detach().double().numpy()), dtype=dtype)
    # float32: near q = 1 - 1e-4 the cdf is flat to an ulp of q over 2.4e-5 of x = 124.
    torch.testing.assert_close(x, loc + scale * z, rtol=3e-5 if dtype == F32 else 1e-12, atol=0)
    grads = torch.autograd.grad(x.sum(), (loc, scale, q))
    density = torch.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)
    # float32: that offset moves z by 1.5e-4 at z = 3.7, and the density by z * 1.5e-4.
    tol = {"rtol": 1e-3 if dtype == F32 else 1e-10, "atol": 0.0}
    torch.testing.assert_close(grads[0], torch.ones_like(loc), **tol)
    torch.testing.assert_close(grads[1], z, **tol)
    torch.testing.assert_close(grads[2], scale.detach() / density, **tol)


def test_halley_converges_cubically() -> None:
    """Three steps from 1 reach the root of x^3 - 2 to float64 precision; Newton needs five."""

    def fn(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return x**3 - 2, 3 * x**2, 6 * x

    one, lo, hi = (torch.tensor([v], dtype=F64) for v in (1.0, 0.0, 4.0))
    root = 2 ** (1 / 3)
    assert abs(_math.halley_bisect(fn, lo, hi, one, 3).item() - root) <= 1e-15
    newton = _math.newton_bisect(lambda x: fn(x)[:2], lo, hi, one, 4).item()
    assert abs(newton - root) > 1e-15


def test_halley_goes_to_an_unevaluated_end_of_the_bracket() -> None:
    """A root at the end is reached in one step, not by halving towards it."""

    def fn(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return x + 100, torch.ones_like(x), torch.zeros_like(x)  # root at -100, beyond lo

    lo, hi, x0 = (torch.tensor([v], dtype=F64) for v in (-50.0, 50.0, 10.0))
    assert _math.halley_bisect(fn, lo, hi, x0, 1).item() == -50.0
    assert _math.halley_bisect(fn, lo, hi, x0, 4).item() == -50.0


def test_newton_bisect_best_keeps_the_smallest_evaluated_residual() -> None:
    """With ``best``, a step into noise does not replace a point that was closer."""
    seen: list[torch.Tensor] = []

    def fn(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        seen.append(x.clone())
        # g is right at 1e-3 from the root; beyond it, a slope of 1e-12 throws the
        # step far away, as a rounding-noise tail does.
        g = torch.where(x.abs() < 1e-3, x * 1e-9, x - 0.5)
        return g, torch.full_like(x, 1e-12)

    lo, hi, x0 = (torch.tensor([v], dtype=F64) for v in (-1.0, 1.0, 1e-4))
    got = _math.newton_bisect(fn, lo, hi, x0, 4, best=True)
    assert len(seen) == 4  # steps count evaluations; the last step is not taken
    points = list(seen)
    residuals = torch.stack([fn(x)[0].abs() for x in points])
    assert got.item() == points[int(residuals.argmin())].item() == 1e-4


def test_newton_root_adds_nothing_without_gradients() -> None:
    """Serving and export: the root alone, no implicit-gradient term in the graph."""
    k = torch.tensor([2.0], requires_grad=True)
    with torch.no_grad():
        x = _math.newton_root(
            lambda t: (_math.ndtr(t - k) - 0.5, torch.ones_like(t)),
            lambda t: _math.ndtr(t - k),
            k - 9,
            k + 9,
            torch.tensor(0.5),
            k,
            30,
        )
    assert not x.requires_grad
    torch.testing.assert_close(x, k.detach())


def test_gammainc_edges() -> None:
    a = torch.tensor([0.5, 5.0, 500.0], dtype=F64)
    assert torch.all(_math.gammainc(a, torch.zeros(3, dtype=F64)) == 0)


@pytest.mark.parametrize(("dtype", "below", "above"), [(F64, 3e-16, 1e-15), (F32, 2e-7, 6e-7)])
def test_expm1_relative_accuracy(dtype, below, above) -> None:
    """The bounds of the docstring, on both sides of the switch at |x| = 0.1."""
    x = np.concatenate([-np.logspace(-30, 0.5, 4000), np.logspace(-30, 0.5, 4000)])
    x = x.astype(np.float32 if dtype == F32 else np.float64).astype(np.float64)
    ref = np.array([math.expm1(v) for v in x])
    rel = np.abs(_math.expm1(_t(x, dtype)).double().numpy() / ref - 1)
    small = np.abs(x) < 0.1
    assert rel[small].max() <= below and rel[~small].max() <= above


def test_expm1_float32_is_unchanged() -> None:
    """The float32 series stops at x**6 (design 0009, F1): its graphs keep their size."""
    t = _t(np.linspace(-0.099, 0.099, 999), F32)
    old = t * (1 + t / 2 * (1 + t / 3 * (1 + t / 4 * (1 + t / 5 * (1 + t / 6)))))
    assert torch.equal(_math.expm1(t), old)


def _gamma_pair_points(dtype) -> tuple[np.ndarray, np.ndarray]:
    """Shapes in [0.05, 299]: x at uniform levels, and x packed just above the split."""
    rng = np.random.default_rng(0)
    a = np.exp(rng.uniform(math.log(0.05), math.log(299.0), 20_000))
    x = special.gammaincinv(a, rng.uniform(1e-4, 1 - 1e-4, a.size))
    a2 = np.exp(rng.uniform(math.log(0.05), math.log(299.0), 20_000))
    x2 = a2 + np.sqrt(a2) + 1 + rng.uniform(0, 0.5, a2.size) * np.sqrt(a2)
    npdt = np.float32 if dtype == F32 else np.float64
    a, x = np.concatenate([a, a2]).astype(npdt), np.concatenate([x, x2]).astype(npdt)
    keep = x >= np.finfo(npdt).tiny  # normal floats, as documented
    return a[keep].astype(np.float64), x[keep].astype(np.float64)


@pytest.mark.parametrize(("dtype", "tol"), [(F64, 1e-11), (F32, 5e-5)])
def test_log_gammainc_pair(dtype, tol) -> None:
    """Both logs, also where the continued fraction starts (design 0009, F1)."""
    a, x = _gamma_pair_points(dtype)
    log_p, log_q = (v.double().numpy() for v in _math.log_gammainc_pair(_t(a, dtype), _t(x, dtype)))
    assert np.max(np.abs(log_p - np.log(special.gammainc(a, x)))) <= tol
    assert np.max(np.abs(log_q - np.log(special.gammaincc(a, x)))) <= tol


# ---------------------------------------------------------------- incomplete beta


BETA_SHAPES = [0.1, 0.5, 2, 5, 30, 100, 300, 1000, 3000, 1e4, 1e5, 1e6]


def _beta_grid(a: float, b: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x, y = stats.beta.ppf(LEVELS, a, b), stats.beta.isf(LEVELS, b, a)  # y = 1 - x exactly
    ref = np.where(x > 0.5, 1 - special.betainc(b, a, y), special.betainc(a, b, x))
    return x, y, ref


def _betainc(a, b, x, y, dtype) -> np.ndarray:
    full = lambda v: torch.full((len(x),), float(v), dtype=dtype)  # noqa: E731 - test helper
    return _math.betainc(full(a), full(b), _t(x, dtype), _t(y, dtype)).double().numpy()


def test_betainc_float64_everywhere() -> None:
    worst = max(
        np.max(np.abs(_betainc(a, b, *_beta_grid(a, b)[:2], F64) - _beta_grid(a, b)[2]))
        for a in BETA_SHAPES
        for b in BETA_SHAPES
    )
    assert worst <= 2e-6


def test_betainc_float32_everywhere() -> None:
    for a in BETA_SHAPES:
        for b in BETA_SHAPES:
            x, y, ref = _beta_grid(a, b)
            keep = (x > 1e-30) & (y > 1e-30)
            err = np.max(np.abs(_betainc(a, b, x[keep], y[keep], F32) - ref[keep]))
            # Above 1e5 on both sides the float32 resolution of y is the floor.
            assert err <= (3e-5 if min(a, b) < 1e5 else 1e-4), (a, b, err)


def test_betainc_skewed_cases_of_the_proposal() -> None:
    """(2, 1000) and (5, 1e5) failed with the Numerical Recipes swap rule (design Q7)."""
    for a, b in ((2, 1000), (5, 1e5), (0.5, 1e6), (1e4, 1e4)):
        x, y, ref = _beta_grid(a, b)
        assert np.max(np.abs(_betainc(a, b, x, y, F32) - ref)) <= 3e-5


@pytest.mark.parametrize("dtype", [F64, F32])
def test_betainc_whole_interval(dtype) -> None:
    logit = np.linspace(-69, 69, 1501)
    x, y = 1 / (1 + np.exp(-logit)), 1 / (1 + np.exp(logit))
    for a in BETA_SHAPES[::2]:
        for b in BETA_SHAPES[1::2]:
            ref = np.where(x > 0.5, 1 - special.betainc(b, a, y), special.betainc(a, b, x))
            got = _betainc(a, b, x, y, dtype)
            err = np.abs(got - ref)
            if dtype == F32:
                pdf = np.exp(
                    special.xlogy(a - 1, x) + special.xlog1py(b - 1, -x) - special.betaln(a, b)
                )
                err = np.maximum(err - np.nan_to_num(pdf) * np.minimum(x, y) * 1.2e-7, 0)
            assert np.all(np.isfinite(got)) and err.max() <= (1e-4 if dtype == F32 else 4e-6)


def _betainc_errors(a, b, x, dtype) -> np.ndarray:
    """Errors against scipy of a random sample, ``y = 1 - x`` rounded once in the dtype."""
    xt = _t(x, dtype)
    yt = 1 - xt if dtype == F64 else _t(1 - x, dtype)
    got = _math.betainc(_t(a, dtype), _t(b, dtype), xt, yt).double().numpy()
    ad, bd, xd, yd = (_t(v, dtype).double().numpy() for v in (a, b, x, 1 - x))
    ref = np.where(xd > 0.5, 1 - special.betainc(bd, ad, yd), special.betainc(ad, bd, xd))
    return np.abs(got - ref)


@pytest.mark.parametrize(("dtype", "atol"), [(F64, 1e-12), (F32, 5e-6)])
def test_betainc_continued_fraction_up_to_the_float32_switch(dtype, atol) -> None:
    # Measured (design 0039): 3.6e-13 and 1.7e-6. With the 512 terms of the series before
    # it, 6e-6 and 1e-4: near h = 1000 the terms still mattered after 512.
    rng = np.random.default_rng(0)
    a, b = rng.uniform(5, 2100, 40000), rng.uniform(5, 2100, 40000)
    keep = a * b / (a + b) <= 1000
    a, b = a[keep], b[keep]
    sd = np.sqrt(a * b / ((a + b) ** 2 * (a + b + 1)))
    x = np.clip(a / (a + b) + rng.uniform(-9, 9, a.size) * sd, 1e-12, 1 - 1e-12)
    assert _betainc_errors(a, b, x, dtype).max() <= atol
    point = _betainc_errors(np.array([2048.4]), np.array([1767.6]), np.array([0.507735]), F64)
    assert point[0] <= 1e-15


@pytest.mark.parametrize(("dtype", "low", "atol"), [(F64, 3e4, 3e-7), (F32, 1000.0, 3e-5)])
def test_betainc_paulson_just_above_the_switch(dtype, low, atol) -> None:
    # Measured (design 0039): 1.6e-7 and 1.2e-5.
    rng = np.random.default_rng(1)
    a = np.exp(rng.uniform(np.log(low), np.log(100 * low), 40000))
    b = np.exp(rng.uniform(np.log(low), np.log(3000 * low), 40000))
    keep = a * b / (a + b) > _math.BETAINC_SWITCHES[dtype]
    a, b = a[keep], b[keep]
    sd = np.sqrt(a * b / ((a + b) ** 2 * (a + b + 1)))
    x = np.clip(a / (a + b) + rng.uniform(-9, 9, a.size) * sd, 1e-300, 1 - 1e-16)
    assert _betainc_errors(a, b, x, dtype).max() <= atol


@pytest.mark.parametrize(("a", "b"), [(1173.0, 65.0), (100.0, 5.0), (30.0, 2.0)])
def test_betainc_keeps_the_lower_tail_beyond_one_half_relative(a, b) -> None:
    """Above ``x = 1/2`` the lower tail of a skewed beta comes from the continued fraction.

    The series before design 0039 took it as ``1 - I_{1-x}(b, a)``, which rounds to 0 in
    float32 below a level of about 1e-7: its quantiles there were the bisection of
    ``log 0``, and 10 in 2 million samples of Beta(1173, 65) landed more than 3 standard
    deviations off. Measured: at most 5.7e-6 relative.
    """
    x = special.betaincinv(a, b, np.geomspace(1e-7, 1e-2, 60)).astype(np.float32)
    x = x.astype(np.float64)
    ref = special.betainc(a, b, x)
    full = lambda v: _t(np.full(x.size, v), F32)  # noqa: E731 - test helper
    got = _math.betainc(full(a), full(b), _t(x, F32), _t(1 - x, F32)).double().numpy()
    assert np.max(np.abs(got - ref) / ref) <= 3e-5


@pytest.mark.parametrize("dtype", [F64, F32])
def test_betainc_series_only_is_the_series_of_betainc(dtype) -> None:
    """Where ``min(a, b) < 1`` and ``bgrat`` does not apply, the same bits as the series."""
    rng = np.random.default_rng(3)
    a = _t(np.exp(rng.uniform(np.log(1e-3), np.log(1e6), 2000)), dtype)
    b = _t(np.exp(rng.uniform(np.log(1e-3), 0, 2000)), dtype)
    x = _t(special.expit(rng.uniform(-30, 30, 2000)), dtype)
    for p, q in ((a, b), (b, a)):
        full = _math.betainc(p, q, x, 1 - x)
        series = _math.betainc(p, q, x, 1 - x, series_only=True)
        grat = (q < 1) & (p >= _math.BETAINC_BGRAT_MIN[dtype]) & (1 - x < 0.5)
        assert torch.equal(full[~grat], series[~grat])
        assert grat.any() == (p is a)


@pytest.mark.parametrize("dtype", [F64, F32])
def test_betainc_shapes_at_least_one_leave_the_result_unchanged(dtype) -> None:
    """Where the shapes hold, the flags of design 0042 give the bits of the full function.

    Value and gradient, over the continued fraction, Paulson's approximation and, for
    ``b_at_least_one`` alone, the series where ``a < 1``; with the ends ``x = 0`` and 1.
    """
    rng = np.random.default_rng(4)
    n = 4000
    a = np.exp(rng.uniform(0, np.log(1e7), n))
    a_any = np.exp(rng.uniform(np.log(1e-3), np.log(1e7), n))
    b = np.exp(rng.uniform(0, np.log(1e7), n))
    a[:100], b[100:200] = 1.0, 1.0
    x = special.expit(rng.uniform(-30, 30, n))
    x[:50], x[50:100] = 0.0, 1.0
    for p, flags in (
        (a, {"a_at_least_one": True, "b_at_least_one": True}),
        (a_any, {"b_at_least_one": True}),
    ):
        results = []
        for kw in ({}, flags):
            args = [_t(v, dtype).requires_grad_() for v in (p, b, x)]
            value = _math.betainc(args[0], args[1], args[2], 1 - args[2], **kw)
            results.append((value, *torch.autograd.grad(value.sum(), args)))
        for full, pruned in zip(*results, strict=True):
            assert torch.equal(full, pruned)


def test_betainc_shapes_at_least_one_build_neither_bgrat_nor_the_series(monkeypatch) -> None:
    """``b_at_least_one`` builds no ``bgrat``; with ``a_at_least_one`` no series either."""
    # betainc looks these names up in the module that defines it.
    from kleros._math import beta as beta_math

    def fail(*args, **kwargs):
        raise AssertionError("built a method that these shapes never select")

    a, b, x = torch.full((4,), 2.0), torch.full((4,), 3.0), torch.full((4,), 0.7)
    monkeypatch.setattr(beta_math, "_bgrat_log", fail)
    monkeypatch.setattr(beta_math, "_bgrat_coefficients", fail)
    _math.betainc(a, b, x, 1 - x, b_at_least_one=True)
    monkeypatch.setattr(beta_math, "log_sum_exp_series_blocks", fail)
    _math.betainc(a, b, x, 1 - x, a_at_least_one=True, b_at_least_one=True)
    with pytest.raises(AssertionError, match="never select"):
        _math.betainc(a, b, x, 1 - x, b_at_least_one=True)


@pytest.mark.parametrize(("dtype", "rtol", "atol"), [(F64, 2e-14, 5e-15), (F32, 1e-6, 5e-7)])
def test_lgamma1p_of_bgrat_up_to_one(dtype, rtol, atol) -> None:
    """``lgamma(1 + b)`` from the series of ``lgamma(2 + b)``: relative up to 1/2, then
    absolute up to 1 (design 0042)."""
    rng = np.random.default_rng(5)
    b = np.concatenate([np.exp(rng.uniform(np.log(1e-35), 0, 500)), [0.5, 0.75, 1.0]])
    b = _t(b, dtype).double().numpy()
    with mpmath.workdps(80):  # 1 + b keeps the digits of b down to 1e-35
        ref = np.array([float(mpmath.loggamma(1 + mpmath.mpf(v))) for v in b])
    err = np.abs(_math._lgamma1p(_t(b, dtype)).double().numpy() - ref)
    low = b <= 0.5
    assert np.max(err[low] / np.abs(ref[low])) <= rtol
    assert np.max(err[~low]) <= atol


@pytest.mark.parametrize(("dtype", "low", "rtol"), [(F64, 8.0, 1e-12), (F32, 3.0, 5e-5)])
def test_betainc_lower_tail_beyond_one_half_where_b_is_below_one(dtype, low, rtol) -> None:
    """TOMS 708's ``bgrat`` keeps ``I_x(a, b)`` relative for ``b < 1`` at ``x > 1/2``.

    The series took it as ``1 - I_{1-x}(b, a)``: 0 or noise in float32 below a level of
    about 1e-7 (Beta(10, 0.001) put 11 in 2 million float32 samples more than 3 standard
    deviations off). Measured: 3.4e-13 and 1.2e-5, ``b`` down to 1e-30. Below the least
    ``a`` of ``bgrat`` (3 in float32, 8 in float64) the series remains.
    """
    rng = np.random.default_rng(6)
    a = np.exp(rng.uniform(np.log(low), np.log(1e5), 20000))
    b = np.exp(rng.uniform(np.log(1e-30), 0, 20000))
    y = np.exp(rng.uniform(np.log(1e-12), np.log(0.5), 20000))
    a, b, y = (_t(v, dtype).double().numpy() for v in (a, b, y))
    x = 1 - y if dtype == F64 else _t(1 - y, dtype).double().numpy()
    ref = special.betaincc(b, a, y)
    keep = (ref < 0.5) & (ref > (1e-290 if dtype == F64 else 1e-30))
    got = _math.betainc(_t(a, dtype), _t(b, dtype), _t(x, dtype), _t(y, dtype))
    assert np.max(np.abs(got.double().numpy()[keep] / ref[keep] - 1)) <= rtol


def test_betainc_float64_below_the_least_a_of_bgrat_is_one_minus_i() -> None:
    """For ``b < 1 <= a < 8`` beyond ``x = 1/2`` float64 keeps the series' ``1 - I``.

    Absolute error 2.1e-14, so a result ``I`` is relative to about ``2e-14 / I``: a lower
    tail below the rounding of ``1 - I`` (``b`` below about 1e-12) is lost.
    """
    rng = np.random.default_rng(6)
    a = np.exp(rng.uniform(0, np.log(8), 20000))
    b = np.exp(rng.uniform(np.log(1e-30), 0, 20000))
    y = np.exp(rng.uniform(np.log(1e-12), np.log(0.5), 20000))
    ref = special.betaincc(b, a, y)
    keep = ref < 0.5
    got = _math.betainc(_t(a, F64), _t(b, F64), _t(1 - y, F64), _t(y, F64)).numpy()
    assert np.max(np.abs(got[keep] - ref[keep])) <= 5e-14


@pytest.mark.parametrize(("dtype", "rtol"), [(F64, 1e-12), (F32, 3e-5)])
def test_betainc_relative_where_a_shape_is_below_one(dtype, rtol) -> None:
    """Below 1/2 the result is relative wherever a shape is below 1, down to 1e-30.

    Against mpmath (from ``y`` beyond 1/2, as ``betainc`` reads it), shapes from 1e-30 to
    1e5, except beyond ``x = 1/2`` with ``b < 1`` below the least ``a`` of ``bgrat``.
    Measured on 3000 points: 2.0e-13 in float64 and 1.3e-5 in float32.
    """
    rng = np.random.default_rng(7)
    n = 400
    a = np.exp(rng.uniform(np.log(1e-30), np.log(1e5), n))
    b = np.exp(rng.uniform(np.log(1e-30), np.log(1e5), n))
    both = np.minimum(a, b) >= 1
    b[both] = np.exp(rng.uniform(np.log(1e-30), 0, both.sum()))
    t = _t(rng.uniform(-40, 40, n), dtype)
    x, y = torch.sigmoid(t), torch.sigmoid(-t)
    a, b = (_t(v, dtype).double().numpy() for v in (a, b))
    xd, yd = x.double().numpy(), y.double().numpy()
    one_minus = (b < 1) & (a < _math.BETAINC_BGRAT_MIN[dtype]) & (xd > 0.5)
    keep = ~one_minus & (np.minimum(xd, yd) >= torch.finfo(dtype).tiny)

    def ref_of(p: float, q: float, u: float, v: float) -> float:
        with mpmath.workdps(40 + int(-np.log10(min(u, v)))):
            w = mpmath.mpf(u) if u <= 0.5 else 1 - mpmath.mpf(v)
            try:
                return float(mpmath.betainc(mpmath.mpf(p), mpmath.mpf(q), 0, w, regularized=True))
            except ValueError:  # mpmath does not converge at a few extreme points
                return math.nan

    rows = zip(a, b, xd, yd, keep, strict=True)
    ref = np.array([ref_of(*v) if k else math.nan for *v, k in rows])
    keep &= np.isfinite(ref) & (ref < 0.5) & (ref > (1e-290 if dtype == F64 else 1e-30))
    got = _math.betainc(_t(a, dtype), _t(b, dtype), x, y).double().numpy()
    assert keep.sum() > 80
    assert np.max(np.abs(got[keep] / ref[keep] - 1)) <= rtol


@pytest.mark.parametrize(("dtype", "rtol", "atol"), [(F64, 1e-10, 1e-11), (F32, 1e-4, 2e-3)])
def test_betainc_gradients_follow_the_value(dtype, rtol, atol) -> None:
    """Autograd's ``dI/da``, ``dI/db`` and ``dI/dx`` against mpmath (design 0043).

    Relative where ``I <= 1/2``, relative to ``max(1, |gradient|)`` above, over the series,
    the continued fraction and ``bgrat``, in both tails; the float32 ``1 - I`` region is
    left out, as for the value. Measured on design 0043's grid: 3e-12 and 7e-6 relative,
    5e-13 and 8e-4 above.
    """
    rng = np.random.default_rng(8)
    n = 30
    lu = lambda lo, hi: np.exp(rng.uniform(np.log(lo), np.log(hi), n))  # noqa: E731 - test helper
    small, other = lu(1e-3, 1.0), lu(1e-3, 1e2)
    a = np.concatenate([small, other, lu(1, 1e2), lu(8, 1e3)])
    b = np.concatenate([other, small, lu(1, 1e2), lu(1e-3, 0.99)])
    level = np.concatenate([lu(1e-8, 0.5) for _ in range(4)])
    upper = np.concatenate([rng.random(3 * n) < 0.5, np.zeros(n, dtype=bool)])
    x = special.betaincinv(a, b, level)
    y = np.where(upper, special.betaincinv(b, a, level), 1 - x)
    x = np.where(upper, 1 - y, x)
    a, b, x, y = (_t(v, dtype).double().numpy() for v in (a, b, x, y))
    ok = np.minimum(x, y) >= 1e3 * torch.finfo(dtype).tiny
    a, b, x, y = a[ok], b[ok], x[ok], y[ok]
    xr, yr = np.where(x <= 0.5, x, 1 - y), np.where(x <= 0.5, 1 - x, y)

    def value(p, q, u, v):
        return mpmath.betainc(p, q, 0, u if u <= 0.5 else 1 - v, regularized=True)

    def ref_of(p: float, q: float, u: float, v: float) -> tuple[float, ...]:
        with mpmath.workdps(30 + int(-np.log10(min(u, v)))):
            p, q, u, v = (mpmath.mpf(w) for w in (p, q, u, v))
            log_dx = (
                (p - 1) * mpmath.log(u) + (q - 1) * mpmath.log(v) - mpmath.log(mpmath.beta(p, q))
            )
            return (
                float(value(p, q, u, v)),
                float(mpmath.diff(lambda t: value(t, q, u, v), p)),
                float(mpmath.diff(lambda t: value(p, t, u, v), q)),
                float(mpmath.exp(log_dx)),
            )

    ref = np.array([ref_of(*t) for t in zip(a, b, xr, yr, strict=True)])
    leaves = [_t(v, dtype).requires_grad_() for v in (a, b, x, y)]
    got = torch.autograd.grad(_math.betainc(*leaves).sum(), leaves)
    ga, gb, gx, gy = (g.double().numpy() for g in got)
    keep = ~((b < 1) & (a < _math.BETAINC_BGRAT_MIN[dtype]) & (x > 0.5))
    low = keep & (ref[:, 0] <= 0.5)
    for g, r in ((ga, ref[:, 1]), (gb, ref[:, 2]), (gx - gy, ref[:, 3])):
        assert np.isfinite(g).all()
        assert np.max(np.abs(g[low] - r[low]) / np.abs(r[low])) <= rtol
        high = keep & ~low
        assert np.max(np.abs(g[high] - r[high]) / np.maximum(1, np.abs(r[high]))) <= atol


def test_betainc_gradients_stay_finite_under_a_large_incoming_gradient() -> None:
    """The float32 gradient of the continued fraction at ``b`` up to 1e14, times 1e14.

    Its coefficient ``k_n`` grows as ``b^2``; the CRPS of a negative binomial head of mean
    ``mu`` passes ``2 mu`` to ``betainc``, and ``k_n`` met it before ``x`` did (``inf`` and
    NaN in the gradient of ``CRPSLoss`` at a mean of 1e14). Against float64.
    """
    b = torch.tensor([1e8, 1e11, 1e14], dtype=F64).repeat_interleave(3)
    x = torch.tensor([0.05, 0.2, 2.0], dtype=F64).repeat(3) / b
    a = torch.full_like(b, 1.4)
    grads = []
    for dtype in (F32, F64):
        leaves = [v.to(dtype).requires_grad_() for v in (a, x, 1 - x)]
        value = _math.betainc(leaves[0], b.to(dtype), leaves[1], leaves[2])
        ga, gx, gy = torch.autograd.grad((1e14 * value).sum(), leaves)
        grads.append(torch.stack([ga, gx - gy]).double())
    got, ref = grads
    assert torch.isfinite(got).all()
    torch.testing.assert_close(got, ref, rtol=1e-4, atol=0.0)


def test_betainc_open_point_of_design_0023() -> None:
    """A lower tail of 1e-100 beyond ``x = 1/2``, from the continued fraction.

    The series before design 0039 took it as ``1 - I_{1-x}(b, a)`` and returned 0.
    """
    a, b, x = (_t(np.array([v]), F64) for v in (10100.0, 101.0, 0.95332))
    got = _math.betainc(a, b, x, 1 - x).item()
    assert got == pytest.approx(special.betainc(10100.0, 101.0, 0.95332), rel=1e-9)


@pytest.mark.parametrize(("dtype", "atol"), [(F64, 1e-10), (F32, 3.1e-5)])
def test_gammainc_series_far_in_the_upper_tail(dtype, atol) -> None:
    # The 256 terms run out about 10 standard deviations up: the old guard left 3.6e-7
    # at (221, 376.5), where only the last term was compared with 1e-7.
    a = np.repeat(np.geomspace(0.05, 299.9, 60), 80)
    x = np.maximum(a + np.tile(np.linspace(-6, 60, 80), 60) * np.sqrt(a), 1e-30)
    got = _math.gammainc(_t(a, dtype), _t(x, dtype)).double().numpy()
    ref = special.gammainc(_t(a, dtype).double().numpy(), _t(x, dtype).double().numpy())
    assert np.abs(got - ref).max() <= atol


def test_log_beta_prefactor_is_centred() -> None:
    a, b = torch.tensor([3e4], dtype=F32), torch.tensor([2e4], dtype=F32)
    x = torch.tensor([0.6], dtype=F32)
    got = _math.log_beta_prefactor(a, b, x, 1 - x).item()
    ref = float(3e4 * math.log(0.6) + 2e4 * math.log(0.4) - (special.betaln(3e4, 2e4)))
    assert abs(got - ref) < 1e-3  # the naive float32 form is off by about 1


# ---------------------------------------------------------------- Weibull and Student's t


@pytest.mark.parametrize(("dtype", "rtol"), [(F64, 1e-9), (F32, 7e-6)])
def test_weibull_moments(dtype, rtol) -> None:
    # float32 loses most near k = 0.1 (5e-6) and for large k (the sd, 6.4e-6).
    k = np.concatenate([[3.9, 4.0], np.geomspace(0.1, 1e6, 200)])
    mean, sd = _math.weibull_moments(_t(k, dtype))
    mpmath.mp.dps = 40
    ref_mean = [float(mpmath.gamma(1 + 1 / mpmath.mpf(v))) for v in k]
    ref_sd = [
        float(
            mpmath.sqrt(
                mpmath.gamma(1 + 2 / mpmath.mpf(v)) - mpmath.gamma(1 + 1 / mpmath.mpf(v)) ** 2
            )
        )
        for v in k
    ]
    np.testing.assert_allclose(mean.double().numpy(), ref_mean, rtol=rtol)
    np.testing.assert_allclose(sd.double().numpy(), ref_sd, rtol=rtol)


def _student_t_ppf_mpmath(q: float, df: float, start: float) -> float:
    """The exact quantile of the float ``q``: Newton on ``log F`` from ``start``, 60 digits."""
    mpmath.mp.dps = 60
    if q > 0.5:
        return -_student_t_ppf_mpmath(1 - q, df, -start)
    nu, half = mpmath.mpf(df), mpmath.mpf(1) / 2
    log_c = mpmath.loggamma((nu + 1) / 2) - mpmath.loggamma(nu / 2) - mpmath.log(nu * mpmath.pi) / 2
    t, log_q = mpmath.mpf(start), mpmath.log(q)
    for _ in range(100):
        f = mpmath.betainc(nu / 2, half, 0, nu / (nu + t * t), regularized=True) / 2
        density = mpmath.exp(log_c - (nu + 1) / 2 * mpmath.log1p(t * t / nu))
        step = (mpmath.log(f) - log_q) * f / density
        t = t - step if t - step < 0 else t / 2
        if abs(step) < abs(t) * mpmath.mpf(10) ** -30:
            break
    return float(t)


@pytest.mark.parametrize("df", [0.3, 0.5, 1, 2, 3, 4, 10, 30, 100, 1e3, 1e4, 1e6])
def test_student_t_ppf(df) -> None:
    for q in (1e-4, 1e-3, 0.025, 0.1, 0.5, 0.9, 0.975, 0.999, 1 - 1e-4):
        ref = stats.t.ppf(q, df)
        got = _math.student_t_ppf(q, df)
        assert abs(got - ref) <= 1e-10 * max(abs(ref), 1e-300) or (ref == 0 and abs(got) < 1e-12)


@pytest.mark.parametrize("df", [0.3, 1, 3, 30, 300, 1e3, 1e4, 1e6])
def test_student_t_ppf_far_tails_and_median(df) -> None:
    # The symmetric series of betainc cancels below 1e-10 for large df (-31.6 instead of
    # -7.12 at df = 1e3, q = 1e-12), and log F next to the median loses 1/2 - q.
    levels = (1e-300, 1e-100, 1e-30, 1e-12, 1e-10, 0.3, 0.5 - 1e-10, 0.5 + 1e-10)
    for q in (*levels, 1 - 1e-8, 1 - 1e-14, 1 - 2**-53):
        got = _math.student_t_ppf(q, df)
        if abs(got) > 1e140:  # beyond the bracket for heavy tails
            continue
        ref = _student_t_ppf_mpmath(q, df, got)
        assert abs(got - ref) <= 1e-12 * abs(ref), (df, q, got, ref)


# ---------------------------------------------------------------- export


# ---------------------------------------------------------------- von Mises

KAPPAS = [1e-3, 0.1, 1, 5, 20, 49.9, 50, 60, 100, 1e3, 1e4, 1e5]


@pytest.mark.parametrize(("dtype", "atol"), [(F64, 1e-12), (F32, 5e-7)])
@pytest.mark.parametrize("kappa", [k for k in KAPPAS if k < _math.VONMISES_SWITCH])
def test_vonmises_cdf_series(dtype, atol, kappa) -> None:
    d = np.linspace(-math.pi, math.pi, 801)
    got = _math.vonmises_cdf_at(_t(np.full(d.size, kappa), dtype))(_t(d, dtype))
    np.testing.assert_allclose(got.double().numpy(), stats.vonmises.cdf(d, kappa), atol=atol)


@pytest.mark.parametrize("dtype", [F64, F32])
@pytest.mark.parametrize("kappa", [k for k in KAPPAS if k >= _math.VONMISES_SWITCH])
def test_vonmises_cdf_normal_approximation(dtype, kappa) -> None:
    # Exact reference by quadrature: scipy itself uses the same approximation here.
    mpmath.mp.dps = 30
    norm = 2 * mpmath.pi * mpmath.besseli(0, kappa) * mpmath.exp(-kappa)
    d = np.linspace(-6, 6, 41) / math.sqrt(kappa)
    exact = [
        float(0.5 + mpmath.quad(lambda t: mpmath.exp(kappa * (mpmath.cos(t) - 1)), [0, x]) / norm)
        for x in d
    ]
    got = _math.vonmises_cdf_at(_t(np.full(d.size, kappa), dtype))(_t(d, dtype))
    np.testing.assert_allclose(got.double().numpy(), exact, atol=3.5e-6)


@pytest.mark.parametrize(("dtype", "rtol"), [(F64, 1e-8), (F32, 5e-6)])
def test_log_bessel_ratio(dtype, rtol) -> None:
    k = np.array(KAPPAS)
    want = np.log(special.i1e(k) / special.i0e(k))
    np.testing.assert_allclose(
        _math.log_bessel_ratio(_t(k, dtype)).double().numpy(), want, rtol=rtol
    )


# Orders nu = E/2 - 1 of the von Mises-Fisher heads, and concentrations across both branches.
BESSEL_ORDERS = (0.0, 0.5, 1.0, 4.0, 11.5, 63.5, 383.0, 511.5)
BESSEL_KAPPAS = (1e-6, 1e-3, 0.1, 1.0, 5.0, 14.9, 15.1, 30.0, 100.0, 1e3, 1e4, 1e5, 1e6)


def _bessel_reference(nu: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``log I_nu(k) - nu log k - k``, ``1 - A`` and ``Var(t) = 1 - A^2 - (2 nu + 1) A / k``."""
    mpmath.mp.dps = 50
    g, gap, var = [], [], []
    for k in map(mpmath.mpf, BESSEL_KAPPAS):
        i0, i1 = mpmath.besseli(nu, k), mpmath.besseli(nu + 1, k)
        a = i1 / i0
        g.append(float(mpmath.log(i0) - nu * mpmath.log(k) - k))
        gap.append(float(1 - a))
        var.append(float(1 - a * a - (2 * nu + 1) * a / k))
    return np.array(g), np.array(gap), np.array(var)


@pytest.mark.parametrize(("dtype", "rtol"), [(F64, 1e-9), (F32, 3.5e-7)])
@pytest.mark.parametrize("nu", BESSEL_ORDERS)
def test_log_bessel_iv_scaled(dtype, rtol, nu) -> None:
    """Relative to max(1, |g|): every order and concentration, float32 included (P1)."""
    want, _, _ = _bessel_reference(nu)
    got = _math.log_bessel_iv_scaled(nu, _t(np.array(BESSEL_KAPPAS), dtype)).double().numpy()
    err = np.abs(got - want) / np.maximum(1, np.abs(want))
    assert err.max() <= rtol, (err.max(), BESSEL_KAPPAS[int(err.argmax())])
    zero = _math.log_bessel_iv_scaled(nu, torch.zeros(1, dtype=dtype))  # the uniform limit
    assert float(zero) == pytest.approx(-nu * math.log(2) - math.lgamma(nu + 1), rel=1e-6)
    huge = _math.log_bessel_iv_scaled(nu, torch.tensor([5e34], dtype=dtype))  # exp(80)
    assert torch.isfinite(huge).all()


@pytest.mark.parametrize(("dtype", "rtol_gap", "rtol_var"), [(F64, 5e-7, 5e-7), (F32, 2e-5, 5e-5)])
@pytest.mark.parametrize("nu", BESSEL_ORDERS)
def test_bessel_ratio_moments(dtype, rtol_gap, rtol_var, nu) -> None:
    """``1 - A`` and ``Var(t)`` keep their relative accuracy where the textbook form fails (P3)."""
    _, gap, var = _bessel_reference(nu)
    log_a, got_var = _math.bessel_ratio_moments(nu, _t(np.array(BESSEL_KAPPAS), dtype))
    got_gap = -torch.expm1(log_a.double()).numpy()
    np.testing.assert_allclose(got_gap, gap, rtol=rtol_gap)
    np.testing.assert_allclose(got_var.double().numpy(), var, rtol=rtol_var)


@pytest.mark.parametrize("dtype", [F64, F32])
def test_log1p(dtype) -> None:
    x = np.concatenate([-np.logspace(-12, -0.01, 100), [0.0], np.logspace(-12, 3, 100)])
    got = _math.log1p(_t(x, dtype)).double().numpy()
    want = np.log1p(_t(x, dtype).double().numpy())
    np.testing.assert_allclose(got, want, rtol=4 * torch.finfo(dtype).eps)


def test_wrap_angle() -> None:
    x = torch.tensor([-math.pi, math.pi, 3 * math.pi, -7.0, 0.5], dtype=F64)
    got = _math.wrap_angle(x)
    assert torch.all((got >= -math.pi) & (got < math.pi))
    torch.testing.assert_close(torch.cos(got), torch.cos(x))


class _Functions(nn.Module):
    def forward(self, a: torch.Tensor, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        b = a * 0.5 + 0.7
        return (
            _math.gammainc(a, x),
            _math.betainc(a, b, x / (1 + x), 1 / (1 + x)),
            _math.ndtr(x - 6),
            _math.ndtri(x / (2 + 2 * x), (2 + x) / (2 + 2 * x)),
            _math.lgamma(a),
            *_math.weibull_moments(a),
            _math.vonmises_cdf_at(a)(torch.sin(x)),
            _math.log_bessel_ratio(a),
            _math.log1p(x * 1e-6 - 0.5e-6),
            *_math.bessel_ratio_moments(0.5, a),
            *_math.bessel_ratio_moments(63.0, a),
        )


@pytest.mark.onnx
def test_onnx_matches_eager(tmp_path) -> None:
    import onnxruntime as ort

    a = torch.logspace(-1, 4, 60)
    x = torch.logspace(-3, 3, 60)
    path = tmp_path / "math.onnx"
    torch.onnx.export(
        _Functions(),
        (a, x),
        path,
        dynamo=True,
        verbose=False,
        input_names=["a", "x"],
        dynamic_shapes=({0: torch.export.Dim("n")}, {0: torch.export.Dim("n")}),
    )
    a2, x2 = torch.logspace(-1.5, 5, 77), torch.logspace(-4, 4, 77)
    got = ort.InferenceSession(str(path)).run(None, {"a": a2.numpy(), "x": x2.numpy()})
    with torch.no_grad():
        expected = _Functions()(a2, x2)
    for g, e in zip(got, expected, strict=True):
        np.testing.assert_allclose(g, e.numpy(), rtol=1e-4, atol=1e-6)


class _Gammainc(nn.Module):
    def forward(self, a: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return _math.gammainc(a, x)


@pytest.mark.onnx
def test_onnx_gammainc_keeps_its_accuracy_for_large_shapes(tmp_path) -> None:
    # Wilson-Hilferty needs (1 + u)**(1/3) - 1 for small u: exported as log(1 + u) and
    # exp(v) - 1 it drifted by 8e-5 at a = 1e6, while eager stays near 2e-7.
    import onnxruntime as ort

    z = np.linspace(-4, 4, 201)
    path = tmp_path / "gammainc.onnx"
    n = torch.export.Dim("n")
    a0 = torch.full((z.size,), 1e4)
    torch.onnx.export(
        _Gammainc(),
        (a0, a0 + 100 * _t(z, F32)),
        path,
        dynamo=True,
        verbose=False,
        input_names=["a", "x"],
        dynamic_shapes=({0: n}, {0: n}),
    )
    sess = ort.InferenceSession(str(path))
    for a in (1e3, 1e4, 1e5, 1e6):
        x = _t(a + z * math.sqrt(a), F32)
        got = sess.run(None, {"a": np.full(z.size, a, dtype=np.float32), "x": x.numpy()})[0]
        np.testing.assert_allclose(got, special.gammainc(a, x.double().numpy()), atol=1e-5)


@pytest.mark.parametrize(("dtype", "rtol"), [(F64, 1e-9), (F32, 2e-6)])
def test_log_ndtr_values_and_gradients(dtype, rtol) -> None:
    # torch's float32 gradient is 0.4 instead of 3e4 at x = -3e4; the reference gradient
    # phi / Phi comes from mpmath.
    # Up to x = 37: log Phi(x) is a tiny negative number there (-5.7e-300 at 37 in float64).
    x = np.concatenate(
        [
            -np.logspace(6, -2, 300),
            np.linspace(-30, 8, 381),  # the float32 gradient loses most, 7e-6, near x = -9.5
            np.linspace(8, 37, 30),
        ]
    )
    t = _t(x, dtype).requires_grad_()
    value = _math.log_ndtr(t)
    (grad,) = torch.autograd.grad(value.sum(), t)
    x64 = t.detach().double().numpy()
    want = special.log_ndtr(x64)
    # atol: torch's own float32 log_ndtr in the upper tail (-2.6e-12 at x = 7, error 6e-18).
    atol = 1e-15 if dtype == F32 else 1e-30
    np.testing.assert_allclose(value.detach().double().numpy(), want, rtol=rtol, atol=atol)
    mpmath.mp.dps = 40  # float64 exp(logpdf - log_ndtr) cancels near x = -1e6
    want_grad = [float(mpmath.npdf(v) / mpmath.ncdf(v)) for v in x64]
    # atol: gradients below the smallest normal float32 (5.5e-50 at x = 15) round to 0.
    grad_atol = torch.finfo(dtype).tiny if dtype == F32 else 0.0
    np.testing.assert_allclose(
        grad.double().numpy(), want_grad, rtol=max(rtol, 1e-5), atol=grad_atol
    )


@pytest.mark.parametrize(("dtype", "rtol"), [(F64, 1e-12), (F32, 2e-6)])
def test_log_ndtr_safe_matches_mpmath(dtype, rtol) -> None:
    # The ONNX-safe log cdf never underflows (log Phi(-1e4) = -5e7) and keeps the relative
    # accuracy of the tiny values above the median (-5e-198 at x = 30 in float64).
    mpmath.mp.dps = 400
    xs = [-1e4, -1e3, -200, -40, -20, -13, -10, -5, -1.6, -1.5, -1.0, 0.0, 1.0, 1.6, 5, 9, 15, 30]
    # float32 has its largest error, 1.5e-6, near x = 1.4.
    xs += np.linspace(-1.5, 3, 91).tolist()
    xs = _t(np.array(xs), dtype).double().numpy().tolist()  # the reference at the rounded x
    got = _math.log_ndtr_safe(_t(np.array(xs), dtype)).double().numpy()
    for x, g in zip(xs, got, strict=True):
        want = float(mpmath.log(mpmath.ncdf(x)))
        if dtype == F32 and 0 < abs(want) < 1e-37:
            continue  # not representable in float32
        assert abs(g - want) <= rtol * abs(want), (x, g, want)


@pytest.mark.parametrize(("dtype", "rtol"), [(F64, 1e-13), (F32, 3e-6)])
def test_ndtri_log_inverts_the_log_cdf(dtype, rtol) -> None:
    # Phi^{-1}(exp(-6e8)), far below any float, as a truncated normal at alpha = 3.5e4 needs.
    mpmath.mp.dps = 50
    for log_p in (-6e8, -1e5, -1e3, -100, -20, -5, -3.7, -1.0, -0.7):
        t = torch.tensor([log_p], dtype=dtype)
        z = float(_math.ndtri_log(t, torch.log(-torch.expm1(t)))[0])
        guess = -math.sqrt(-2 * log_p) if log_p < -1 else 0.0
        want = float(mpmath.findroot(lambda v, lp=log_p: mpmath.log(mpmath.ncdf(v)) - lp, guess))
        assert abs(z - want) <= rtol * max(abs(want), 1e-3), (log_p, z, want)
        # The upper half mirrors the lower one exactly.
        assert float(_math.ndtri_log(torch.log(-torch.expm1(t)), t)[0]) == -z


# ---------------------------------------------------------------- CRPS helpers (design 0011)


def _ein_exp_reference(t: float) -> float:
    x = mpmath.exp(mpmath.mpf(t))
    # Below exp(-30) the first two terms of the series are exact to 1e-26.
    return float(mpmath.e1(x) + mpmath.mpf(t) + mpmath.euler) if t > -30 else float(x - x * x / 4)


@pytest.mark.parametrize(("dtype", "rtol", "grad_rtol"), [(F64, 1e-14, 1e-13), (F32, 3e-7, 1e-6)])
def test_ein_exp_values_and_gradients(dtype, rtol, grad_rtol) -> None:
    # Both branches, the switch itself and its neighbours, and t where exp(t) overflows.
    mpmath.mp.dps = 40
    switch = _math.EIN_LOG_SWITCH
    edge = [switch, switch - 1e-6, switch + 1e-6, 20.0, 80.0, 500.0]
    t = _t(np.concatenate([np.linspace(-40, 6, 921), edge]), dtype).requires_grad_()
    value = _math.ein_exp(t)
    (grad,) = torch.autograd.grad(value.sum(), t)
    exact = t.detach().double().numpy()
    want = np.array([_ein_exp_reference(float(v)) for v in exact])
    np.testing.assert_allclose(value.detach().double().numpy(), want, rtol=rtol)
    # d Ein(exp(t)) / dt = 1 - exp(-x).
    np.testing.assert_allclose(grad.double().numpy(), -np.expm1(-np.exp(exact)), rtol=grad_rtol)


@pytest.mark.parametrize(
    ("dtype", "rtol"),
    [
        (
            F64,
            1e-15,
        ),
        (F32, 3e-7),
    ],
)
def test_erf_small_keeps_the_relative_accuracy(dtype, rtol) -> None:
    # torch.erf is accurate in absolute terms only: 1e-4 of erf(0.003) in float32.
    x = _t(np.concatenate([np.linspace(-0.5, 0.5, 2001), [1e-3, 1e-6, 1e-20, 0.0]]), dtype)
    want = special.erf(x.double().numpy())
    np.testing.assert_allclose(_math.erf_small(x).double().numpy(), want, rtol=rtol, atol=0)


@pytest.mark.parametrize(("dtype", "rtol"), [(F64, 1e-13), (F32, 2e-6)])
def test_normal_abs_mean_is_the_expected_absolute_value(dtype, rtol) -> None:
    rng = np.random.default_rng(0)
    mean, std = 5 * rng.standard_normal(500), np.exp(rng.standard_normal(500))
    want = stats.foldnorm.mean(np.abs(mean) / std, scale=std)
    got = _math.normal_abs_mean(_t(mean, dtype), _t(std, dtype))
    np.testing.assert_allclose(got.double().numpy(), want, rtol=rtol)
    # Far from 0 it is |mean|, and at 0 the mean absolute deviation std * sqrt(2 / pi).
    far = _math.normal_abs_mean(_t(np.array([-1e6, 0.0]), dtype), _t(np.array([1.0, 2.0]), dtype))
    np.testing.assert_allclose(far.double().numpy(), [1e6, 2 * math.sqrt(2 / math.pi)], rtol=rtol)


@pytest.mark.parametrize("dtype", [F64, F32])
def test_stirling_remainder_has_its_gradient_at_the_switch(dtype) -> None:
    # clamp passes no gradient at its bound: at a = 10 exactly the derivative was 0. In
    # float32 the shifts also switch from the series to the direct form at a + j = 1.
    a = torch.tensor([0.3, 1.0, 2.0, 9.5, 10.0, 10.5], dtype=dtype, requires_grad=True)
    (grad,) = torch.autograd.grad(_math.stirling_rem(a).sum(), a)
    x = a.detach().double()
    want = torch.digamma(x) - torch.log(x) + 0.5 / x
    torch.testing.assert_close(grad.double(), want, rtol=1e-6 if dtype == F64 else 1e-4, atol=0)
    if dtype == F32:
        return
    a = a[3:].detach().requires_grad_()
    x = a.detach()
    # The same for its derivative, whose gradient the KL divergence of a gamma needs.
    (second,) = torch.autograd.grad(_math._stirling_rem_derivative(a).sum(), a)
    want = torch.polygamma(1, x) - 1 / x - 0.5 / (x * x)
    torch.testing.assert_close(second, want, rtol=1e-5, atol=0)


def test_log_inverse_beta_half() -> None:
    from kleros.layers.heads.gamma import log_inverse_beta_half

    mpmath.mp.dps = 40
    ks = [1e-6, 0.3, 1.0, 9.5, 10.0, 10.5, 1e3, 1e8, 1e20, 1e35]
    want = [float(-mpmath.log(mpmath.beta(0.5, k))) if k < 1e9 else None for k in ks]
    # Above, log Gamma(k + 1/2) - log Gamma(k) = log(k) / 2 - 1 / (8 k) + O(k^-3).
    want = [0.5 * math.log(k / math.pi) if w is None else w for k, w in zip(ks, want, strict=True)]
    for dtype, rtol in ((F64, 1e-12), (F32, 2e-6)):
        k = _t(np.array(ks), dtype).requires_grad_()
        value = log_inverse_beta_half(k)
        (grad,) = torch.autograd.grad(value.sum(), k)
        np.testing.assert_allclose(value.detach().double().numpy(), want, rtol=rtol, atol=rtol)
        x = k.detach().double()
        slope = torch.where(x < 1e6, torch.digamma(x + 0.5) - torch.digamma(x), 0.5 / x)
        np.testing.assert_allclose(grad.double().numpy(), slope.numpy(), rtol=max(rtol, 1e-5))


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32], ids=["f64", "f32"])
def test_log_betainc_lower_keeps_relative_accuracy_below_the_smallest_float(dtype) -> None:
    a = torch.tensor([0.5, 3.0, 50.0, 5e5], dtype=torch.float64)[:, None]
    b = torch.tensor([0.5, 2.0, 0.5, 0.5], dtype=torch.float64)[:, None]
    x = torch.tensor([1e-12, 1e-3, 0.1, 0.3, 0.5], dtype=torch.float64)
    a, b, x = torch.broadcast_tensors(a, b, x)
    got = _math.log_betainc_lower(a.to(dtype), b.to(dtype), x.to(dtype), (1 - x).to(dtype))
    want = torch.as_tensor(
        [
            float(mpmath.log(mpmath.betainc(ai, bi, 0, xi, regularized=True)))
            for ai, bi, xi in zip(
                a.flatten().tolist(), b.flatten().tolist(), x.flatten().tolist(), strict=True
            )
        ],
        dtype=torch.float64,
    ).reshape(a.shape)
    tol = 1e-12 if dtype == torch.float64 else 2e-6
    assert torch.all((got.double() - want).abs() <= tol * want.abs().clamp(min=1.0))


# ---------------------------------------------------------------- Student's t cdf, Chebyshev


@pytest.mark.parametrize(
    ("df", "dtype", "atol"),
    [(df, F64, 1e-14) for df in (0.3, 1.0, 4.0, 30.0, 100.0)]
    # float32 rounds w^(df/2): 4e-7 at df = 1000, the last df with float32 coefficients.
    + [(df, F32, 5e-7) for df in (0.3, 1.0, 4.0, 30.0, 100.0, 1000.0)],
)
def test_student_t_cdf_chebyshev(df, dtype, atol) -> None:
    coeffs = _math.student_t_cdf_chebyshev(df, dtype)
    assert coeffs is not None and len(coeffs) <= _math.STUDENT_T_CHEB_MAX_DEGREE + 1
    z = np.concatenate([-np.geomspace(1e-6, 1e12, 3000), [0.0], np.geomspace(1e-6, 1e12, 3000)])
    z = _t(z, dtype).double().numpy()  # the reference at the rounded argument
    # The arctan form of df = 1 is exact; scipy's betainc loses 1e-11 there.
    ref = 0.5 + np.arctan(z) / np.pi if df == 1.0 else stats.t.cdf(z, df)
    got = _math.student_t_cdf_cheb(_t(z, dtype), df, coeffs).double().numpy()
    assert np.max(np.abs(got - ref)) <= atol


def test_student_t_cdf_chebyshev_falls_back_for_large_df() -> None:
    # float64 would need more than STUDENT_T_CHEB_MAX_DEGREE + 1 terms; float32 does not.
    assert _math.student_t_cdf_chebyshev(1000.0, F64) is None
    assert _math.student_t_cdf_chebyshev(1000.0, F32) is not None


@pytest.mark.parametrize(("dtype", "tol"), [(F64, 2e-12), (F32, 3e-4)])
def test_log_gammainc_pair_temme(dtype, tol) -> None:
    # From a = 300, Temme's expansion keeps both logs far into their tails (design 0021).
    mpmath.mp.dps = 40
    worst = 0.0
    for a in (300.0, 1e3, 1e4, 1e6):
        x = np.array([a + z * math.sqrt(a) for z in np.linspace(-30, 30, 61)])
        x = np.concatenate([x, a * np.array([1e-4, 1e-2, 0.1, 10.0, 100.0, 1e3])])
        x = _t(x[x > 0], dtype).double().numpy()  # the reference at the rounded argument
        a_t = torch.full((len(x),), a, dtype=dtype)
        log_p, log_q = (v.double().numpy() for v in _math.log_gammainc_pair(a_t, _t(x, dtype)))
        for xi, lp, lq in zip(x, log_p, log_q, strict=True):
            q = mpmath.gammainc(a, xi, mpmath.inf, regularized=True)
            # Below a, P = x^a e^-x 1F1(1; a + 1; x) / Gamma(a + 1), whose series converges.
            series = mpmath.hyp1f1(1, a + 1, xi, maxterms=10**6)
            log_p = a * mpmath.log(xi) - xi - mpmath.loggamma(a + 1) + mpmath.log(series)
            ref_p = float(log_p if xi < a else mpmath.log(1 - q))
            ref_q = float(mpmath.log(q))
            worst = max(worst, abs(lp - ref_p) / max(1, abs(ref_p)))
            worst = max(worst, abs(lq - ref_q) / max(1, abs(ref_q)))
    assert worst <= tol


@pytest.mark.parametrize("dtype", [F32, F64])
@pytest.mark.parametrize("fn", [_math.gammainc, _math.log_gammainc_pair])
def test_gammainc_gradients_are_finite(fn, dtype) -> None:
    # torch.where sends 0 * inf = NaN back through a branch it does not select, so every
    # branch, Temme's expansion included (run at x = a below a = 300), must stay smooth on
    # the arguments it sees (design 0021).
    a0 = np.concatenate([np.geomspace(0.05, 1e6, 30), [299.9, 300.0, 300.1]])
    a_grid, x_grid = np.meshgrid(a0, np.geomspace(1e-30, 1e9, 80))
    a_np = np.concatenate([a_grid.ravel(), a0, a0 * (1 + 1e-3), a0 * (1 - 1e-3)])
    x_np = np.concatenate([x_grid.ravel(), a0, a0, a0])
    a = torch.tensor(a_np, dtype=dtype, requires_grad=True)
    x = torch.tensor(x_np, dtype=dtype, requires_grad=True)
    out = fn(a, x)
    outs = out if isinstance(out, tuple) else (out,)
    assert all(bool(o.isfinite().all()) for o in outs)
    sum(o.sum() for o in outs).backward()
    assert bool(a.grad.isfinite().all()) and bool(x.grad.isfinite().all())


@pytest.mark.parametrize(("dtype", "rtol"), [(F64, 1e-13), (F32, 2e-6)])
def test_log1p_bregman(dtype, rtol) -> None:
    """(1 + t) log1p(t) - t, the Poisson divergence per unit mean (design 0024)."""
    mpmath.mp.dps = 40
    t = np.concatenate([-np.logspace(-12, -1e-9, 200), [0.0], np.logspace(-12, 8, 300)])
    tt = _t(t, dtype).double().numpy()
    tt = tt[tt > -1]  # some round to -1 in float32
    got = _math.log1p_bregman(_t(tt, dtype)).double().numpy()
    ref = np.array(
        [float((1 + mpmath.mpf(v)) * mpmath.log1p(mpmath.mpf(v)) - mpmath.mpf(v)) for v in tt]
    )
    np.testing.assert_allclose(got, ref, rtol=rtol, atol=1e-300)
    assert float(_math.log1p_bregman(_t([-1.0], dtype))) == 1.0
