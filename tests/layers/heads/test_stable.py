"""Formulas specific to IndependentStable (design 0028)."""

import math
import subprocess
import sys

import mpmath
import numpy as np
import pytest
import torch
from scipy import stats

import kleros
from kleros.layers.heads import _stable
from kleros.layers.heads.stable import ALPHA_MIN, alpha_from_raw, raw_from_alpha

# ---------------------------------------------------------------- mpmath reference
#
# Nolan's integral in its textbook form, in 25 digits: for x > zeta,
#   f(x) = alpha / (pi (alpha - 1) (x - zeta)) int e^(u - e^u),
#   F(x) = c1 + sign(1 - alpha) / pi int e^(-e^u),
# u = (alpha / (alpha - 1)) log((x - zeta) cos(theta) / sin(alpha (theta + theta0)))
#     + log(cos(alpha theta0 + (alpha - 1) theta) / cos(theta))
#     + log(cos(alpha theta0)^(1 / (alpha - 1))) ... written with B = -zeta below.
# The quadrature is split where u crosses a few levels, found by bisection in mpmath.

mpmath.mp.dps = 25


def _mp_u(a, b, x):
    eps = a - 1
    big_b = b * mpmath.tan(mpmath.pi * a / 2)
    th0 = mpmath.atan(big_b) / a

    def u(th):
        r = (x + big_b) * mpmath.cos(th) / (big_b * mpmath.cos(a * th) + mpmath.sin(a * th))
        v = (mpmath.cos(eps * th) - big_b * mpmath.sin(eps * th)) / mpmath.cos(th)
        return (a / eps) * mpmath.log(r) + mpmath.log(v)

    return u, th0, big_b


def _safe(fn):
    def h(th):
        try:
            v = fn(th)
        except (ZeroDivisionError, ValueError, TypeError):  # rounding left the interval
            return mpmath.mpf(0)
        return mpmath.mpf(0) if isinstance(v, mpmath.mpc) else v

    return h


def _e1(v):
    return mpmath.mpf(0) if v > 300 else mpmath.exp(v - mpmath.exp(v))


def _e0(v):
    return mpmath.mpf(0) if v > 300 else mpmath.exp(-mpmath.exp(v))


def _pieces(u, lo, hi):
    pts = [lo, hi]
    tiny = mpmath.mpf(10) ** -20
    ua, ub = u(lo + (hi - lo) * tiny), u(hi - (hi - lo) * tiny)
    for level in (-30, -8, -2, 0, 1.5, 3):
        if not min(ua, ub) < level < max(ua, ub):
            continue
        a_, b_ = lo, hi
        for _ in range(60):
            m = (a_ + b_) / 2
            if (u(m) > level) == (ua > level):
                a_ = m
            else:
                b_ = m
        pts.append((a_ + b_) / 2)
    return sorted(pts)


def _mp_pdf_cdf(alpha: float, beta: float, x: float) -> tuple[float, float, float]:
    """Return ``log f(x)``, ``F(x)`` and ``1 - F(x)`` of ``S0(alpha, beta, 1, 0)``.

    For ``alpha != 1`` and ``x != zeta``. Both tails are rounded from mpmath: ``1 - F`` in
    float64 would lose up to 1e-16 absolute, which is 1e-9 relative on a tail of 1e-7.
    """
    a, b, x = mpmath.mpf(alpha), mpmath.mpf(beta), mpmath.mpf(x)
    zeta = -b * mpmath.tan(mpmath.pi * a / 2)
    flip = x < zeta
    if flip:
        b, x = -b, -x
    u, th0, big_b = _mp_u(a, b, x)
    pts = _pieces(u, -th0, mpmath.pi / 2)
    i1 = mpmath.quad(_safe(lambda th: _e1(u(th))), pts)
    i0 = mpmath.quad(_safe(lambda th: _e0(u(th))), pts)
    log_f = mpmath.log(a / (mpmath.pi * abs(a - 1) * (x + big_b)) * i1)
    c1 = (mpmath.pi / 2 - th0) / mpmath.pi if a < 1 else 1
    upper_cdf = c1 + mpmath.sign(1 - a) / mpmath.pi * i0
    cdf = 1 - upper_cdf if flip else upper_cdf
    return float(log_f), float(cdf), float(1 - cdf)


# Hard points: both sides of alpha = 1 and of zeta, alpha near 2 and near ALPHA_MIN, strong
# skewness, far tails.
HARD = [
    (1.5, 0.5, 0.3),
    (1.999, 0.7, -3.0),
    (1.99999, -0.4, 8.0),
    (1.97, -0.86, 3.7),
    (0.26, 0.3, 2.0),
    (0.3, -0.9, -50.0),
    (0.6, 0.99, -0.9),
    (0.7, -0.5, 1e3),
    (1.001, 0.5, 0.4),
    (0.999, 0.5, 0.4),
    (1.02, 0.0, 3.0),
    (0.98, 0.9, -300.0),
    (1.0003, 0.2, -1.0),
    (1.2, 0.5, 1.54),  # zeta = 1.5388
    (1.8, -0.3, -0.98),  # near zeta = -0.9747
    (1.3, 0.4, -1e3),
]


def _random_points(n: int, seed: int) -> list[tuple[float, float, float]]:
    g = torch.Generator().manual_seed(seed)
    a = ALPHA_MIN + (2 - ALPHA_MIN) * torch.rand(n, generator=g, dtype=torch.float64)
    b = 0.99 * (2 * torch.rand(n, generator=g, dtype=torch.float64) - 1)
    mag = torch.exp(torch.empty(n, dtype=torch.float64).uniform_(-6.9, 6.9, generator=g))
    sign = torch.where(torch.rand(n, generator=g) < 0.5, -1.0, 1.0)
    return list(zip(a.tolist(), b.tolist(), (mag * sign).tolist(), strict=True))


@pytest.fixture(scope="module")
def mp_points() -> list[tuple[float, float, float, float, float, float]]:
    pts = HARD + _random_points(40, seed=0)
    return [(a, b, x, *_mp_pdf_cdf(a, b, x)) for a, b, x in pts]


def _standard(a: float, b: float, x: float, dtype=torch.float64):
    t = [torch.tensor(v, dtype=dtype) for v in (a, b, x)]
    lp = _stable.standard_log_prob(*t)
    lower, upper = _stable.standard_tails(*t)
    return float(lp), float(lower), float(upper)


def test_log_prob_and_cdf_match_mpmath_in_float64(mp_points) -> None:
    # The claims of the Notes, README and CHANGELOG: below 3e-11 (log density, absolute)
    # and 4e-11 (smaller tail of the cdf, relative) for |beta| <= 0.99 and |z| <= 1e3.
    for a, b, x, lp_ref, cdf_ref, sf_ref in mp_points:
        lp, lower, upper = _standard(a, b, x)
        assert abs(lp - lp_ref) < 3e-11, (a, b, x, lp, lp_ref)
        small, got = (cdf_ref, lower) if cdf_ref < 0.5 else (sf_ref, upper)
        assert abs(got - small) <= 4e-11 * small, (a, b, x, got, small)


def test_float32_matches_float64() -> None:
    # The Notes give, for |beta| <= 0.99 and |z| <= 1e3, at most 6e-5 on the log density
    # (on 20 000 points, design 0028), 4e-7 on the cdf and 5e-6 relative on the smaller
    # tail; these 4000 points stay within the tighter bounds below.
    pts = _random_points(4000, seed=1)
    a, b, x = (torch.tensor(v, dtype=torch.float32) for v in zip(*pts, strict=True))
    lp32 = _stable.standard_log_prob(a, b, x).double()
    lp64 = _stable.standard_log_prob(a.double(), b.double(), x.double())
    keep = lp64 > -60
    assert float((lp32 - lp64)[keep].abs().max()) < 2e-5
    lo32, up32 = _stable.standard_tails(a, b, x)
    lo64, up64 = _stable.standard_tails(a.double(), b.double(), x.double())
    assert float((lo32.double() - lo64).abs().max()) < 1e-6
    small64 = torch.minimum(lo64, up64)
    small32 = torch.where(lo64 < up64, lo32, up32).double()
    keep = small64 > 1e-30
    assert float(((small32 - small64).abs() / small64)[keep].max()) < 1e-5


def test_near_cauchy_expansion_and_integral_agree() -> None:
    # At the switch, the expansion and the integral agree to the claims of each dtype.
    for dtype, rho, tol in ((torch.float64, 3e-4, 1e-10), (torch.float32, 1e-2, 1e-5)):
        for angle in (0.0, 0.7, 2.0, 3.5, 5.0):
            eps, beta = rho * math.cos(angle), rho * math.sin(angle) * math.pi / 2
            z = torch.tensor([-300.0, -3.0, -0.2, 0.0, 0.5, 4.0, 50.0], dtype=dtype)
            a = torch.full_like(z, 1 + eps)
            b = torch.full_like(z, beta)
            near = _stable._cauchy_log_prob(a - 1, b, z)
            integral = _stable._integral_log_prob(a, b, z)
            assert float((near - integral).abs().max()) < tol, (dtype, angle)


def test_special_cases() -> None:
    z = torch.tensor([-30.0, -2.0, -0.3, 0.0, 0.7, 3.0, 25.0], dtype=torch.float64)

    def lp(a: float, b: float) -> torch.Tensor:
        return _stable.standard_log_prob(torch.tensor(a).double(), torch.tensor(b).double(), z)

    def cdf(a: float, b: float) -> torch.Tensor:
        t = (torch.tensor(a).double(), torch.tensor(b).double(), z)
        return _stable.standard_tails(*t)[0]

    # alpha = 2: the normal with variance 2, whatever beta.
    normal = torch.distributions.Normal(torch.tensor(0.0).double(), math.sqrt(2.0))
    for b in (0.0, 0.8):
        torch.testing.assert_close(lp(2.0, b), normal.log_prob(z).double(), rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(cdf(2.0, b), normal.cdf(z).double(), rtol=1e-10, atol=1e-14)
    # alpha = 1, beta = 0: Cauchy.
    torch.testing.assert_close(
        lp(1.0, 0.0),
        torch.distributions.Cauchy(torch.tensor(0.0).double(), 1.0).log_prob(z).double(),
        rtol=1e-12,
        atol=0,
    )
    # alpha = 1/2, beta = 1: Lévy, shifted by tan(pi / 4) = 1 in S0.
    levy = stats.levy(loc=-1.0)
    inside = z > -1
    torch.testing.assert_close(
        lp(0.5, 1.0)[inside], torch.as_tensor(levy.logpdf(z.numpy()))[inside], rtol=1e-9, atol=0
    )
    torch.testing.assert_close(
        cdf(0.5, 1.0), torch.as_tensor(levy.cdf(z.numpy())), rtol=1e-9, atol=1e-15
    )
    assert torch.all(lp(0.5, 1.0)[~inside] == -math.inf)


def test_continuous_through_alpha_one() -> None:
    z = torch.tensor([-40.0, -2.0, 0.0, 1.0, 9.0], dtype=torch.float64)
    for beta in (0.0, 0.3, -0.9):
        values = [
            _stable.standard_log_prob(
                torch.tensor(1 + d, dtype=torch.float64), torch.tensor(beta, dtype=torch.float64), z
            )
            for d in (-1e-9, 0.0, 1e-9)
        ]
        torch.testing.assert_close(values[0], values[1], rtol=0, atol=1e-8)
        torch.testing.assert_close(values[2], values[1], rtol=0, atol=1e-8)


@pytest.mark.parametrize(
    ("a", "b", "x"),
    [
        (1.5, 0.5, 0.3),
        (0.7, -0.3, 2.0),
        (1.3, 0.0, -3.0),
        (1.001, 0.5, 0.4),
        (1.0, 0.3, 0.2),
        (1.0, 0.0, 0.5),
        (1.0002, 0.0001, 1.5),
        (1.99, 0.9, -8.0),
        (0.3, 0.5, 100.0),
        (0.6, 0.95, -1.0),
    ],
)
def test_gradients_match_finite_differences(a: float, b: float, x: float) -> None:
    def f(fn, *v: float) -> float:
        return float(fn(*(torch.tensor(t, dtype=torch.float64) for t in v)))

    for fn in (
        _stable.standard_log_prob,
        lambda *t: _stable.standard_tails(*t)[0],
    ):
        args = [torch.tensor(v, dtype=torch.float64, requires_grad=True) for v in (a, b, x)]
        grads = torch.autograd.grad(fn(*args), args)
        for i, g in enumerate(grads):
            h = 1e-6 * max(1.0, abs((a, b, x)[i]))
            up = [a, b, x]
            down = [a, b, x]
            up[i] += h
            down[i] -= h
            fd = (f(fn, *up) - f(fn, *down)) / (2 * h)
            assert float(g) == pytest.approx(fd, rel=1e-5, abs=1e-7), (i, float(g), fd)


def test_gradients_are_finite_at_the_edges() -> None:
    edges = [(1.0, 0.0, 0.0), (1.0, 0.3, 0.0), (1.2, 0.0, 0.0), (0.7, 1.0, 1.0), (1.5, -1.0, -5.0)]
    edges.append((1.2, 0.5, -0.5 * math.tan(math.pi * 1.2 / 2)))  # z = zeta
    edges += [(2.0, 0.5, 1.0), (0.25, 0.0, 3.0), (0.25, 0.9, -0.5)]
    for a, b, x in edges:
        args = [torch.tensor(v, dtype=torch.float64, requires_grad=True) for v in (a, b, x)]
        lp = _stable.standard_log_prob(*args)
        lower = _stable.standard_tails(*args)[0]
        for out in (lp, lower):
            grads = torch.autograd.grad(out, args)
            assert all(torch.isfinite(g) for g in grads), (a, b, x)


def test_infinite_targets() -> None:
    z = torch.tensor([-math.inf, math.inf], dtype=torch.float64)
    a, b = torch.tensor(0.8).double(), torch.tensor(0.4).double()
    assert torch.all(_stable.standard_log_prob(a, b, z) == -math.inf)
    lower, upper = _stable.standard_tails(a, b, z)
    assert lower.tolist() == [0.0, 1.0] and upper.tolist() == [1.0, 0.0]


def test_link_is_bounded_and_inverted() -> None:
    theta = torch.tensor([-1e4, -30.0, 0.0, 30.0, 1e4], requires_grad=True)
    alpha = alpha_from_raw(theta)
    assert bool((alpha >= ALPHA_MIN).all()) and bool((alpha <= 2).all())
    alpha.sum().backward()
    assert theta.grad is not None and torch.isfinite(theta.grad).all()
    for v in (0.3, 1.0, 1.5, 1.99):
        back = alpha_from_raw(raw_from_alpha(torch.tensor(v, dtype=torch.float64)))
        assert float(back) == pytest.approx(v, rel=1e-12)


def _head(alpha: list[float], beta: list[float]) -> kleros.layers.IndependentStable:
    head = kleros.layers.IndependentStable(event_shape=len(alpha)).double()
    with torch.no_grad():
        head.alpha_raw.copy_(raw_from_alpha(torch.tensor(alpha, dtype=torch.float64)))
        head.beta_raw.copy_(torch.atanh(torch.tensor(beta, dtype=torch.float64)))
    return head


def test_head_starts_symmetric_at_alpha_three_halves() -> None:
    head = kleros.layers.IndependentStable(event_shape=(2, 3))
    torch.testing.assert_close(head.alpha.detach(), torch.full((2, 3), 1.5))
    torch.testing.assert_close(head.beta.detach(), torch.zeros(2, 3))


def test_head_log_prob_and_gradients_reach_alpha_and_beta() -> None:
    head = _head([0.8, 1.6], [0.5, -0.2])
    g = torch.Generator().manual_seed(0)
    raw = torch.randn(32, head.input_size, generator=g, dtype=torch.float64)
    p = head(raw)
    y = torch.randn(32, 2, generator=g, dtype=torch.float64) * 3
    z = (y - p["loc"]) / p["scale"]
    want = _stable.standard_log_prob(p["alpha"], p["beta"], z) - torch.log(p["scale"])
    torch.testing.assert_close(head.log_prob(p, y), want)
    head.nll(p, y).sum().backward()
    for w in (head.alpha_raw, head.beta_raw):
        assert w.grad is not None and torch.isfinite(w.grad).all() and bool((w.grad != 0).all())


def test_quantiles_invert_the_cdf_and_are_cached() -> None:
    head = _head([0.4, 1.0, 1.95], [0.9, -0.3, 0.6])
    p = head(torch.zeros(4, head.input_size, dtype=torch.float64))
    levels = (1e-6, 1e-4, 0.05, 0.5, 0.95, 1 - 1e-4)
    qs = head.quantiles(p, levels)
    for i, q in enumerate(levels):
        c = head.cdf(p, qs[..., i]).detach()
        tail = min(q, 1 - q)
        assert float((c - q).abs().max()) <= 1e-12 * max(1.0, 1 / tail) * tail + 1e-15
    assert all(
        (a, b, levels) in _stable._QUANTILE_CACHE
        for a, b in zip(
            head.alpha.detach().double().tolist(), head.beta.detach().double().tolist(), strict=True
        )
    )


def test_exporter_freezes_alpha_and_beta() -> None:
    head = _head([1.3], [0.2])
    p = head(torch.zeros(2, head.input_size, dtype=torch.float64))
    before = head.quantiles(p, (0.5,))
    with head._export_constants():
        with torch.no_grad():
            head.alpha_raw.add_(1.0)  # what the exporter sees is the frozen value
        torch.testing.assert_close(head.quantiles(p, (0.5,)), before)
    assert not torch.allclose(head.quantiles(p, (0.5,)), before)


def test_rsample_matches_the_cdf_and_has_gradients() -> None:
    head = _head([0.7, 1.0, 1.8], [0.9, 0.5, -0.5])
    raw = torch.zeros(1, head.input_size, dtype=torch.float64)
    p = head(raw)
    g = torch.Generator().manual_seed(0)
    n = 40_000
    y = head.rsample(p, (n,), generator=g)
    assert y.shape == (n, 1, 3)
    levels = (0.05, 0.25, 0.5, 0.75, 0.95)
    qs = head.quantiles(p, levels)[0]
    for i, q in enumerate(levels):
        frac = (y[:, 0, :] <= qs[:, i]).double().mean(0)
        assert float((frac - q).abs().max()) < 6 * math.sqrt(q * (1 - q) / n)
    y.clamp(-50, 50).mean().backward()
    for w in (head.alpha_raw, head.beta_raw):
        assert w.grad is not None and torch.isfinite(w.grad).all()


def test_base_noise_uses_the_current_alpha_and_beta() -> None:
    head = _head([0.9], [-0.6])
    p = head(torch.zeros(1, head.input_size, dtype=torch.float64))
    g = torch.Generator().manual_seed(1)
    noise = head.base_noise(p, (20_000,), generator=g)
    alpha, beta = head.alpha.detach().item(), head.beta.detach().item()
    q = _stable.standard_quantiles(alpha, beta, (0.1, 0.5, 0.9))
    for level, value in zip((0.1, 0.5, 0.9), q, strict=True):
        frac = float((noise <= value).double().mean())
        assert frac == pytest.approx(level, abs=6 * math.sqrt(level * (1 - level) / 20_000))


def test_sampler_reduces_to_known_families() -> None:
    n = 4
    u = torch.tensor([0.1, 0.3, 0.6, 0.95], dtype=torch.float64)
    w = torch.tensor([0.5, 1.0, 2.0, 0.1], dtype=torch.float64)
    ones = torch.ones(n, dtype=torch.float64)
    angle = math.pi * (u - 0.5)
    # alpha = 1, beta = 0: tan(U); alpha = 2: 2 sqrt(W) sin(U), a normal with variance 2.
    torch.testing.assert_close(_stable.standard_sample(ones, 0 * ones, u, w), torch.tan(angle))
    torch.testing.assert_close(
        _stable.standard_sample(2 * ones, 0.7 * ones, u, w), 2 * torch.sqrt(w) * torch.sin(angle)
    )
    # Continuous through alpha = 1 for beta != 0.
    at_one = _stable.standard_sample(ones, 0.5 * ones, u, w)
    near = _stable.standard_sample(ones + 1e-9, 0.5 * ones, u, w)
    torch.testing.assert_close(near, at_one, rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize(("alpha", "beta"), [(1.2, 0.5), (0.7, -0.8), (1.85, 0.0)])
def test_estimate_alpha_beta_recovers_the_truth(alpha: float, beta: float) -> None:
    head = _head([alpha], [beta])
    p = head(torch.zeros(1, head.input_size, dtype=torch.float64))
    y = head.sample(p, (20_000,), generator=torch.Generator().manual_seed(0))[:, 0]
    fresh = kleros.layers.IndependentStable(event_shape=1)
    fresh.estimate_alpha_beta_(3.0 * y - 7.0)  # unchanged by location and scale
    assert float(fresh.alpha.detach()) == pytest.approx(alpha, abs=0.08)
    if alpha < 1.8:  # near alpha = 2 the ratios hardly depend on beta
        assert float(fresh.beta.detach()) == pytest.approx(beta, abs=0.15)


def test_mcculloch_inverts_its_table() -> None:
    for alpha, beta in ((0.5, 0.3), (1.0, -0.6), (1.6, 0.9)):
        q = _stable.standard_quantiles(alpha, beta, _stable._MC_LEVELS)
        nu_a = (q[4] - q[0]) / (q[3] - q[1])
        nu_b = (q[4] + q[0] - 2 * q[2]) / (q[4] - q[0])
        got_a, got_b = _stable.mcculloch(torch.tensor([nu_a]), torch.tensor([nu_b]), ALPHA_MIN)
        assert (float(got_a), float(got_b)) == pytest.approx((alpha, beta), abs=1e-6)


def test_gauss_legendre_constants_match_numpy() -> None:
    # The constants of _stable are leggauss(n) on [0, 1], to the last bit.
    for n in (8, 16):
        x, w = np.polynomial.legendre.leggauss(n)
        got_x, got_w = _stable._gauss_legendre(n)
        assert got_x == tuple(float(v) for v in (x + 1) / 2)
        assert got_w == tuple(float(v) for v in w / 2)


def test_interp_matches_numpy() -> None:
    # Inside, on the knots, outside on both sides, and on ties, which cummax makes.
    xs = torch.tensor([0.0, 0.0, 0.1, 0.3, 0.3, 0.3, 0.7, 1.0], dtype=torch.float64)
    ys = torch.tensor([5.0, 4.0, 3.0, 2.5, 2.0, 1.5, 1.0, 0.0], dtype=torch.float64)
    x = torch.cat([torch.linspace(-0.5, 1.5, 201, dtype=torch.float64), xs])
    ref = np.interp(x.numpy(), xs.numpy(), ys.numpy())
    torch.testing.assert_close(
        _stable._interp(x, xs, ys), torch.from_numpy(ref), rtol=0, atol=1e-15
    )


_NO_NUMPY = """
import sys

class _NoNumpy:
    def find_spec(self, name, path=None, target=None):
        if name == "numpy" or name.startswith("numpy."):
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)

sys.meta_path.insert(0, _NoNumpy())
import warnings
warnings.simplefilter("ignore")  # torch warns that it cannot initialise numpy
import torch
import kleros

head = kleros.layers.IndependentStable(event_shape=1)
p = head(torch.zeros(1, 2))
p["alpha"], p["beta"] = torch.tensor([[1.2]]), torch.tensor([[0.5]])
y = head.sample(p, (2000,), generator=torch.Generator().manual_seed(0)).reshape(2000, 1)
head.estimate_alpha_beta_(y)
p = head(torch.zeros(3, 2))
assert torch.isfinite(head.log_prob(p, torch.zeros(3, 1))).all()
assert torch.isfinite(head.quantiles(p, (0.1, 0.9))).all()
print(round(head.alpha.item(), 1), round(head.beta.item(), 1))
"""


def test_kleros_needs_no_numpy() -> None:
    # torch does not require numpy, and neither does kleros (pyproject.toml, SPEC §16.3):
    # importing it, and every step of IndependentStable, run with numpy hidden.
    run = subprocess.run(
        [sys.executable, "-c", _NO_NUMPY], capture_output=True, text=True, timeout=300
    )
    assert run.returncode == 0, run.stderr
    assert run.stdout.split() == ["1.2", "0.5"]


def test_estimate_alpha_beta_errors() -> None:
    head = kleros.layers.IndependentStable(event_shape=2)
    with pytest.raises(ValueError, match="at least 20 observed values"):
        head.estimate_alpha_beta_(torch.randn(10, 2))
    y = torch.randn(40, 2)
    y[:, 1] = 1.0
    with pytest.raises(ValueError, match="interquartile range is 0"):
        head.estimate_alpha_beta_(y)
    y = torch.randn(40, 2)
    y[3, 0] = math.inf
    with pytest.raises(ValueError, match="infinite"):
        head.estimate_alpha_beta_(y)
    with pytest.raises(ValueError, match="event_shape"):
        head.estimate_alpha_beta_(torch.randn(40, 3))
    with pytest.raises(TypeError, match="bool"):
        head.estimate_alpha_beta_(torch.randn(40, 2), mask=torch.ones(40))
    # Masked and NaN entries are ignored.
    y = torch.randn(60, 2, generator=torch.Generator().manual_seed(0))
    y[0] = math.nan
    mask = torch.ones(60, dtype=torch.bool)
    mask[1] = False
    y[1] = 1e30
    head.estimate_alpha_beta_(y, mask=mask)
    assert torch.isfinite(head.alpha).all()


def test_mean_and_stddev_are_not_served() -> None:
    head = kleros.layers.IndependentStable()
    p = head(torch.zeros(2, head.input_size))
    with pytest.raises(ValueError, match="does not support the summary 'mean'"):
        head.mean(p)
    assert head.default_summaries() == () and head.supported_summaries() == ()
