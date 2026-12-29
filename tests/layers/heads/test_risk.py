"""Entropy, expected excess and conditional values at risk (SPEC §9.15 to §9.17, design 0027).

``test_contract.py`` checks every head against scipy's cdf and torch's entropy; this file
measures the closed forms against mpmath where they are hard: far tails, narrow and wide
log-normal distributions, every ``df`` of the Student's t constant, every concentration of
the gamma, beta and Dirichlet entropies, ill-conditioned low-rank covariances, and float32.
It also keeps the lists of ``SPEC.md`` equal to the flags.
"""

import json
import math
import re
from pathlib import Path

import mpmath
import numpy as np
import pytest
import torch
import torch.nn as nn

import kleros
from kleros import _math

L = kleros.layers
SPEC = (Path(__file__).parents[3] / "SPEC.md").read_text()
F32, F64 = torch.float32, torch.float64


def _heads() -> list[str]:
    return [
        n
        for n in dir(L)
        if isinstance(getattr(L, n), type)
        and issubclass(getattr(L, n), L.DistributionHead)
        and n != "DistributionHead"
    ]


def _table_heads(rule: str, end: str) -> set[str]:
    """The heads named in the first column of the table of a rule of SPEC §9."""
    section = SPEC[SPEC.index(rule) : SPEC.index(end)]
    rows = [line for line in section.splitlines() if line.strip().startswith("| `")]
    return {name for row in rows for name in re.findall(r"`([A-Z]\w+)", row.split("|")[1])}


def test_spec_tables_list_exactly_the_heads_with_closed_forms() -> None:
    entropy = {n for n in _heads() if getattr(L, n).has_entropy}
    cvar = {n for n in _heads() if getattr(L, n).has_cvar}
    assert _table_heads("**9.15 Entropy**", "**9.16 Expected") == entropy
    assert _table_heads("**9.16 Expected", "**9.17 Coverage") == cvar


def test_spec_lists_every_head_without_a_closed_form() -> None:
    """Every head without ``has_entropy`` or ``has_cvar`` is named in §9.17.

    A head whose tails come from its marginal (the copulas) may be named in the prose of
    §9.16 instead, outside its table.
    """
    coverage = SPEC[SPEC.index("**9.17 Coverage") : SPEC.index("## 10. Training")]
    tails = SPEC[SPEC.index("**9.16 Expected") : SPEC.index("**9.17 Coverage")]
    prose = "\n".join(line for line in tails.splitlines() if not line.lstrip().startswith("|"))
    named = set(re.findall(r"`(\w+)`", coverage))
    named_tails = named | set(re.findall(r"`(\w+)`", prose))
    families = ("IndependentMixture", "IndependentHurdle", "IndependentZeroInflated")
    for name in _heads():
        head = getattr(L, name)
        if name.startswith(families):  # named as a family
            continue
        if not head.has_entropy:
            assert name in named, name
        # Labels have no order, so no tail; the Cauchy head has no mean (§9.16).
        if not head.has_cvar and "Categorical" not in name and name != "IndependentCauchy":
            assert name in named_tails, name


def test_spec_coverage_leaves_no_closed_form_unwritten() -> None:
    """§9.17 has the four headings and no list of closed forms still to write (design 0045).

    A gap is either without a closed form, undefined, decided against with its reason,
    or without meaning; "not yet" would let a closed form wait without a decision.
    """
    section = SPEC[SPEC.index("**9.17 Coverage") : SPEC.index("## 10. Training")]
    headings = re.findall(r"^  - \*\*(.+?)\*\*", section, re.MULTILINE)
    assert headings == [
        "No closed form",
        "Not defined",
        "Not implemented, by decision",
        "No meaning",
    ]
    assert "not yet" not in section.lower()


# ---------------------------------------------------------------- closed forms vs mpmath


def _rel(got: torch.Tensor, ref: list[float]) -> float:
    g = got.double().numpy()
    r = np.asarray(ref)
    return float(np.max(np.abs(g - r) / np.abs(r)))


@pytest.mark.parametrize(("dtype", "tol"), [(F64, 1e-13), (F32, 5e-6)])
def test_normal_excess_far_in_the_tails(dtype: torch.dtype, tol: float) -> None:
    mpmath.mp.dps = 40
    z = torch.linspace(-12, 12, 241, dtype=dtype)
    head = L.IndependentNormal()
    p = {"loc": torch.zeros_like(z), "scale": torch.ones_like(z)}
    ref = [float(mpmath.npdf(v) - v * mpmath.ncdf(-v)) for v in z.double().tolist()]
    assert _rel(head.expected_excess(p, z), ref) < tol


@pytest.mark.parametrize(("loc", "scale"), [(0.0, 1e-4), (0.0, 0.49), (0.0, 1.0), (-2.0, 5.0)])
@pytest.mark.parametrize(("dtype", "tol"), [(F64, 1e-12), (F32, 2e-5)])
def test_lognormal_excess(loc: float, scale: float, dtype: torch.dtype, tol: float) -> None:
    """Narrow, unit and wide: the three forms of the excess and their switches."""
    mpmath.mp.dps = 40
    w = np.concatenate([np.linspace(-9, 9, 37), np.linspace(-0.5 * scale, 1.5 * scale, 21)])
    k = torch.tensor(np.exp(loc + scale * w), dtype=dtype)
    mean = mpmath.exp(loc + mpmath.mpf(scale) ** 2 / 2)
    ref = []
    for kk in k.double().tolist():
        ww = (mpmath.log(kk) - loc) / scale
        ref.append(float(mean * mpmath.ncdf(scale - ww) - kk * mpmath.ncdf(-ww)))
    p = {"loc": torch.full_like(k, loc), "scale": torch.full_like(k, scale)}
    got = L.IndependentLogNormal().expected_excess(p, k)
    keep = np.asarray(ref) > (1e-30 if dtype == F32 else 1e-290)
    assert _rel(got[torch.from_numpy(keep)], list(np.asarray(ref)[keep])) < tol
    # k <= 0: the mean minus k.
    zero = L.IndependentLogNormal().expected_excess(p, torch.zeros_like(k))
    torch.testing.assert_close(zero, torch.full_like(k, float(mean)), rtol=1e-5, atol=0)


@pytest.mark.parametrize("dtype", [F64, F32])
def test_lognormal_tail_means_never_underflow(dtype: torch.dtype) -> None:
    head = L.IndependentLogNormal()
    p = {"loc": torch.tensor([-30.0], dtype=dtype), "scale": torch.tensor([3.0], dtype=dtype)}
    for level in (1e-6, 0.5, 1 - 1e-6):
        mpmath.mp.dps = 40
        z = mpmath.sqrt(2) * mpmath.erfinv(2 * mpmath.mpf(level) - 1)
        mean = mpmath.exp(-30 + mpmath.mpf(9) / 2)
        upper = mean * mpmath.ncdf(3 - z) / (1 - mpmath.mpf(level))
        lower = mean * mpmath.ncdf(z - 3) / level
        assert _rel(head.upper_cvar(p, level), [float(upper)]) < 2e-5
        assert _rel(head.lower_cvar(p, level), [float(lower)]) < 2e-5


@pytest.mark.parametrize("df", [0.05, 0.5, 1.0, 2.5, 19.99, 20.0, 39.9, 40.0, 1e3, 1e8])
def test_student_t_entropy_constant(df: float) -> None:
    mpmath.mp.dps = 40
    nu = mpmath.mpf(df)
    half = mpmath.mpf(1) / 2
    ref = (nu + 1) / 2 * (mpmath.digamma((nu + 1) / 2) - mpmath.digamma(nu / 2)) + mpmath.log(
        mpmath.sqrt(nu) * mpmath.beta(nu / 2, half)
    )
    assert abs(_math.student_t_entropy_float(df) - float(ref)) < 5e-15 * max(1, abs(float(ref)))


@pytest.mark.parametrize("df", [1.5, 4.0, 30.0])
@pytest.mark.parametrize("dtype", [F64, F32])
def test_student_t_excess(df: float, dtype: torch.dtype) -> None:
    """The two terms cancel by at most a factor of df: float32 keeps 3e-6 * df."""
    mpmath.mp.dps = 40
    nu = mpmath.mpf(df)
    t = torch.linspace(-10, 10, 41, dtype=dtype)
    ref = []
    for v in t.double().tolist():
        x = mpmath.mpf(v)
        tail = mpmath.betainc(nu / 2, 0.5, 0, nu / (nu + x * x), regularized=True) / 2
        survival = tail if x >= 0 else 1 - tail
        dens = mpmath.gamma((nu + 1) / 2) / (mpmath.sqrt(nu * mpmath.pi) * mpmath.gamma(nu / 2))
        dens *= (1 + x * x / nu) ** (-(nu + 1) / 2)
        ref.append(float((nu + x * x) / (nu - 1) * dens - x * survival))
    head = L.IndependentStudentT(df=df)
    p = {"loc": torch.zeros_like(t), "scale": torch.ones_like(t)}
    tol = 1e-12 if dtype == F64 else 3e-6 * df
    assert _rel(head.expected_excess(p, t), ref) < tol


def _quantile_mean(ppf, lo: float, hi: float) -> float:
    """``(1 / (hi - lo)) int_lo^hi Q(u) du`` by mpmath quadrature, split at the median."""
    mpmath.mp.dps = 40
    lo, hi = mpmath.mpf(lo), mpmath.mpf(hi)
    points = [lo, hi] if not lo < 0.5 < hi else [lo, mpmath.mpf(1) / 2, hi]

    def inner(u: mpmath.mpf) -> mpmath.mpf:
        # The nodes next to the ends round to Q = +-inf, at a negligible weight.
        v = ppf(u) if 0 < u < 1 else mpmath.mpf(0)
        return v if mpmath.isfinite(v) else mpmath.mpf(0)

    return float(mpmath.quad(inner, points) / (hi - lo))


@pytest.mark.parametrize(
    ("name", "ppf"),
    [
        ("IndependentNormal", lambda u: mpmath.sqrt(2) * mpmath.erfinv(2 * u - 1)),
        ("IndependentLaplace", lambda u: -mpmath.sign(u - 0.5) * mpmath.log(1 - 2 * abs(u - 0.5))),
        ("IndependentLogistic", lambda u: mpmath.log(u / (1 - u))),
        ("IndependentGumbel", lambda u: -mpmath.log(-mpmath.log(u))),
    ],
)
@pytest.mark.parametrize("level", [1e-6, 0.01, 0.4, 0.5, 0.6, 0.99, 1 - 1e-6])
def test_location_scale_tail_constants(name: str, ppf, level: float) -> None:
    head = getattr(L, name)()
    p = {"loc": torch.tensor([0.0], dtype=F64), "scale": torch.tensor([1.0], dtype=F64)}
    # In units of the scale: near the median a tail mean of a symmetric family is near 0.
    upper = _quantile_mean(ppf, level, 1)
    lower = _quantile_mean(ppf, 0, level)
    assert abs(float(head.upper_cvar(p, level)) - upper) < 1e-12 * max(1, abs(upper))
    assert abs(float(head.lower_cvar(p, level)) - lower) < 1e-12 * max(1, abs(lower))


@pytest.mark.parametrize("k", [1e-6, 1e-3, 0.7, 3.3, 9.99, 10.0, 47.0, 1e4, 1e8])
@pytest.mark.parametrize(("dtype", "tol"), [(F64, 1e-12), (F32, 2e-7)])
def test_gamma_entropy(k: float, dtype: torch.dtype, tol: float) -> None:
    """Absolute in nats, relative to max(1, |h|), at every concentration."""
    mpmath.mp.dps = 40
    kk = mpmath.mpf(float(torch.tensor(k, dtype=dtype)))
    ref = float(kk + mpmath.log(0.5) + mpmath.loggamma(kk) + (1 - kk) * mpmath.digamma(kk))
    p = {"concentration": torch.tensor([k], dtype=dtype), "scale": torch.tensor([0.5], dtype=dtype)}
    got = float(L.IndependentGamma().entropy(p))
    assert abs(got - ref) <= tol * max(1.0, abs(ref))


def _dirichlet_entropy_mp(alpha: list[float]) -> float:
    a = [mpmath.mpf(v) for v in alpha]
    s, k = sum(a), len(a)
    log_b = sum(mpmath.loggamma(v) for v in a) - mpmath.loggamma(s)
    return float(log_b + (s - k) * mpmath.digamma(s) - sum((v - 1) * mpmath.digamma(v) for v in a))


_SHAPES = [1e-6, 1e-3, 0.1, 1.0, 3.0, 50.0, 1e3, 1e6, 1e9]


@pytest.mark.parametrize(("dtype", "tol"), [(F64, 1e-12), (F32, 4e-7)])
def test_beta_and_dirichlet_entropy(dtype: torch.dtype, tol: float) -> None:
    """Shapes from 1e-6 to 1e9, absolute in nats relative to max(1, |h|), against mpmath."""
    mpmath.mp.dps = 40
    pairs = [(a, b) for a in _SHAPES for b in _SHAPES]
    phi = torch.tensor([a + b for a, b in pairs], dtype=dtype)
    mu = torch.tensor([a / (a + b) for a, b in pairs], dtype=dtype)
    head = L.IndependentBeta()
    p = {"proportion": mu, "concentration": phi}
    a, b = head._shapes(p)  # the shapes the head sees, rounded to dtype
    got = head.entropy(p).double()
    for i in range(len(pairs)):
        if float(a[i]) == 0 or float(b[i]) == 0:
            continue  # proportion rounded to 0 or 1: closer than min_positive, never served
        ref = _dirichlet_entropy_mp([float(a[i]), float(b[i])])
        assert abs(float(got[i]) - ref) <= tol * max(1.0, abs(ref)), pairs[i]
    rows = [[0.3, 2.0, 40.0], [1e-3, 1e-3, 1e-3, 1e-3], [1e6, 2e6, 3.0, 0.01], [100.0] * 10]
    for row in rows:
        alpha = torch.tensor(row, dtype=dtype)
        ref = _dirichlet_entropy_mp(alpha.double().tolist())
        got_d = float(L.Dirichlet(event_shape=len(row)).entropy({"concentration": alpha}))
        assert abs(got_d - ref) <= tol * max(1.0, abs(ref)), row


@pytest.mark.parametrize("d_scale", [1.0, 1e-3, 1e-6])
@pytest.mark.parametrize(("dtype", "tol"), [(F64, 5e-14), (F32, 1e-5)])
def test_low_rank_normal_entropy_ill_conditioned(
    d_scale: float, dtype: torch.dtype, tol: float
) -> None:
    """A small diagonal and nearly parallel factor columns, against an mpmath determinant.

    torch's own entropy fails in float32 there: its Cholesky factor of the capacitance
    matrix forms ``W' D^-2 W``, which squares the condition number.
    """
    mpmath.mp.dps = 50
    g = torch.Generator().manual_seed(0)
    w = torch.randn(8, 6, 3, generator=g, dtype=F64)
    w[..., 2] = w[..., 1] + 1e-3 * w[..., 2]
    d = d_scale * torch.exp(torch.randn(8, 6, generator=g, dtype=F64))
    w, d = w.to(dtype), d.to(dtype)
    p = {"loc": torch.zeros(8, 6, dtype=dtype), "cov_factor": w, "scale_diag": d}
    got = L.MultivariateNormalLowRank(event_shape=6, rank=3).entropy(p)
    for i in range(8):
        wm = mpmath.matrix(w[i].double().tolist())
        cov = wm * wm.T + mpmath.diag([mpmath.mpf(v) ** 2 for v in d[i].double().tolist()])
        ref = float(mpmath.log(mpmath.det(cov)) / 2 + 3 * (1 + mpmath.log(2 * mpmath.pi)))
        assert abs(float(got[i]) - ref) <= tol * max(1.0, abs(ref))


@pytest.mark.parametrize("df", [0.3, 1.0, 2.5, 7.0, 39.9, 40.0, 300.0, 1e4, 1e7])
@pytest.mark.parametrize("n", [1, 2, 3, 10, 31])
def test_multivariate_student_t_entropy_constant(df: float, n: int) -> None:
    """``n = 1`` is the univariate constant; the Stirling form from ``df = 40``."""
    mpmath.mp.dps = 40
    nu, e = mpmath.mpf(df), mpmath.mpf(n)
    ref = float(
        (nu + e) / 2 * (mpmath.digamma((nu + e) / 2) - mpmath.digamma(nu / 2))
        + e / 2 * mpmath.log(nu * mpmath.pi)
        + mpmath.loggamma(nu / 2)
        - mpmath.loggamma((nu + e) / 2)
    )
    got = _math.multivariate_student_t_entropy_float(df, n)
    assert abs(got - ref) < 2e-15 * max(1, abs(ref))
    if n == 1:
        assert got == pytest.approx(_math.student_t_entropy_float(df), rel=1e-14, abs=1e-14)


@pytest.mark.parametrize(("dtype", "tol"), [(F64, 5e-13), (F32, 1.5e-7)])
def test_learned_df_entropy(dtype: torch.dtype, tol: float) -> None:
    """Over the range of the learned ``df``, ``(2, 1000)``, against mpmath."""
    mpmath.mp.dps = 40
    dfs = [2.000001, 2.1, 3.0, 5.0, 9.99, 10.0, 19.9, 20.0, 47.0, 300.0, 999.9]
    df = torch.tensor(dfs, dtype=dtype)
    p = {"loc": torch.zeros_like(df), "scale": torch.full_like(df, 0.5), "df": df}
    got = L.IndependentStudentTLearnedDf()._entropy(p)
    for i, v in enumerate(df.tolist()):
        nu = mpmath.mpf(v)
        ref = float(
            (nu + 1) / 2 * (mpmath.digamma((nu + 1) / 2) - mpmath.digamma(nu / 2))
            + mpmath.log(mpmath.sqrt(nu) * mpmath.beta(nu / 2, 0.5) / 2)
        )
        assert abs(float(got[i]) - ref) <= tol * max(1.0, abs(ref)), v


TAIL_LEVELS = (1e-6, 1e-3, 0.05, 0.5, 0.95, 0.999, 1 - 1e-6)


def _floor(dtype: torch.dtype) -> float:
    """The smallest reference value that is a normal float of ``dtype``, with margin."""
    return 1e-36 if dtype == F32 else 1e-300


@pytest.mark.parametrize("c", [0.05, 0.3, 1.0, 2.5, 100.0, 1e4, 1e6])
@pytest.mark.parametrize(("dtype", "tol"), [(F64, 2e-12), (F32, 2e-5)])
def test_weibull_excess_and_tails(c: float, dtype: torch.dtype, tol: float) -> None:
    """``scale Gamma(1 + a) Q(a, u)`` and the tails at Python levels, against mpmath."""
    mpmath.mp.dps = 50
    head = L.IndependentWeibull()
    a = 1 / mpmath.mpf(c)
    # Thresholds at u = (k / scale)^c from the bulk to far in the tail, rounded to dtype
    # first: the reference takes the threshold the head sees.
    u = [1e-6, 1e-2, 0.3, 1.0, 2.0, 5.0, 30.0, 200.0]
    k = torch.tensor([v ** (1 / c) for v in u], dtype=dtype)
    ref = [float(a * mpmath.gammainc(a, mpmath.mpf(kk) ** c, mpmath.inf)) for kk in k.tolist()]
    keep = [_floor(dtype) < r < 1e300 for r in ref]
    p = {"scale": torch.ones_like(k), "concentration": torch.full_like(k, c)}
    got = head.expected_excess(p, k)[torch.tensor(keep)]
    assert _rel(got, [r for r, kp in zip(ref, keep, strict=True) if kp]) < tol
    one = {"scale": torch.ones(1, dtype=dtype), "concentration": torch.full((1,), c, dtype=dtype)}
    for level in TAIL_LEVELS:
        ua = -mpmath.log1p(-mpmath.mpf(level))
        up = float(mpmath.gammainc(1 + a, ua, mpmath.inf) / (1 - mpmath.mpf(level)))
        lo = float(mpmath.gammainc(1 + a, 0, ua) / mpmath.mpf(level))
        for got_t, r in ((head.upper_cvar(one, level), up), (head.lower_cvar(one, level), lo)):
            if r > _floor(dtype):
                assert _rel(got_t, [r]) < tol, (level, r)


def _gamma_q(a: float, x: object) -> object:
    with mpmath.workdps(90):
        return +mpmath.gammainc(a, x, mpmath.inf, regularized=True)


@pytest.mark.parametrize("a", [1e-3, 0.05, 0.5, 3.0, 30.0, 299.0, 300.0, 3e3, 1e5, 1e7])
@pytest.mark.parametrize("dtype", [F64, F32])
def test_gamma_excess(a: float, dtype: torch.dtype) -> None:
    """Below, inside and beyond the band ``a + c sqrt(a) + 1``, against mpmath.

    float32 reaches 2e-4 at ``a = 1e5``, from the error of ``log Q`` far in the tail
    (Temme's expansion, 3e-5 of ``|log Q|``); below ``a = 300``, 5e-5.
    """
    mpmath.mp.dps = 50
    tol = 3e-12 if dtype == F64 else (5e-5 if a < 300 else 2e-4)
    sa = max(math.sqrt(a), 0.3)
    z = (-8, -2, -0.3, 0, 0.9, 1.1, 1.99, 2.01, 2.49, 2.51, 3, 6, 30, 1000)
    x = torch.tensor([v for v in (a + t * sa for t in z) if v > 0] + [a * 1e-6], dtype=dtype)
    ref = [
        float(a * _gamma_q(a + 1, mpmath.mpf(v)) - v * _gamma_q(a, mpmath.mpf(v)))
        for v in x.tolist()
    ]
    keep = torch.tensor([r > _floor(dtype) for r in ref])
    p = {"concentration": torch.full_like(x, a), "scale": torch.ones_like(x)}
    got = L.IndependentGamma().expected_excess(p, x)
    assert _rel(got[keep], [r for r, kp in zip(ref, keep.tolist(), strict=True) if kp]) < tol
    # k <= 0: the mean minus k.
    zero = L.IndependentGamma().expected_excess(p, -torch.ones_like(x))
    torch.testing.assert_close(zero, torch.full_like(x, a + 1), rtol=1e-6, atol=0)


@pytest.mark.parametrize("a", [1e-3, 0.5, 3.0, 299.0, 300.0, 1e5])
@pytest.mark.parametrize(("dtype", "tol"), [(F64, 3e-14), (F32, 8e-5)])
def test_gamma_tail_means(a: float, dtype: torch.dtype, tol: float) -> None:
    """Both tails at levels far out, where the float32 quantile alone misses the tail mass.

    The reference is the integral of ``y f(y)`` over the tail beyond the exact quantile.
    """
    mpmath.mp.dps = 50
    head = L.IndependentGamma()
    p = {"concentration": torch.full((1,), a, dtype=dtype), "scale": torch.ones(1, dtype=dtype)}
    p64 = {k: v.double() for k, v in p.items()}
    for level in TAIL_LEVELS:
        t = mpmath.log(float(head.quantile(p64, level)))
        if not mpmath.isfinite(t):  # the quantile underflows float64 (a = 1e-3, 1e-6)
            continue
        for _ in range(40):  # Newton in log y, on the smaller tail
            y = mpmath.exp(t)
            f = mpmath.exp(-y + a * t - mpmath.loggamma(a))
            if level > 0.5:
                g = _gamma_q(a, y) - (1 - mpmath.mpf(level))
                step = -g / f
            else:
                g = mpmath.gammainc(a, 0, y, regularized=True) - mpmath.mpf(level)
                step = g / f
            t -= step
            if abs(step) < mpmath.mpf(10) ** -40:
                break
        q = mpmath.exp(t)
        upper = a * _gamma_q(a + 1, q) / (1 - mpmath.mpf(level))
        lower = (a - (1 - mpmath.mpf(level)) * upper) / mpmath.mpf(level)  # the mean identity
        for got, r in ((head.upper_cvar(p, level), upper), (head.lower_cvar(p, level), lower)):
            if float(r) > _floor(dtype):
                assert _rel(got, [float(r)]) < tol, (level, float(r))


@pytest.mark.parametrize("dtype", [F64, F32])
@pytest.mark.parametrize("name", ["IndependentGamma", "IndependentWeibull"])
def test_positive_excess_gradients_are_finite(name: str, dtype: torch.dtype) -> None:
    """From below the support to far beyond the mean; the slope in ``k`` is ``-P(Y > k)``."""
    head = getattr(L, name)()
    k = torch.tensor([-3.0, 0.0, 1e-30, 1e-3, 0.5, 1.0, 2.0, 30.0, 1e6], dtype=dtype)
    k = k.requires_grad_()
    first = torch.full((9,), 2.0, dtype=dtype, requires_grad=True)
    second = torch.full((9,), 1.5, dtype=dtype, requires_grad=True)
    names = list(head.param_specs())
    p = {names[0]: first, names[1]: second}
    out = head.expected_excess(p, k)
    assert torch.isfinite(out).all() and (out >= 0).all()
    out.sum().backward()
    for g in (k.grad, first.grad, second.grad):
        assert torch.isfinite(g).all()
    survival = 1 - head.cdf(p, k.detach().clamp(min=0))
    torch.testing.assert_close(k.grad, -survival, rtol=1e-4, atol=1e-6)


# --------------------------------------------------- truncated, censored and skew heads

# (low, high, loc, scale): the bulk, one bound far below loc, an interval 20 standard
# deviations in a tail, narrow intervals near and far, one below the median, a wide scale.
_TRUNCATED = [
    (0.0, None, 0.0, 1.0),
    (0.0, None, -8.0, 1.0),
    (0.0, None, -30.0, 1.0),
    (-1.0, 2.5, 0.3, 0.7),
    (5.0, 5.001, 0.0, 1.0),
    (-5e-5, 5e-5, 0.0, 1.0),
    (20.0, 20.002, 0.0, 1.0),
    (3.0, 9.0, 0.0, 1.0),
    (None, 0.0, 12.0, 1.0),
    (-1.0, 1.0, 0.0, 30.0),
]


def _normal_mass(a, b):
    """``Phi(b) - Phi(a)`` in mpmath, from the tail on the side of the interval."""
    return mpmath.ncdf(-a) - mpmath.ncdf(-b) if a >= 0 else mpmath.ncdf(b) - mpmath.ncdf(a)


def _bounds_mp(low, high, loc, scale):
    lo = mpmath.mpf(low) if low is not None else -mpmath.inf
    hi = mpmath.mpf(high) if high is not None else mpmath.inf
    return lo, hi, (lo - loc) / scale, (hi - loc) / scale


@pytest.mark.parametrize(("dtype", "tol_h", "tol_e"), [(F64, 1e-13, 1e-11), (F32, 5e-7, 5e-5)])
def test_truncated_normal_entropy_and_excess(dtype, tol_h, tol_e) -> None:
    mpmath.mp.dps = 50
    for low, high, m, s in _TRUNCATED:
        head = L.IndependentTruncatedNormal(low=low, high=high)
        p = {"loc": torch.tensor([m] * 3, dtype=dtype), "scale": torch.tensor([s] * 3, dtype=dtype)}
        loc, scale = mpmath.mpf(float(p["loc"][0])), mpmath.mpf(float(p["scale"][0]))
        lo, hi, a, b = _bounds_mp(low, high, loc, scale)
        z = _normal_mass(a, b)
        pa = a * mpmath.npdf(a) if mpmath.isfinite(a) else 0
        pb = b * mpmath.npdf(b) if mpmath.isfinite(b) else 0
        h = mpmath.log(mpmath.sqrt(2 * mpmath.pi * mpmath.e) * scale * z) + (pa - pb) / (2 * z)
        got = float(head.entropy(p)[0])
        assert abs(got - float(h)) <= tol_h * max(1.0, abs(float(h))), (low, high, m, s)
        k = head.quantiles(p, (0.01, 0.5, 0.99))[0]
        for kk, e in zip(k.tolist(), head.expected_excess(p, k).tolist(), strict=True):
            c = min(max((mpmath.mpf(kk) - loc) / scale, a), b)
            top = mpmath.npdf(b) if mpmath.isfinite(b) else 0
            ref = scale * ((mpmath.npdf(c) - top) - c * _normal_mass(c, b)) / z
            assert abs(e - float(ref)) <= tol_e * float(ref), (low, high, m, s, kk)


@pytest.mark.parametrize(("dtype", "tol"), [(F64, 1e-11), (F32, 5e-5)])
def test_censored_normal_excess(dtype, tol) -> None:
    """The latent survival function integrated from ``max(k, low)`` to ``high``."""
    mpmath.mp.dps = 50
    for low, high, m, s in [
        (0.0, None, 0.0, 1.0),
        (0.0, None, 8.0, 1.0),
        (-1.0, 2.5, 0.3, 0.7),
        (-1.0, 1.0, 0.0, 30.0),
        (None, 0.0, 5.0, 1.0),
        (2.0, 2.001, 0.0, 1.0),
    ]:
        head = L.IndependentCensoredNormal(low=low, high=high)
        k = torch.tensor([m - 3 * s, m - 0.5 * s, m, m + 0.5 * s, m + 3 * s], dtype=dtype)
        p = {"loc": torch.full((5,), m, dtype=dtype), "scale": torch.full((5,), s, dtype=dtype)}
        loc, scale = mpmath.mpf(m), mpmath.mpf(s)
        lo, hi, _, b = _bounds_mp(low, high, loc, scale)
        for kk, e in zip(k.tolist(), head.expected_excess(p, k).tolist(), strict=True):
            start = max(mpmath.mpf(kk), lo)
            c = (start - loc) / scale
            inner = 0 if c >= b else mpmath.quad(lambda t: mpmath.ncdf(-t), [c, b])
            ref = scale * inner + (lo - kk if lo > kk else 0)
            assert abs(e - float(ref)) <= tol * float(ref), (low, high, m, s, kk)


def _skew_t_excess(x, g, nu):
    c = 2 * g / (1 + g * g)
    norm = mpmath.gamma((nu + 1) / 2) / (mpmath.gamma(nu / 2) * mpmath.sqrt(nu * mpmath.pi))

    def density(z):
        u = z / g if z >= 0 else z * g
        return c * norm * (1 + u * u / nu) ** (-(nu + 1) / 2)

    points = [x] + [v for v in (0, x + 1, x + 10) if v > x] + [mpmath.inf]
    return mpmath.quad(lambda z: (z - x) * density(z), sorted(set(points[:-1])) + [mpmath.inf])


@pytest.mark.parametrize("dtype", [F64, F32])
@pytest.mark.parametrize("df", [1.5, 4.0, 30.0])
def test_skew_student_t_entropy_and_excess(df: float, dtype: torch.dtype) -> None:
    """Both sides of loc for asymmetries from 0.1 to 10; the deficit is the mirror.

    The tolerance is that of the Student's t excess, which it uses above loc.
    """
    mpmath.mp.dps = 40
    tol = 1e-11 if dtype == F64 else 3e-6 * df
    head = L.IndependentSkewStudentT(df=df)
    xs = [-20.0, -3.0, -0.5, -1e-4, 0.0, 1e-4, 0.5, 3.0, 20.0]
    # 1e-3 and 1e3: the far side's A(w) / g^2 dominates the excess (the export test's raw
    # outputs of 40 reach them).
    for g in (1e-3, 0.1, 0.7, 1.0, 3.0, 10.0, 1e3):
        p = {
            "loc": torch.zeros(9, dtype=dtype),
            "scale": torch.ones(9, dtype=dtype),
            "asymmetry": torch.full((9,), g, dtype=dtype),
        }
        k = torch.tensor(xs, dtype=dtype)
        excess = head.expected_excess(p, k).tolist()
        deficit = head._expected_deficit(p, k).tolist()
        gm, nu = mpmath.mpf(g), mpmath.mpf(df)
        for x, e, d in zip(xs, excess, deficit, strict=True):
            for got, ref in (
                (e, _skew_t_excess(mpmath.mpf(x), gm, nu)),
                (d, _skew_t_excess(-mpmath.mpf(x), 1 / gm, nu)),
            ):
                if (x / g if x >= 0 else -x * g) > 10:
                    continue  # the range of test_student_t_excess, whose excess it uses
                assert abs(got - float(ref)) <= tol * float(ref), (df, g, x)
        h_t = _math.student_t_entropy_float(df)
        ref_h = math.log((1 + g * g) / (2 * g)) + h_t
        assert abs(float(head.entropy(p)[0]) - ref_h) <= 1e-6 * max(1.0, abs(ref_h))


def _beta_excess_mp(a, b, k):
    """``E[(X - k)+] = mu I_{1-k}(b, a + 1) - k I_{1-k}(b, a)`` in mpmath."""
    if k <= 0:
        return a / (a + b) - k
    mu, kc = a / (a + b), 1 - k
    return mu * mpmath.betainc(b, a + 1, 0, kc, regularized=True) - k * mpmath.betainc(
        b, a, 0, kc, regularized=True
    )


@pytest.mark.parametrize(
    ("dtype", "tol_tail", "tol_excess"), [(F64, 1e-9, 1e-9), (F32, 1e-4, 2e-3)]
)
def test_beta_excess_and_tails(dtype, tol_tail, tol_excess) -> None:
    """Levels 0.01 to 0.99, proportions 0.02 to 0.999, concentrations 0.3 to 500.

    The references are Rockafellar and Uryasev at the float64 quantile, which is
    stationary there; the lower one as ``mu I_y(a + 1, b) / level - y (I_y(a, b) / level
    - 1)``, since ``1 - y`` needs hundreds of digits where ``y`` is 1e-216.
    """
    mpmath.mp.dps = 40
    head = L.IndependentBeta()
    for mu, phi in [(m, f) for m in (0.02, 0.3, 0.5, 0.9, 0.999) for f in (0.3, 2.0, 50.0, 500.0)]:
        p = {
            "proportion": torch.tensor([mu], dtype=dtype),
            "concentration": torch.tensor([phi], dtype=dtype),
        }
        p64 = {k: v.double() for k, v in p.items()}
        m, f = (mpmath.mpf(float(p[n])) for n in ("proportion", "concentration"))
        a, b = m * f, (1 - m) * f
        for level in (0.01, 0.05, 0.5, 0.95, 0.99):
            q = float(head.quantile(p64, level))
            if q < torch.finfo(dtype).tiny:
                continue  # the quantile and its tail lie below every float
            qm = mpmath.mpf(q)
            upper = qm + _beta_excess_mp(a, b, qm) / (1 - mpmath.mpf(level))
            lower = m * mpmath.betainc(a + 1, b, 0, qm, regularized=True) / level - qm * (
                mpmath.betainc(a, b, 0, qm, regularized=True) / level - 1
            )
            for got, ref in (
                (head.upper_cvar(p, level), upper),
                (head.lower_cvar(p, level), lower),
            ):
                assert abs(float(got) - float(ref)) <= tol_tail * float(ref), (mu, phi, level)
            k = torch.tensor([q], dtype=dtype)
            kq = mpmath.mpf(float(k))
            pairs = (
                (head.expected_excess(p, k), _beta_excess_mp(a, b, kq)),
                (head._expected_deficit(p, k), _beta_excess_mp(b, a, 1 - kq)),
            )
            for got, ref in pairs:
                if ref > 1e-30:
                    assert abs(float(got) - float(ref)) <= tol_excess * float(ref), (mu, phi, level)


# ---------------------------------------------------------------- count heads (design 0045)


def _betainc_mp(a, b, x) -> mpmath.mpf:
    """``I_x(a, b)`` from the side below the mean, by its positive series.

    ``mpmath.betainc`` stops converging for shapes near 1e4; ``2F1(a + b, 1; a + 1; x)``
    has term ratios below 1 on that side.
    """
    a, b, x = mpmath.mpf(a), mpmath.mpf(b), mpmath.mpf(x)
    if x <= 0 or x >= 1:
        return mpmath.mpf(0) if x <= 0 else mpmath.mpf(1)

    def side(a, b, x):
        log = a * mpmath.log(x) + b * mpmath.log1p(-x) - mpmath.log(a)
        log -= mpmath.loggamma(a) + mpmath.loggamma(b) - mpmath.loggamma(a + b)
        return mpmath.exp(log) * mpmath.hyp2f1(a + b, 1, a + 1, x, maxterms=10**6)

    return side(a, b, x) if x <= a / (a + b) else 1 - side(b, a, 1 - x)


def _nb_tails_mp(mu: float, r: float, k: float) -> tuple[mpmath.mpf, mpmath.mpf]:
    """``E[(Y - k)+]`` and ``E[(k - Y)+]`` of the negative binomial head in mpmath.

    From ``y p(y) = mu p'(y - 1)``, ``p'`` the head with ``concentration + 1``: the
    excess is ``mu P(Y' >= n) - k P(Y >= n + 1)``, ``n = floor(k)``, each tail an
    incomplete beta function; 40 digits cover the cancellation.
    """
    mu_, r_, k_ = mpmath.mpf(mu), mpmath.mpf(r), mpmath.mpf(k)
    prob = r_ / (mu_ + r_)

    def cdf(m: int, rr: mpmath.mpf) -> mpmath.mpf:
        return _betainc_mp(rr, m + 1, prob) if m >= 0 else mpmath.mpf(0)

    if k < 0:
        return mu_ - k_, mpmath.mpf(0)
    n = math.floor(k)
    excess = mu_ * (1 - cdf(n - 1, r_ + 1)) - k_ * (1 - cdf(n, r_))
    deficit = k_ * cdf(n, r_) - mu_ * cdf(n - 1, r_ + 1)
    return excess, deficit


def _binomial_tails_mp(n: int, s: float, k: float) -> tuple[mpmath.mpf, mpmath.mpf]:
    """The same for the binomial head, from ``y p(y) = n s p'(y - 1)``, ``p'`` of ``n - 1``."""
    s_, k_ = mpmath.mpf(s), mpmath.mpf(k)

    def cdf(m: int, nn: int) -> mpmath.mpf:
        if m < 0:
            return mpmath.mpf(0)
        if m >= nn:
            return mpmath.mpf(1)
        return _betainc_mp(nn - m, m + 1, 1 - s_)

    m, mean = math.floor(k), n * s_
    excess = mean * (1 - cdf(m - 1, n - 1)) - k_ * (1 - cdf(m, n))
    deficit = k_ * cdf(m, n) - mean * cdf(m - 1, n - 1)
    return excess, deficit


def test_count_tail_identities_against_sums() -> None:
    """The shifted-index identities of the references, against the sums they replace."""
    mpmath.mp.dps = 40
    mu, r = 30.0, 0.7
    rm = mpmath.mpf(r)  # y + r in mpmath: in Python floats it rounds every term
    prob = rm / (mu + rm)

    def nb_pmf(y: int) -> mpmath.mpf:
        log = mpmath.loggamma(y + rm) - mpmath.loggamma(y + 1) - mpmath.loggamma(rm)
        return mpmath.exp(log + r * mpmath.log(prob) + y * mpmath.log(1 - prob))

    for kf in (0.4, 7.0, 55.4):
        excess, deficit = _nb_tails_mp(mu, r, kf)
        top, k = math.floor(kf) + 1, mpmath.mpf(kf)
        assert abs(excess / mpmath.fsum((y - k) * nb_pmf(y) for y in range(top, 4000)) - 1) < 1e-25
        assert abs(deficit / mpmath.fsum((k - y) * nb_pmf(y) for y in range(top)) - 1) < 1e-25
    n, s = 40, mpmath.mpf(0.03)
    for kf in (0.4, 1.0, 5.4):
        excess, deficit = _binomial_tails_mp(n, 0.03, kf)
        pmf = [mpmath.binomial(n, y) * s**y * (1 - s) ** (n - y) for y in range(n + 1)]
        top, k = math.floor(kf) + 1, mpmath.mpf(kf)
        assert abs(excess / mpmath.fsum((y - k) * pmf[y] for y in range(top, n + 1)) - 1) < 1e-25
        assert abs(deficit / mpmath.fsum((k - y) * pmf[y] for y in range(top)) - 1) < 1e-25


# Measured in design 0045: levels from 1e-4 to 1 - 1e-4, every grid point below.
_COUNT_TOLERANCES = {
    # dtype: (excess at quantiles, tail means)
    F64: (1e-11, 1e-11),
    F32: (5e-3, 3e-4),
}


def _check_count_head(head, params, ppf, reference, grid, dtype) -> None:
    tol_excess, tol_tail = _COUNT_TOLERANCES[dtype]
    mpmath.mp.dps = 40
    for point in grid:
        p = params(point, dtype)
        for level in (1e-4, 0.05, 0.5, 0.95, 1 - 1e-4):
            q = float(ppf(point, level))
            excess, deficit = reference(point, q)
            upper = q + excess / (1 - mpmath.mpf(level))
            lower = q - deficit / mpmath.mpf(level)
            k = torch.tensor([q], dtype=dtype)
            for got, ref, tol in (
                (head.expected_excess(p, k), excess, tol_excess),
                (head.upper_cvar(p, level), upper, tol_tail),
                (head.lower_cvar(p, level), lower, tol_tail),
            ):
                if ref > 1e-30:
                    err = abs(float(got[0]) - float(ref)) / float(ref)
                    assert err <= tol, (point, level, err)


@pytest.mark.parametrize("dtype", [F64, F32])
def test_negative_binomial_tails(dtype: torch.dtype) -> None:
    """Excess and tail means of the negative binomial head against mpmath.

    Means from 0.05 to 1e4 and concentrations from 0.05 (a spike at 0 far below the
    upper quantiles, where the lower tail mean of Rockafellar and Uryasev would cancel)
    to 300.
    """
    from scipy import stats

    _check_count_head(
        L.IndependentNegativeBinomial(),
        lambda pt, dt: {
            "rate": torch.tensor([pt[0]], dtype=dt),
            "concentration": torch.tensor([pt[1]], dtype=dt),
        },
        lambda pt, level: stats.nbinom.ppf(level, pt[1], pt[1] / (pt[0] + pt[1])),
        lambda pt, q: _nb_tails_mp(pt[0], pt[1], q),
        [(mu, r) for mu in (0.05, 30.0, 1e4) for r in (0.05, 5.0, 300.0)],
        dtype,
    )


@pytest.mark.parametrize("dtype", [F64, F32])
def test_binomial_tails(dtype: torch.dtype) -> None:
    """Excess and tail means of the binomial head against mpmath, up to 1e4 trials."""
    from scipy import stats

    _check_count_head(
        L.IndependentBinomial(),
        lambda pt, dt: {
            "logits": torch.tensor([math.log(pt[1]) - math.log1p(-pt[1])], dtype=dt),
            "total_count": torch.tensor([float(pt[0])], dtype=dt),
        },
        lambda pt, level: stats.binom.ppf(level, pt[0], pt[1]),
        lambda pt, q: _binomial_tails_mp(pt[0], pt[1], q),
        [(n, s) for n in (1, 40, 10**4) for s in (1e-4, 0.5, 0.97)],
        dtype,
    )


@pytest.mark.parametrize("dtype", [F64, F32])
def test_zero_inflated_negative_binomial_tails(dtype: torch.dtype) -> None:
    """The gate adds its zeros: the excess is the base's times ``1 - pi``."""
    from scipy import stats

    def ppf(pt, level):
        mu, r, pi = pt
        return 0.0 if level <= pi else stats.nbinom.ppf((level - pi) / (1 - pi), r, r / (mu + r))

    def reference(pt, q):
        mu, r, pi = pt
        excess, deficit = _nb_tails_mp(mu, r, q)
        return (1 - pi) * excess, pi * q + (1 - pi) * deficit

    _check_count_head(
        L.IndependentZeroInflatedNegativeBinomial(),
        lambda pt, dt: {
            "rate": torch.tensor([pt[0]], dtype=dt),
            "concentration": torch.tensor([pt[1]], dtype=dt),
            "gate_logits": torch.tensor([math.log(pt[2] / (1 - pt[2]))], dtype=dt),
        },
        ppf,
        reference,
        [(mu, r, pi) for mu in (1.0, 1e4) for r in (0.05, 5.0) for pi in (0.1, 0.6)],
        dtype,
    )


# ---------------------------------------------------------------- Johnson SU (design 0045)


def _jsu_tail_mp(gamma: float, delta: float, z: mpmath.mpf, upper: bool) -> mpmath.mpf:
    """``E[sinh((Z - gamma) / delta); Z > z]`` (``Z < z`` below) in mpmath, closed form.

    ``E[exp(c Z); Z > z] = exp(c^2 / 2) Q(z - c)``; 80 digits cover the cancellation of
    the two terms for a large ``delta``.
    """
    g, c = mpmath.mpf(gamma), 1 / mpmath.mpf(delta)

    def side(x: mpmath.mpf) -> mpmath.mpf:
        tail = mpmath.erfc(x / mpmath.sqrt(2)) / 2
        return tail if upper else 1 - tail

    return (
        mpmath.exp(c * c / 2)
        / 2
        * (mpmath.exp(-g * c) * side(z - c) - mpmath.exp(g * c) * side(z + c))
    )


_JSU_GRID = [(g, d) for g in (-3.0, 0.0, 0.7, 4.0) for d in (0.08, 0.15, 0.3, 1.0, 5.0, 100.0, 1e4)]


def _jsu(gamma: float, delta: float, dtype: torch.dtype) -> dict[str, torch.Tensor]:
    return {
        "loc": torch.zeros(1, dtype=dtype),
        "scale": torch.ones(1, dtype=dtype),
        "skewness": torch.tensor([gamma], dtype=dtype),
        "tailweight": torch.tensor([delta], dtype=dtype),
    }


@pytest.mark.parametrize(("dtype", "tol", "tol_heavy"), [(F64, 1e-14, 3e-13), (F32, 5e-6, 1e-4)])
def test_johnson_su_tail_means(dtype: torch.dtype, tol: float, tol_heavy: float) -> None:
    """Both tail means against mpmath, from ``tailweight`` 0.08 (heavy) to 1e4 (normal).

    Error relative to ``|value| + stddev``: a light-tailed head has a stddev of
    ``scale / tailweight``, far below ``scale``, and the closed form of the two
    exponential tails would cancel there. For ``tailweight <= 1`` also relative to the
    value, which Rockafellar and Uryasev's formula would lose where a heavy tail puts
    the quantile far from the tail mean.
    """
    mpmath.mp.dps = 80
    head = L.IndependentJohnsonSU()
    for gamma, delta in _JSU_GRID:
        p = _jsu(gamma, delta, dtype)
        w = mpmath.exp(1 / mpmath.mpf(delta) ** 2)
        sd = float(mpmath.sqrt((w - 1) * (w * mpmath.cosh(2 * gamma / mpmath.mpf(delta)) + 1) / 2))
        for level in (1e-4, 0.05, 0.5, 0.95, 1 - 1e-4):
            z = mpmath.sqrt(2) * mpmath.erfinv(2 * mpmath.mpf(level) - 1)
            for upper in (True, False):
                mass = 1 - mpmath.mpf(level) if upper else mpmath.mpf(level)
                ref = float(_jsu_tail_mp(gamma, delta, z, upper) / mass)
                if abs(ref) > torch.finfo(dtype).max / 1e3:
                    continue
                got = float((head.upper_cvar if upper else head.lower_cvar)(p, level)[0])
                err = abs(got - ref) / (abs(ref) + sd)
                assert err <= tol, (gamma, delta, level, upper, got, ref)
                if delta <= 1:
                    assert abs(got - ref) <= tol_heavy * abs(ref), (gamma, delta, level, upper)


@pytest.mark.parametrize(("dtype", "tol"), [(F64, 2e-13), (F32, 2e-5)])
def test_johnson_su_excess_and_deficit(dtype: torch.dtype, tol: float) -> None:
    """``E[(Y - k)+]`` and ``E[(k - Y)+]`` against mpmath, relative, from ``k = -1e6`` to 1e8."""
    mpmath.mp.dps = 80
    head = L.IndependentJohnsonSU()
    info = torch.finfo(dtype)
    for gamma, delta in _JSU_GRID:
        p = _jsu(gamma, delta, dtype)
        for k in (-1e6, -30.0, -1.0, -1e-3, 0.0, 0.2, 3.0, 50.0, 1e8):
            k_mp = mpmath.mpf(k)
            # The deficit is the excess of the mirror -Y, Johnson SU with -skewness.
            z_up = gamma + delta * mpmath.asinh(k_mp)
            z_down = -gamma + delta * mpmath.asinh(-k_mp)
            excess = (
                _jsu_tail_mp(gamma, delta, z_up, True)
                - k_mp * mpmath.erfc(z_up / mpmath.sqrt(2)) / 2
            )
            deficit = (
                _jsu_tail_mp(-gamma, delta, z_down, True)
                + k_mp * mpmath.erfc(z_down / mpmath.sqrt(2)) / 2
            )
            kk = torch.tensor([k], dtype=dtype)
            for got, ref in (
                (head.expected_excess(p, kk), excess),
                (head._expected_deficit(p, kk), deficit),
            ):
                if not 1e3 * info.tiny < ref < info.max / 1e3:
                    continue
                assert abs(float(got[0]) / float(ref) - 1) <= tol, (gamma, delta, k, got, ref)


@pytest.mark.parametrize("export", ["export_onnx", "export_pt2"])
def test_johnson_su_tails_are_not_served(tmp_path, export: str) -> None:
    """The exporters refuse the tails, which the head computes in PyTorch (design 0045)."""
    head = L.IndependentJohnsonSU()
    model = nn.Sequential(nn.Linear(4, head.input_size), head)
    for tails in ({"upper_cvar": (0.9,)}, {"lower_cvar": (0.1,)}):
        with pytest.raises(ValueError, match="does not serve its conditional values at risk"):
            getattr(kleros.serving, export)(model, torch.randn(8, 4), tmp_path / "m", **tails)
    p = model(torch.randn(8, 4))
    assert torch.isfinite(head.upper_cvar(p, 0.9)).all()


@pytest.mark.parametrize("dtype", [F32, F64])
def test_johnson_su_tails_beyond_the_float_range(dtype: torch.dtype) -> None:
    """A tail mean beyond the float range is inf of its sign, with finite gradients."""
    head = L.IndependentJohnsonSU()
    gamma = torch.tensor([0.0, 30.0, -30.0, 0.0, 0.0], dtype=dtype)
    delta = torch.tensor([1e-6, 1e-6, 0.05, 1e5, 0.3], dtype=dtype)
    p = {
        "loc": torch.zeros(5, dtype=dtype, requires_grad=True),
        "scale": torch.ones(5, dtype=dtype, requires_grad=True),
        "skewness": gamma.requires_grad_(),
        "tailweight": delta.requires_grad_(),
    }
    for level in (1e-6, 0.5, 1 - 1e-6):
        upper, lower = head.upper_cvar(p, level), head.lower_cvar(p, level)
        assert not torch.isnan(upper).any() and not torch.isnan(lower).any()
        assert upper[0] == torch.inf and lower[0] == -torch.inf
        assert torch.isfinite(upper[3:]).all() and torch.isfinite(lower[3:]).all()
        grads = torch.autograd.grad((upper + lower).sum(), list(p.values()))
        assert all(torch.isfinite(g).all() for g in grads)


# ---------------------------------------------------------------- learned df (design 0045)


def _t_tail_mean_mp(nu: mpmath.mpf, level: float, upper: bool) -> mpmath.mpf:
    """The standard Student's t tail mean ``(nu + t^2) / (nu - 1) f(t) / (1 - q)``."""
    from scipy import stats

    q = mpmath.mpf(level)

    def tail(t: mpmath.mpf) -> mpmath.mpf:
        return mpmath.betainc(nu / 2, 0.5, 0, nu / (nu + t * t), regularized=True) / 2

    def pdf(t: mpmath.mpf) -> mpmath.mpf:
        log = mpmath.loggamma((nu + 1) / 2) - mpmath.loggamma(nu / 2)
        return mpmath.exp(log - (nu + 1) / 2 * mpmath.log1p(t * t / nu)) / mpmath.sqrt(
            nu * mpmath.pi
        )

    t = mpmath.mpf(stats.t.ppf(level, float(nu)))
    for _ in range(6):  # Newton from scipy's quantile
        t -= ((1 - tail(t) if t > 0 else tail(t)) - q) / pdf(t)
    spread = (nu + t * t) / (nu - 1) * pdf(t)
    return spread / (1 - q) if upper else -spread / q


@pytest.mark.parametrize(("dtype", "tol", "tol_grad"), [(F64, 1e-12, 1e-8), (F32, 3e-7, 5e-4)])
def test_learned_df_tail_means_and_their_gradient_in_df(
    dtype: torch.dtype, tol: float, tol_grad: float
) -> None:
    """Tail means against mpmath, and their derivative in ``df``, which the quantiles lack.

    The derivative comes from ``t + E[(T - t)+] / (1 - q)`` at the quantile ``t``
    (Rockafellar and Uryasev: its derivative in ``t`` vanishes there).
    """
    from kleros.layers.heads.student_t_learned_df import raw_from_df

    mpmath.mp.dps = 30
    for df in (2.1, 5.0, 30.0, 999.0):
        head = L.IndependentStudentTLearnedDf(event_shape=1).to(dtype)
        with torch.no_grad():
            head.df_raw.fill_(raw_from_df(df))
        nu = mpmath.mpf(float(head.df.detach()))
        (dnu,) = torch.autograd.grad(head.df.sum(), head.df_raw)
        for level in (1e-4, 0.05, 0.5, 0.95, 1 - 1e-4):
            for upper in (True, False):
                p = head(torch.zeros(1, head.input_size, dtype=dtype))
                scale = float(p["scale"][0, 0])
                got = (head.upper_cvar if upper else head.lower_cvar)(p, level)
                ref = scale * _t_tail_mean_mp(nu, level, upper)
                value = float(got.detach())
                assert abs(value - float(ref)) <= tol * abs(float(ref)), (df, level, upper)
                (grad,) = torch.autograd.grad(got.sum(), head.df_raw)
                slope = scale * mpmath.diff(
                    lambda n, q=level, u=upper: _t_tail_mean_mp(n, q, u), nu
                )
                expected = float(slope) * float(dnu)
                assert abs(float(grad) - expected) <= tol_grad * abs(expected), (df, level, upper)


def test_learned_df_excess_against_the_fixed_df_head() -> None:
    """At a given ``df`` the excess and deficit are those of :class:`IndependentStudentT`."""
    head = L.IndependentStudentTLearnedDf(event_shape=3).double()
    df = float(head.df.detach()[0])
    fixed = L.IndependentStudentT(event_shape=3, df=df)
    p = head(torch.randn(6, head.input_size, dtype=F64, generator=torch.Generator().manual_seed(0)))
    k = torch.tensor([-40.0, -1.0, 0.0, 1e-4, 2.0, 1e6], dtype=F64)[:, None].expand(6, 3)
    q = {"loc": p["loc"], "scale": p["scale"]}
    torch.testing.assert_close(
        head.expected_excess(p, k), fixed.expected_excess(q, k), rtol=1e-12, atol=1e-14
    )
    torch.testing.assert_close(
        head._expected_deficit(p, k), fixed._expected_deficit(q, k), rtol=1e-12, atol=1e-14
    )


# ---------------------------------------------------------------- copula entropy (design 0045)


def _copula_params(marginal: dict[str, torch.Tensor], seed: int) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    return {
        **marginal,
        "cov_factor": torch.randn(4, 3, 2, generator=g, dtype=F64),
        "scale_diag": torch.rand(4, 3, generator=g, dtype=F64) + 0.1,
    }


def _normalised(
    p: dict[str, torch.Tensor], sigma: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The low-rank factors of ``diag(sigma) C diag(sigma)``, ``C`` the copula's correlation."""
    w, d = p["cov_factor"], p["scale_diag"]
    norm = torch.sqrt((w * w).sum(-1) + d * d)
    return sigma[..., None] * w / norm[..., None], sigma * d / norm


def test_gaussian_copula_entropy_of_normal_marginals_is_the_joint_normal() -> None:
    """With normal marginals the Gaussian copula is the multivariate normal head."""
    marginal = L.IndependentNormal(event_shape=3)
    head = L.GaussianCopulaLowRank(marginal=marginal, rank=2)
    sigma = torch.tensor([0.3, 2.0, 7.0], dtype=F64).expand(4, 3)
    p = _copula_params({"loc": torch.zeros(4, 3, dtype=F64), "scale": sigma}, 0)
    w, d = _normalised(p, sigma)
    joint = L.MultivariateNormalLowRank(event_shape=3, rank=2)
    expected = joint.entropy({"loc": p["loc"], "cov_factor": w, "scale_diag": d})
    torch.testing.assert_close(head.entropy(p), expected, rtol=1e-12, atol=1e-12)
    assert "entropy" in head.supported_summaries()


def test_student_t_copula_entropy_of_t_marginals_is_the_joint_t() -> None:
    """With Student's t marginals of its ``df`` the t copula is the multivariate t head.

    Its constant ``H_E(df) - E H_1(df)`` is not 0 for an identity correlation: -0.110
    for ``df = 3`` and ``E = 3``.
    """
    for df in (3.0, 10.0, 1e4):
        marginal = L.IndependentStudentT(event_shape=3, df=df)
        head = L.StudentTCopulaLowRank(marginal=marginal, df=df, rank=2)
        sigma = torch.tensor([0.3, 2.0, 7.0], dtype=F64).expand(4, 3)
        p = _copula_params({"loc": torch.zeros(4, 3, dtype=F64), "scale": sigma}, 1)
        w, d = _normalised(p, sigma)
        joint = L.MultivariateStudentTLowRank(event_shape=3, df=df, rank=2)
        expected = joint.entropy({"loc": p["loc"], "cov_factor": w, "scale_diag": d})
        torch.testing.assert_close(head.entropy(p), expected, rtol=1e-12, atol=1e-12)
    mpmath.mp.dps = 30
    nu, e = mpmath.mpf(3), 3

    def h(n: int) -> mpmath.mpf:
        return (
            (nu + n) / 2 * (mpmath.digamma((nu + n) / 2) - mpmath.digamma(nu / 2))
            + n / 2 * mpmath.log(nu * mpmath.pi)
            + mpmath.loggamma(nu / 2)
            - mpmath.loggamma((nu + n) / 2)
        )

    const = float(h(e) - e * h(1))
    assert abs(const + 0.110) < 1e-3
    head = L.StudentTCopulaLowRank(marginal=L.IndependentGamma(event_shape=3), df=3.0, rank=1)
    p = {
        "concentration": torch.ones(1, 3, dtype=F64),
        "scale": torch.ones(1, 3, dtype=F64),
        "cov_factor": torch.zeros(1, 3, 1, dtype=F64),
        "scale_diag": torch.ones(1, 3, dtype=F64),
    }
    independent = L.IndependentGamma(event_shape=3).entropy(
        {"concentration": p["concentration"], "scale": p["scale"]}
    )
    torch.testing.assert_close(head.entropy(p), independent.sum(-1) + const, rtol=0, atol=1e-13)


@pytest.mark.parametrize("copula", ["gaussian", "student_t"])
def test_copula_entropy_against_samples(copula: str) -> None:
    """Gamma marginals: the closed form is ``-E[log p(Y)]`` within 4 standard errors."""
    marginal = L.IndependentGamma(event_shape=3)
    if copula == "gaussian":
        head = L.GaussianCopulaLowRank(marginal=marginal, rank=1)
    else:
        head = L.StudentTCopulaLowRank(marginal=marginal, df=3.0, rank=1)
    p = {
        "concentration": torch.tensor([[0.7, 2.0, 9.0]], dtype=F64),
        "scale": torch.tensor([[1.0, 0.5, 3.0]], dtype=F64),
        "cov_factor": torch.tensor([[[1.0], [0.8], [-0.6]]], dtype=F64),
        "scale_diag": torch.tensor([[0.5, 0.7, 0.9]], dtype=F64),
    }
    g = torch.Generator().manual_seed(0)
    y = head.sample(p, (200_000,), generator=g)
    lp = head.log_prob({k: v.expand((200_000,) + v.shape) for k, v in p.items()}, y)
    estimate, se = -float(lp.mean()), float(lp.std()) / math.sqrt(lp.numel())
    assert abs(float(head.entropy(p)[0]) - estimate) < 4 * se


def test_dirichlet_and_zoib_tails_are_their_parts() -> None:
    """The Dirichlet marginals are betas; the zero-one-inflated beta adds its atoms."""
    alpha = torch.tensor([[0.7, 2.0, 5.0]], dtype=F64)
    head = L.Dirichlet(event_shape=3)
    beta = L.IndependentBeta(event_shape=3)
    total = alpha.sum(-1, keepdim=True)
    pb = {"proportion": alpha / total, "concentration": total.expand(1, 3)}
    for level in (0.05, 0.95):
        for name in ("upper_cvar", "lower_cvar"):
            torch.testing.assert_close(
                getattr(head, name)({"concentration": alpha}, level), getattr(beta, name)(pb, level)
            )
    zoib = L.IndependentZeroOneInflatedBeta()
    gates = torch.tensor([[0.1, 0.6, 0.3]], dtype=F64)
    pz = {
        "gate_logits": gates.log(),
        "proportion": torch.tensor([0.4], dtype=F64),
        "concentration": torch.tensor([3.0], dtype=F64),
    }
    one = L.IndependentBeta()
    pb1 = {"proportion": pz["proportion"], "concentration": pz["concentration"]}
    for k in (-0.5, 0.2, 0.7, 1.5):
        kt = torch.tensor([k], dtype=F64)
        want = 0.3 * max(1 - k, 0) + 0.1 * max(-k, 0) + 0.6 * one.expected_excess(pb1, kt)
        torch.testing.assert_close(zoib.expected_excess(pz, kt), want)


@pytest.mark.parametrize("dtype", [F64, F32])
@pytest.mark.parametrize("name", ["IndependentTruncatedNormal", "IndependentCensoredNormal"])
def test_bounded_normal_excess_gradients_are_finite(name: str, dtype: torch.dtype) -> None:
    """Thresholds below, at, inside and beyond the bounds; the slope is ``-P(Y > k)``."""
    head = getattr(L, name)(low=-1.0, high=2.0)
    k = torch.tensor([-3.0, -1.0, -0.5, 0.0, 0.5, 2.0, 5.0], dtype=dtype, requires_grad=True)
    loc = torch.full((7,), 0.3, dtype=dtype, requires_grad=True)
    scale = torch.full((7,), 0.8, dtype=dtype, requires_grad=True)
    out = head.expected_excess({"loc": loc, "scale": scale}, k)
    out.sum().backward()
    for v in (k.grad, loc.grad, scale.grad):
        assert torch.isfinite(v).all()
    inside = (k > -1.0) & (k < 2.0)
    survival = 1 - head.cdf({"loc": loc, "scale": scale}, k.detach())
    torch.testing.assert_close(k.grad[inside], -survival[inside], rtol=1e-4, atol=1e-6)


# One-sided, far in a tail and narrow: an infinite bound or a mass that underflows sits in
# a branch not taken, where inf * 0 would make the gradient nan.
_BOUNDS = [
    {"low": 0.0},
    {"high": 1.0},
    {"low": 5.0},
    {"high": -30.0},
    {"low": -1.0, "high": 2.0},
    {"low": 3.0, "high": 3.001},
]


@pytest.mark.parametrize("dtype", [F64, F32])
@pytest.mark.parametrize("bounds", _BOUNDS, ids=str)
@pytest.mark.parametrize("name", ["IndependentTruncatedNormal", "IndependentCensoredNormal"])
def test_bounded_normal_tail_and_entropy_gradients_are_finite(
    name: str, bounds: dict[str, float], dtype: torch.dtype
) -> None:
    """Excess, deficit, both tails and the entropy, at the bulk, far off and narrow scales."""
    head = getattr(L, name)(**bounds)
    loc = torch.tensor([0.3, -8.0, 40.0, 3.0], dtype=dtype, requires_grad=True)
    scale = torch.tensor([0.7, 1.0, 2.0, 1e-3], dtype=dtype, requires_grad=True)
    p = {"loc": loc, "scale": scale}
    k = head.quantile({"loc": loc.detach(), "scale": scale.detach()}, 0.3)
    calls = [
        lambda: head.expected_excess(p, k),
        lambda: head.expected_excess(p, k - 50),
        lambda: head.upper_cvar(p, 0.9),
        lambda: head.lower_cvar(p, 0.1),
    ]
    if head.has_entropy:
        calls.append(lambda: head.entropy(p))
    for call in calls:
        loc.grad = scale.grad = None
        out = call()
        out.sum().backward()
        assert torch.isfinite(out).all()
        assert torch.isfinite(loc.grad).all() and torch.isfinite(scale.grad).all()


# ------------------------------------------------------------------------ counts


def _discrete_laplace_excess(s1, s2, k):
    """``sum_{y > k} (y - k) P(Y = y)`` in mpmath, the negative part term by term."""
    s1, s2, k = (mpmath.mpf(v) for v in (s1, s2, k))
    z = 1 + s1 + s2
    p1, p2 = s1 / (1 + s1), s2 / (1 + s2)
    if k >= -1:
        j = mpmath.floor(k) + 1
        return p1**j * (1 + s1) * (j - k + s1) / z
    m_top = int(mpmath.ceil(-k)) - 1
    neg = mpmath.nsum(lambda m: (-k - m) * p2**m, [1, m_top])
    return ((1 + s1) * (s1 - k) + neg) / z


@pytest.mark.parametrize(("dtype", "tol"), [(F64, 1e-13), (F32, 1e-5)])
def test_discrete_laplace_excess_and_entropy(dtype, tol) -> None:
    """Rates from 1e-3 to 1e4 on both sides; thresholds from -3e4 to 3e4."""
    mpmath.mp.dps = 50
    head = L.IndependentDiscreteLaplace()
    ks = [-3e4, -500.5, -40.0, -33.5, -31.2, -5.5, -1.0, -0.5, 0.0, 0.3, 4.0, 30.7, 3e4]
    rates = (1e-3, 0.3, 2.0, 50.0, 1e4)
    for s1, s2 in [(a, b) for a in rates for b in rates]:
        p = {
            "rate_pos": torch.full((len(ks),), s1, dtype=dtype),
            "rate_neg": torch.full((len(ks),), s2, dtype=dtype),
        }
        k = torch.tensor(ks, dtype=dtype)
        ex, de = head.expected_excess(p, k).tolist(), head._expected_deficit(p, k).tolist()
        pairs = zip(ks, ex, de, strict=True)
        for kk, e, d in pairs:
            for got, ref in (
                (e, _discrete_laplace_excess(s1, s2, kk)),
                (d, _discrete_laplace_excess(s2, s1, -kk)),
            ):
                if ref > 1e-30:
                    assert abs(got - float(ref)) <= tol * float(ref), (s1, s2, kk)
        z = 1 + mpmath.mpf(s1) + mpmath.mpf(s2)
        h = mpmath.log(z) + sum(
            s * (1 + s) * mpmath.log(1 + 1 / s) / z for s in (mpmath.mpf(s1), mpmath.mpf(s2))
        )
        got = float(head.entropy({n: v[:1] for n, v in p.items()}))
        assert abs(got - float(h)) <= 1e-6 * max(1.0, abs(float(h)))


def _poisson_excess(rate, k):
    rate, k = mpmath.mpf(rate), mpmath.mpf(k)
    if k < 0:
        return rate - k
    j = int(mpmath.floor(k)) + 1
    pmf = mpmath.exp((j - 1) * mpmath.log(rate) - rate - mpmath.loggamma(j))
    return (rate - k) * mpmath.gammainc(j, 0, rate, regularized=True) + rate * pmf


@pytest.mark.parametrize(("dtype", "tol"), [(F64, 1e-10), (F32, 1e-4)])
@pytest.mark.parametrize("rate", [1e-3, 0.7, 5.0, 60.0, 1e3])
def test_poisson_excess(rate: float, dtype, tol) -> None:
    """From 8 standard deviations below the rate to 15 above, between and at counts."""
    mpmath.mp.dps = 50
    head = L.IndependentPoisson()
    sd = math.sqrt(rate)
    ks = sorted(
        {-2.0, 0.0, 0.5, 1.0, 2.5}
        | {max(0.0, round(rate + z * sd, 1)) for z in (-8, -4, -1.5, -0.2, 0.3, 1.5, 4, 8, 15)}
    )
    p = {"rate": torch.full((len(ks),), rate, dtype=dtype)}
    k = torch.tensor(ks, dtype=dtype)
    for kk, e, d in zip(
        k.tolist(),
        head.expected_excess(p, k).tolist(),
        head._expected_deficit(p, k).tolist(),
        strict=True,
    ):
        ref = _poisson_excess(rate, kk)
        if ref > 1e-30:
            assert abs(e - float(ref)) <= tol * float(ref), kk
        # E[(k - Y)+] = k - rate + E[(Y - k)+], in mpmath where nothing cancels.
        ref_d = kk - mpmath.mpf(rate) + ref
        if ref_d > 1e-30:
            assert abs(d - float(ref_d)) <= tol * float(ref_d), kk


def test_poisson_excess_large_rate_float32() -> None:
    """A rate of 1e5: 4 standard deviations above, the cdf's error amplified (Notes)."""
    mpmath.mp.dps = 50
    head = L.IndependentPoisson()
    k = torch.tensor([1e5 + 4 * 316.2], dtype=F32)
    got = float(head.expected_excess({"rate": torch.tensor([1e5])}, k))
    ref = float(_poisson_excess(1e5, float(k)))
    assert abs(got - ref) <= 2e-3 * ref


@pytest.mark.parametrize("dtype", [F64, F32])
def test_beta_and_gamma_gradients_are_finite_where_the_quantile_underflows(
    dtype: torch.dtype,
) -> None:
    """Shapes from 5e-5 (a quantile below the smallest float) to 1e3 (a mass that does).

    The quantile and the conditional values at risk built on it backpropagate without
    nan; the gamma tail means stay at or above 0.
    """
    mu, phi = torch.meshgrid(
        torch.tensor([1e-3, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 0.999], dtype=dtype),
        torch.tensor([0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 20.0, 100.0, 1e3], dtype=dtype),
        indexing="ij",
    )
    k = torch.tensor([0.01, 0.03, 0.05, 0.1, 0.3, 1.0, 10.0, 1e4], dtype=dtype)
    cases = [
        (L.IndependentBeta(), {"proportion": mu.flatten(), "concentration": phi.flatten()}),
        (L.IndependentGamma(), {"concentration": k, "scale": torch.ones_like(k)}),
    ]
    for head, base in cases:
        for level in (1e-3, 0.01, 0.1, 0.25):
            for call in ("quantile", "lower_cvar", "upper_cvar"):
                p = {n: v.clone().requires_grad_() for n, v in base.items()}
                arg = 1 - level if call == "upper_cvar" else level
                out = getattr(head, call)(p, arg)
                out.sum().backward()
                for name, v in p.items():
                    assert torch.isfinite(v.grad).all(), (type(head).__name__, call, level, name)
                if call == "lower_cvar":
                    assert (out >= 0).all(), (type(head).__name__, level)


def test_incomplete_functions_have_finite_gradients_at_their_ends() -> None:
    """At 0, below the smallest normal number and at 1, values unchanged and no nan."""
    tiny = torch.finfo(F32).tiny
    x = torch.tensor([0.0, 1e-44, tiny / 4, 1e-30, 0.3, 1.0], dtype=F32)
    a = torch.full_like(x, 0.05, requires_grad=True)
    b = torch.full_like(x, 2.0, requires_grad=True)
    v = _math.betainc(a, b, x, 1 - x)
    assert v[0] == 0 and v[-1] == 1
    v.sum().backward()
    assert torch.isfinite(a.grad).all() and torch.isfinite(b.grad).all()
    k = torch.full_like(x, 0.05, requires_grad=True)
    g = _math.gammainc(k, x)
    assert g[0] == 0
    g.sum().backward()
    assert torch.isfinite(k.grad).all()
    ref = [float(mpmath.gammainc(0.05, 0, float(t), regularized=True)) for t in x[1:]]
    assert _rel(g[1:].detach(), ref) < 1e-4


@pytest.mark.parametrize(("dtype", "tol"), [(F64, 1e-10), (F32, 1e-4)])
@pytest.mark.parametrize("a", [1e-3, 0.1, 1.0, 3.5, 30.0, 299.0, 1e3])
def test_gamma_deficit(a: float, dtype, tol) -> None:
    """``E[(x - X)+] = x P(a, x) - a P(a + 1, x)`` in mpmath, from 1e-6 of the mean on."""
    from kleros.layers.heads.gamma import gamma_deficit

    mpmath.mp.dps = 80
    sd = math.sqrt(a)
    xs = [a * 1e-6, a * 1e-2, a * 0.3, a - 8 * sd, a - 3 * sd, a - sd, a, a + 3 * sd]
    xs = [x for x in xs if x > 0]
    x = torch.tensor(xs, dtype=dtype)
    got = gamma_deficit(torch.full_like(x, a), x).tolist()
    for xv, g in zip(x.tolist(), got, strict=True):
        am, xm = mpmath.mpf(a), mpmath.mpf(xv)
        ref = xm * mpmath.gammainc(am, 0, xm, regularized=True) - am * mpmath.gammainc(
            am + 1, 0, xm, regularized=True
        )
        if ref > (1e-280 if dtype == F64 else 1e-30):
            assert abs(g - float(ref)) <= tol * float(ref), xv


@pytest.mark.parametrize(("dtype", "tol"), [(F64, 1e-10), (F32, 1e-4)])
@pytest.mark.parametrize("s", [0.05, 0.5, 0.99, 1.0, 2.0, 5.0])
def test_lognormal_deficit(s: float, dtype, tol) -> None:
    """``k Phi(w) - M Phi(w - s)`` in mpmath, on both sides of the median and far out."""
    mpmath.mp.dps = 60
    head = L.IndependentLogNormal()
    ws = [-30.0, -8.0, -2.0, -0.3, 0.0, 0.2 * s, 0.5 * s, 0.9 * s, s, 1.5 * s, 3.0, 8.0, 30.0]
    ws = [w for w in ws if abs(0.3 + w * s) < 60]  # k finite in float32
    k = torch.tensor([math.exp(0.3 + w * s) for w in ws], dtype=dtype)
    p = {"loc": torch.full_like(k, 0.3), "scale": torch.full_like(k, s)}
    got = head._expected_deficit(p, k).tolist()
    loc, sm = mpmath.mpf(float(p["loc"][0])), mpmath.mpf(float(p["scale"][0]))
    for kv, g in zip(k.tolist(), got, strict=True):
        w = (mpmath.log(kv) - loc) / sm
        ref = kv * mpmath.ncdf(w) - mpmath.exp(loc + sm * sm / 2) * mpmath.ncdf(w - sm)
        if ref > (1e-280 if dtype == F64 else 1e-30):
            assert abs(g - float(ref)) <= tol * float(ref), kv


def test_hurdle_and_copula_tails_are_their_parts() -> None:
    """The gate's atom plus the base, and the copula's marginal, as the parts give them."""
    torch.manual_seed(0)
    head = L.IndependentHurdleGamma(event_shape=3)
    p = head(torch.randn(4, head.input_size, dtype=F64))
    base = L.IndependentGamma(event_shape=3)
    bp = {"concentration": p["concentration"], "scale": p["scale"]}
    pi = torch.sigmoid(p["gate_logits"])
    for k in (torch.full((4, 3), -0.5, dtype=F64), base.quantile(bp, 0.7)):
        want = pi * torch.relu(-k) + (1 - pi) * base.expected_excess(bp, k)
        torch.testing.assert_close(head.expected_excess(p, k), want, rtol=1e-12, atol=0)
    marginal = L.IndependentGamma(event_shape=3)
    copula = L.GaussianCopulaLowRank(marginal=marginal, rank=1)
    assert copula.has_cvar
    cp = copula(torch.randn(4, copula.input_size, dtype=F64))
    mp = {"concentration": cp["concentration"], "scale": cp["scale"]}
    torch.testing.assert_close(copula.upper_cvar(cp, 0.9), marginal.upper_cvar(mp, 0.9))
    assert not L.GaussianCopulaLowRank(marginal=L.IndependentCauchy(event_shape=3), rank=1).has_cvar


def test_logistic_excess_keeps_the_exponential_beyond_20() -> None:
    """softplus(21) = 21 + log1p(exp(-21)); F.softplus drops the second term from 20 on."""
    head = L.IndependentLogistic()
    p = {"loc": torch.tensor([0.0], dtype=F64), "scale": torch.tensor([1.0], dtype=F64)}
    got = float(head.expected_excess(p, torch.tensor([-21.0], dtype=F64))) - 21
    assert abs(got - math.log1p(math.exp(-21))) <= 1e-5 * math.exp(-21)


def test_asymmetric_laplace_tails_are_exponential() -> None:
    """Beyond loc on its side, each tail is exponential: the CVaR is the quantile plus s."""
    head = L.IndependentAsymmetricLaplace()
    p = {k: torch.tensor([v], dtype=F64) for k, v in (("loc", 1.0), ("scale", 2.0))}
    p["asymmetry"] = torch.tensor([3.0], dtype=F64)
    p0 = 9 / 10  # kappa^2 / (1 + kappa^2): the mass below loc
    q = head.quantile(p, 0.99)
    torch.testing.assert_close(head.upper_cvar(p, 0.99), q + 2.0 / 3.0)
    q = head.quantile(p, 0.05)
    assert 0.05 < p0
    torch.testing.assert_close(head.lower_cvar(p, 0.05), q - 2.0 * 3.0)


# ---------------------------------------------------------------- errors and summaries


def test_errors_name_the_estimate_from_samples() -> None:
    head = L.IndependentTweedie(power=1.5)  # neither closed form, by decision (§9.17)
    p = {"rate": torch.tensor([2.0]), "event_rate": torch.tensor([3.0])}
    with pytest.raises(NotImplementedError, match=r"has_entropy is False.*log_prob\(p, z\)"):
        head.entropy(p)
    with pytest.raises(NotImplementedError, match=r"has_cvar is False.*clamp\(min=0\)"):
        head.expected_excess(p, torch.tensor([1.0]))
    with pytest.raises(NotImplementedError, match=r"q \+ \(z - q\)"):
        head.upper_cvar(p, 0.9)
    with pytest.raises(NotImplementedError, match=r"q - \(q - z\)"):
        head.lower_cvar(p, 0.1)


def test_no_mean_no_tail_risk() -> None:
    assert not L.IndependentCauchy.has_cvar
    head = L.IndependentStudentT(df=1.0)
    p = {"loc": torch.zeros(1), "scale": torch.ones(1)}
    with pytest.raises(ValueError, match="no mean for df <= 1"):
        head.upper_cvar(p, 0.9)
    assert torch.isfinite(head.entropy(p)).all()  # the entropy exists for every df
    skew = L.IndependentSkewStudentT(df=1.0)
    p["asymmetry"] = torch.ones(1)
    with pytest.raises(ValueError, match="no mean for df <= 1"):
        skew.lower_cvar(p, 0.1)
    assert torch.isfinite(skew.entropy(p)).all()


def test_one_level_only() -> None:
    head = L.IndependentNormal()
    p = {"loc": torch.zeros(2), "scale": torch.ones(2)}
    for bad in ((0.9, 0.95), [0.9], np.array([0.9, 0.95]), torch.tensor([0.9])):
        with pytest.raises(TypeError, match="takes one level.*got"):
            head.upper_cvar(p, bad)
        with pytest.raises(TypeError, match="takes one level.*got"):
            head.lower_cvar(p, bad)
    for good in (torch.tensor(0.9), np.float64(0.9), np.array(0.9)):
        assert head.upper_cvar(p, good).shape == (2,)


@pytest.mark.parametrize("dtype", [F64, F32])
@pytest.mark.parametrize(
    "name",
    ["IndependentStudentT", "IndependentNormal", "IndependentLaplace", "IndependentLogistic"],
)
def test_excess_gradients_are_finite(name: str, dtype: torch.dtype) -> None:
    """At the threshold loc (where abs has slope 0, and betainc no finite gradient) and far.

    The slope in ``k`` is ``-P(Y > k)``; at ``k = loc`` it is -1/2.
    """
    head = L.IndependentStudentT(df=3.0) if name == "IndependentStudentT" else getattr(L, name)()
    k = torch.tensor([-1e30, -30.0, -1e-9, 0.0, 1e-9, 1.0, 30.0, 1e6], dtype=dtype)
    k = k.requires_grad_()
    loc = torch.zeros(8, dtype=dtype, requires_grad=True)
    scale = torch.full((8,), 0.5, dtype=dtype, requires_grad=True)
    out = head.expected_excess({"loc": loc, "scale": scale}, k)
    assert torch.isfinite(out).all()
    out.sum().backward()
    for g in (k.grad, loc.grad, scale.grad):
        assert torch.isfinite(g).all()
    survival = 1 - head.cdf({"loc": loc, "scale": scale}, k.detach())
    torch.testing.assert_close(k.grad, -survival, rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize("dtype", [F64, F32])
def test_asymmetric_laplace_slopes_at_loc(dtype: torch.dtype) -> None:
    head = L.IndependentAsymmetricLaplace()
    p = {"loc": torch.zeros(1, dtype=dtype), "scale": torch.ones(1, dtype=dtype)}
    p["asymmetry"] = torch.full((1,), 2.0, dtype=dtype)
    k = torch.zeros(1, dtype=dtype, requires_grad=True)
    head.expected_excess(p, k).sum().backward()
    torch.testing.assert_close(k.grad, -(1 - head.cdf(p, k.detach())))
    k.grad = None
    head._expected_deficit(p, k).sum().backward()
    torch.testing.assert_close(k.grad, head.cdf(p, k.detach()))


@pytest.mark.parametrize("level", [0.999, 0.9999999, 1 - 1e-8])
def test_float32_tails_near_one_by_the_default_formula(level: float) -> None:
    """The default (Rockafellar and Uryasev) divides by 1 - level taken in Python."""
    cases = [
        (L.IndependentAsymmetricLaplace(), {"loc": 0.0, "scale": 1.0, "asymmetry": 2.0}),
        (L.IndependentBernoulli(), {"logits": -20.0}),
    ]
    for head, values in cases:
        got = {}
        for dtype in (F32, F64):
            p = {k: torch.tensor([v], dtype=dtype) for k, v in values.items()}
            got[dtype] = float(head.upper_cvar(p, level))
        assert math.isfinite(got[F32])
        assert abs(got[F32] / got[F64] - 1) < 2e-5, (type(head).__name__, got)


def test_level_errors_name_the_method(tmp_path) -> None:
    head = L.IndependentNormal()
    p = {"loc": torch.zeros(1), "scale": torch.ones(1)}
    with pytest.raises(ValueError, match=r"upper_cvar levels must lie in \(0, 1\), got \[1.0\]"):
        head.upper_cvar(p, 1.0)
    with pytest.raises(ValueError, match=r"lower_cvar levels must lie in"):
        head.lower_cvar(p, 0.0)
    model = nn.Sequential(nn.Linear(2, 1), L.IndependentNormal())
    with pytest.raises(TypeError, match=r"upper_cvar takes a sequence of levels.*got 0.95"):
        kleros.serving.export_onnx(model, torch.randn(4, 2), tmp_path / "m.onnx", upper_cvar=0.95)
    with pytest.raises(ValueError, match=r"lower_cvar levels must be distinct"):
        kleros.serving.export_onnx(
            model, torch.randn(4, 2), tmp_path / "m.onnx", lower_cvar=(0.1, 0.1)
        )


def test_delegating_heads_drop_the_entropy_of_their_parts() -> None:
    """A mixture or an ensemble has no entropy; a copula serves its joint one, once."""
    marginal = L.IndependentNormal(event_shape=3)
    member = L.IndependentNormal(event_shape=3)
    for head in (
        L.IndependentMixtureNormal(num_components=2),
        L.EnsembleAverageDistribution(member=member, ensemble_size=2),
    ):
        assert not head.has_entropy and "entropy" not in head.supported_summaries()
    for head in (
        L.GaussianCopulaLowRank(marginal=marginal, rank=1),
        L.StudentTCopulaLowRank(marginal=marginal, df=5.0, rank=1),
    ):
        assert head.has_entropy and head.supported_summaries().count("entropy") == 1


# ---------------------------------------------------------------- serving


def test_export_names_and_levels(tmp_path) -> None:
    pytest.importorskip("onnxscript")
    ort = pytest.importorskip("onnxruntime")
    torch.manual_seed(0)
    head = L.IndependentLogNormal(event_shape=1)
    model = nn.Sequential(nn.Linear(4, head.input_size), head)
    path = tmp_path / "m.onnx"
    kleros.serving.export_onnx(
        model,
        torch.randn(8, 4),
        path,
        summaries=("mean", "entropy"),
        quantiles=(0.5,),
        upper_cvar=(0.95, 0.999),
        lower_cvar=(0.025,),
    )
    import onnx

    model_proto = onnx.load(str(path))
    names = [o.name for o in model_proto.graph.output]
    assert names == ["mean", "entropy", "p50", "upper_cvar95", "upper_cvar99_9", "lower_cvar2_5"]
    meta = json.loads({p.key: p.value for p in model_proto.metadata_props}["kleros"])
    levels = {o["name"]: o.get("level") for o in meta["outputs"]}
    assert levels["upper_cvar99_9"] == 0.999 and levels["lower_cvar2_5"] == 0.025
    assert levels["entropy"] is None
    x = torch.randn(5, 4)
    out = dict(zip(names, ort.InferenceSession(str(path)).run(None, {"x": x.numpy()}), strict=True))
    with torch.no_grad():
        p = model(x)
        want = head.upper_cvar(p, 0.999).numpy()
    np.testing.assert_allclose(out["upper_cvar99_9"], want, rtol=1e-5)


def test_export_refuses_tails_without_a_closed_form(tmp_path) -> None:
    pytest.importorskip("onnxscript")
    head = L.IndependentTweedie(power=1.5)
    model = nn.Sequential(nn.Linear(4, head.input_size), head)
    with pytest.raises(ValueError, match="has_cvar is False"):
        kleros.serving.export_onnx(model, torch.randn(8, 4), tmp_path / "m.onnx", upper_cvar=(0.9,))
    with pytest.raises(ValueError, match="does not support the summary 'entropy'"):
        kleros.serving.export_onnx(
            model, torch.randn(8, 4), tmp_path / "m.onnx", summaries=("entropy",)
        )


@pytest.mark.parametrize("export", ["export_onnx", "export_pt2"])
def test_export_raises_an_infinite_tail_before_tracing(tmp_path, export: str) -> None:
    """The head's own ValueError, not one wrapped by the tracer (SPEC §8.7)."""
    pytest.importorskip("onnxscript")
    for head in (L.IndependentLevy(), L.IndependentStudentT(df=1.0)):
        model = nn.Sequential(nn.Linear(4, head.input_size), head)
        with pytest.raises(ValueError, match="no mean"):
            getattr(kleros.serving, export)(
                model, torch.randn(8, 4), tmp_path / "m", upper_cvar=(0.9,)
            )
    assert not (tmp_path / "m").exists()


def test_lognormal_band_ratio_is_below_0_53() -> None:
    """From s = 1, M(s - w) / M(-w) <= 0.53 for 0 < w < s (SPEC §9.16, the log-normal row).

    The ratio of the two terms of the plain excess and deficit in the band, with ``M`` the
    Mills ratio; its largest value on the grid is about 0.5232.
    """
    from scipy import special

    def mills(x: np.ndarray) -> np.ndarray:
        return special.erfcx(x / math.sqrt(2)) * math.sqrt(math.pi / 2)

    s = np.linspace(1.0, 40.0, 400)[:, None]
    w = s * np.linspace(1e-6, 1 - 1e-6, 2000)[None, :]
    ratio = mills(s - w) / mills(-w)
    assert ratio.max() <= 0.53
    assert ratio.max() > 0.52  # the bound is tight
