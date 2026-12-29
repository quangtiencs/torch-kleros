"""IndependentLogLogistic: the formulas specific to the head, against mpmath.

``test_contract.py`` compares the head with scipy's ``fisk`` at ordinary values; this file
checks tail indices from just above 1 to 1e6, extreme targets and levels, float32, and the
elements whose moments do not exist (design 0031, D2 and D3).
"""

import math
import warnings

import mpmath
import numpy as np
import pytest
import torch

import kleros
from kleros.layers.heads import loglogistic

L = kleros.layers
F32, F64 = torch.float32, torch.float64

# Tail indices from just above 1 (a mean of 1e4 times the scale) and 2 to very concentrated.
BETAS = (1.0001, 1.01, 1.5, 2.0001, 2.5, 3.0, 6.0, 10.0, 100.0, 1e3, 1e4, 1e6)
LEVELS = (1e-6, 1e-3, 0.05, 0.3, 0.5, 0.7, 0.95, 0.999, 1 - 1e-6)
SCALE = 2.0


def _params(beta: float, dtype: torch.dtype) -> dict[str, torch.Tensor]:
    return {
        "scale": torch.tensor([SCALE], dtype=dtype),
        "concentration": torch.tensor([beta], dtype=dtype),
    }


def _ibeta(x: mpmath.mpf, a: mpmath.mpf, b: mpmath.mpf) -> mpmath.mpf:
    return mpmath.betainc(a, b, 0, x, regularized=True)


def _rel(got: torch.Tensor, ref: mpmath.mpf) -> float:
    return abs(float(got) / float(ref) - 1)


@pytest.mark.parametrize(
    ("dtype", "mean_tol", "sd_tol", "tail_tol"),
    [(F64, 4e-15, 2e-15, 1e-14), (F32, 2e-6, 1e-6, 5e-6)],
)
def test_moments_and_tail_means(
    dtype: torch.dtype, mean_tol: float, sd_tol: float, tail_tol: float
) -> None:
    """The mean, the standard deviation and both tail means, relative to mpmath.

    The references take the float value of ``concentration``, so this measures the
    formulas, not the rounding of their input.
    """
    head = L.IndependentLogLogistic()
    with mpmath.workdps(60):
        for beta in BETAS:
            p = _params(beta, dtype)
            b = mpmath.mpf(float(p["concentration"][0]))
            a, s = 1 / b, mpmath.mpf(SCALE)
            mean = s * mpmath.pi * a / mpmath.sin(mpmath.pi * a)
            assert _rel(head.mean(p)[0], mean) < mean_tol, beta
            if b > 2:
                x = mpmath.pi * a
                sd = s * mpmath.sqrt(x * (mpmath.tan(x) - x)) / mpmath.sin(x)
                assert _rel(head.stddev(p)[0], sd) < sd_tol, beta
            for level in LEVELS:
                lv = mpmath.mpf(level)
                upper = mean * _ibeta(1 - lv, 1 - a, 1 + a) / (1 - lv)
                lower = mean * _ibeta(lv, 1 + a, 1 - a) / lv
                assert _rel(head.upper_cvar(p, level)[0], upper) < tail_tol, (beta, level)
                assert _rel(head.lower_cvar(p, level)[0], lower) < tail_tol, (beta, level)


@pytest.mark.parametrize(("dtype", "tol"), [(F64, 1e-12), (F32, 1e-4)])
def test_expected_excess(dtype: torch.dtype, tol: float) -> None:
    """``mean * I_{1-F(k)}(1 - a, a)`` from thresholds far below the scale to far above.

    Just below the median of a concentrated distribution the excess is a hundredth of the
    mean, and ``mean * (1 - I_F(a, 1 - a))`` loses that factor: the bounds are set there.
    Far above, ``1 - F`` underflows and the excess comes from ``log(1 - F)``.
    """
    head = L.IndependentLogLogistic()
    tiny = torch.finfo(dtype).tiny
    with mpmath.workdps(60):
        for beta in BETAS:
            p = _params(beta, dtype)
            b = mpmath.mpf(float(p["concentration"][0]))
            a, s = 1 / b, mpmath.mpf(SCALE)
            mean = s * mpmath.pi * a / mpmath.sin(mpmath.pi * a)
            for z in (1e-30, 1e-8, 1e-3, 0.5, 0.9, 0.99, 1.0, 1.01, 1.1, 2.0, 10.0, 1e3, 1e8):
                k = torch.tensor([SCALE * z], dtype=dtype)
                w = (mpmath.mpf(float(k[0])) / s) ** b
                big_f = w / (1 + w)
                if big_f < 0.5:
                    ref = mean * (1 - _ibeta(big_f, a, 1 - a))
                else:
                    ref = mean * _ibeta(1 / (1 + w), 1 - a, a)
                if ref < 1e3 * tiny:  # below the dtype
                    continue
                assert _rel(head.expected_excess(p, k)[0], ref) < tol, (beta, z)


def test_moments_that_do_not_exist() -> None:
    """``inf`` mean, standard deviation, excess and upper tail (D2).

    The lower tail mean is finite for every ``concentration`` (designs 0033, 0045).
    """
    head = L.IndependentLogLogistic()
    p = {
        "scale": torch.ones(4, dtype=F64),
        "concentration": torch.tensor([0.5, 1.0, 1.5, 2.0], dtype=F64, requires_grad=True),
    }
    mean, sd = head.mean(p), head.stddev(p)
    assert torch.isinf(mean[:2]).all() and torch.isfinite(mean[2:]).all()
    assert torch.isinf(sd).all()
    excess = head.expected_excess(p, torch.ones(4, dtype=F64))
    upper, lower = head.upper_cvar(p, 0.9), head.lower_cvar(p, 0.1)
    assert torch.isinf(excess[:2]).all() and torch.isinf(upper[:2]).all()
    assert torch.isfinite(lower).all()
    # The stand-in keeps the gradient of the missing elements at 0, not NaN.
    (mean[2:].sum() + upper[2:].sum() + excess[2:].sum()).backward()
    grad = p["concentration"].grad
    assert grad is not None and torch.isfinite(grad).all() and grad[0] == 0
    p["concentration"].grad = None
    head.lower_cvar(p, 0.1).sum().backward()
    assert torch.isfinite(p["concentration"].grad).all()


HEAVY = (0.5001, 0.51, 0.6, 0.75, 0.9, 0.99, 0.9999, 1.0)
HEAVIER = (0.5, 0.4999, 1 / 3, 0.25, 0.1, 0.03, 0.01)  # design 0045


@pytest.mark.parametrize(
    ("dtype", "heavy", "tol"),
    [(F64, HEAVY, 2e-14), (F32, HEAVY, 5e-6), (F64, HEAVIER, 1e-13), (F32, HEAVIER, 1e-5)],
)
def test_lower_tail_without_a_mean(
    dtype: torch.dtype, heavy: tuple[float, ...], tol: float
) -> None:
    """``concentration <= 1``: ``scale B_l(1 + a, 1 - a) / l`` against mpmath.

    ``B_l`` is the integral of the quantile function over the scale, finite for
    ``l < 1`` although ``1 - a <= 0`` (designs 0033, 0045); continuous across 1. Values
    beyond the dtype are left out.
    """
    head = L.IndependentLogLogistic()
    tiny, huge = torch.finfo(dtype).tiny, torch.finfo(dtype).max
    with mpmath.workdps(40):
        for beta in heavy:
            p = _params(beta, dtype)
            a = 1 / mpmath.mpf(float(p["concentration"][0]))
            for level in LEVELS:
                lv = mpmath.mpf(level)
                ref = SCALE * mpmath.betainc(1 + a, 1 - a, 0, lv, regularized=False) / lv
                if not 1e3 * tiny < ref < huge / 1e3:
                    continue
                assert _rel(head.lower_cvar(p, level)[0], ref) < tol, (beta, level)
    p = _params(1.0, F64)
    p["concentration"] = torch.tensor([1.0, 1.0 + 1e-9], dtype=F64)
    p["scale"] = torch.full((2,), SCALE, dtype=F64)
    below, above = head.lower_cvar(p, 0.3)
    assert abs(float(above) / float(below) - 1) < 1e-7


@pytest.mark.parametrize(("dtype", "tol"), [(F64, 1e-13), (F32, 3e-6)])
def test_log_density_and_cdf_in_both_tails(dtype: torch.dtype, tol: float) -> None:
    """``log p``, ``log F`` and ``log(1 - F)`` relative to mpmath, for ``|t|`` up to 200."""
    head = L.IndependentLogLogistic()
    y = SCALE * torch.exp(torch.tensor([-50.0, -10.0, -1.0, 0.0, 1.0, 10.0, 50.0], dtype=dtype))
    p = {k: v.expand(7) for k, v in _params(4.0, dtype).items()}
    lp, c = head.log_prob(p, y), head.cdf(p, y)
    with mpmath.workdps(60):
        for i, yi in enumerate(y.tolist()):
            t = 4 * mpmath.log(mpmath.mpf(yi) / SCALE)
            ref_lp = mpmath.log(4 / mpmath.mpf(yi)) - mpmath.log1p(mpmath.exp(t))
            ref_lp -= mpmath.log1p(mpmath.exp(-t))
            assert abs(float(lp[i]) - float(ref_lp)) < tol * max(1.0, abs(float(ref_lp)))
            ref_c = 1 / (1 + mpmath.exp(-t))
            if ref_c > 1e3 * torch.finfo(dtype).tiny:
                assert _rel(c[i], ref_c) < tol


def test_tan_minus_x_on_both_sides_of_its_switch() -> None:
    """The series below x = 1/2 and the difference above agree with mpmath."""
    x = torch.tensor([1e-8, 1e-3, 0.1, 0.4999, 0.5, 0.5001, 0.7, 0.78], dtype=F64)
    got = loglogistic._tan_minus_x(x)
    with mpmath.workdps(50):
        for xi, g in zip(x.tolist(), got.tolist(), strict=True):
            ref = mpmath.tan(mpmath.mpf(xi)) - mpmath.mpf(xi)
            assert abs(g / float(ref) - 1) < 4e-15


def test_quantiles_against_the_closed_form() -> None:
    """``scale (q / (1 - q))^(1/concentration)`` at levels next to 0 and 1, in float32."""
    head = L.IndependentLogLogistic()
    p = _params(0.7, F32)
    levels = (1e-12, 1e-6, 0.5, 1 - 1e-6)
    got = head.quantiles(p, levels)[0]
    for g, q in zip(got.tolist(), levels, strict=True):
        ref = SCALE * math.exp((math.log(q) - math.log1p(-q)) / float(p["concentration"][0]))
        assert abs(g / ref - 1) < 1e-6


def test_is_the_dagum_shape_one_in_scipy() -> None:
    """scipy's Burr III (Dagum) with ``d = 1`` is the log-logistic: densities agree."""
    from scipy import stats

    head = L.IndependentLogLogistic()
    p = _params(2.5, F64)
    y = torch.tensor([0.1, 1.0, 3.0, 30.0], dtype=F64)
    ref = stats.burr.logpdf(y.numpy(), 2.5, 1.0, scale=SCALE)
    np.testing.assert_allclose(head.log_prob({k: v.expand(4) for k, v in p.items()}, y), ref)


def test_geometric_mean_is_the_scale_statistic() -> None:
    """estimate_target_stats_ estimates the median, also where the mean does not exist."""
    g = torch.Generator().manual_seed(0)
    u = torch.rand(20000, 1, generator=g, dtype=torch.float64)
    y = 3.0 * (u / (1 - u)) ** (1 / 0.7)  # concentration 0.7: no mean
    head = kleros.layers.IndependentLogLogistic(event_shape=1).estimate_target_stats_(y)
    geometric = torch.exp(torch.log(y).mean())
    torch.testing.assert_close(head.target_scale, geometric.float().reshape(1))
    # The standard error of mean(log y) is pi / (concentration sqrt(3 n)): 0.018.
    assert abs(float(geometric.log()) - math.log(3.0)) < 4 * math.pi / (0.7 * (3 * 20000) ** 0.5)
    # NLLLoss judges the targets with the same statistic: no warning.
    params = head(torch.zeros(20000, head.input_size))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        kleros.losses.NLLLoss(head)(params, y.float())
    with pytest.raises(ValueError, match="geometric mean of y"):
        head.estimate_target_stats_(torch.ones(4, 1), mask=torch.zeros(4, 1, dtype=torch.bool))
