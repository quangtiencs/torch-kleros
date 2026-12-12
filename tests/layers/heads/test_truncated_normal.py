import numpy as np
import pytest
import torch
from scipy import stats

import kleros

# Intervals that keep a vanishing share of the parent normal, which underflows float32:
# Phi(-15) = 4e-51 and Phi(-40) = 4e-350 (below float64 too), and a narrow one far out.
CASES = [
    (0.0, None, -15.0),
    (0.0, None, -40.0),
    (None, 0.0, 30.0),
    (20.0, 20.3, 0.0),
    (-1.0, 2.5, 0.3),
]
LEVELS = (0.001, 0.1, 0.5, 0.9, 0.999)


@pytest.mark.parametrize(("low", "high", "loc"), CASES)
@pytest.mark.parametrize(("dtype", "tol"), [(torch.float64, 1e-12), (torch.float32, 1e-4)])
def test_far_tail_quantiles_and_cdf(low, high, loc, dtype, tol) -> None:
    head = kleros.layers.IndependentTruncatedNormal(low=low, high=high)
    p = {"loc": torch.tensor([loc], dtype=dtype), "scale": torch.ones(1, dtype=dtype)}
    a = (-np.inf if low is None else low) - loc
    b = (np.inf if high is None else high) - loc
    q = head.quantiles(p, LEVELS)[0].double().numpy()
    assert np.isfinite(q).all()
    # |F(Q(q)) - q| with the exact cdf, the criterion of the quantile tests.
    np.testing.assert_allclose(stats.truncnorm.cdf(q, a, b, loc=loc), LEVELS, rtol=0, atol=tol)
    y = torch.tensor([float(stats.truncnorm.ppf(0.3, a, b, loc=loc))], dtype=dtype)
    np.testing.assert_allclose(head.cdf(p, y).double().numpy(), [0.3], rtol=0, atol=tol)


@pytest.mark.parametrize(("low", "high", "loc"), CASES)
def test_far_tail_moments_in_float64(low, high, loc) -> None:
    head = kleros.layers.IndependentTruncatedNormal(low=low, high=high)
    p = {
        "loc": torch.tensor([loc], dtype=torch.float64),
        "scale": torch.ones(1, dtype=torch.float64),
    }
    a = (-np.inf if low is None else low) - loc
    b = (np.inf if high is None else high) - loc
    mean, var = stats.truncnorm.stats(a, b, loc=loc, moments="mv")
    np.testing.assert_allclose(head.mean(p).numpy(), [mean], rtol=1e-6)
    np.testing.assert_allclose(head.stddev(p).numpy(), [np.sqrt(var)], rtol=1e-5)


def test_far_tail_samples_are_finite_and_inside() -> None:
    head = kleros.layers.IndependentTruncatedNormal(low=0.0)
    p = {"loc": torch.tensor([-15.0, -40.0]), "scale": torch.ones(2)}
    raw_like = {k: v.requires_grad_() for k, v in p.items()}
    s = head.rsample(raw_like, (1000,), generator=torch.Generator().manual_seed(0))
    assert torch.isfinite(s).all() and (s >= 0).all()
    s.sum().backward()
    assert all(torch.isfinite(v.grad).all() for v in raw_like.values())
    # The mean of the truncated tail is about 1 / alpha above the bound.
    np.testing.assert_allclose(s.detach().mean(0).numpy(), [1 / 15, 1 / 40], rtol=0.1)


def _offset_reference(alpha: float, level: float) -> float:
    """The exact distance from the lower bound, in units of scale, by mpmath."""
    import mpmath as mp

    with mp.workdps(60):
        a = mp.mpf(alpha)
        target = mp.log(1 - mp.mpf(level)) + mp.log(mp.ncdf(-a))
        z = mp.findroot(lambda z: mp.log(mp.ncdf(-z)) - target, a + 1 / a)
        return float(z - a)


@pytest.mark.parametrize("alpha", [25.0, 3.6e3, 1e4])
@pytest.mark.parametrize(("dtype", "rtol"), [(torch.float64, 1e-9), (torch.float32, 1e-4)])
def test_quantile_next_to_a_far_bound_keeps_its_offset(alpha, dtype, rtol) -> None:
    # loc is alpha scales below the bound 0, so the quantiles lie within a tiny fraction
    # of scale above it: loc + scale * z cancelled to one ulp of loc in float32.
    head = kleros.layers.IndependentTruncatedNormal(low=0.0)
    scale = 2.76e-4
    p = {"loc": torch.tensor([-alpha * scale], dtype=dtype), "scale": torch.full((1,), scale)}
    p["scale"] = p["scale"].to(dtype)
    loc, s = float(p["loc"]), float(p["scale"])
    q = head.quantiles(p, LEVELS)[0].double().numpy()
    ref = [s * _offset_reference(-loc / s, level) for level in LEVELS]
    np.testing.assert_allclose(q, ref, rtol=rtol)


def test_quantile_next_to_a_far_upper_bound() -> None:
    head = kleros.layers.IndependentTruncatedNormal(high=0.0)
    for dtype, rtol in ((torch.float64, 1e-9), (torch.float32, 1e-4)):
        p = {"loc": torch.tensor([2.0], dtype=dtype), "scale": torch.tensor([0.01], dtype=dtype)}
        q = head.quantiles(p, LEVELS)[0].double().numpy()
        loc, s = float(p["loc"]), float(p["scale"])
        # mirror image of the lower bound: the level counted from the bound is 1 - q
        ref = [-s * _offset_reference(loc / s, 1 - level) for level in LEVELS]
        np.testing.assert_allclose(q, ref, rtol=rtol)
