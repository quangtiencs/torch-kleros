"""Beta quantiles by safeguarded Halley (design 0009)."""

import numpy as np
import pytest
import torch
from scipy import special

from kleros.layers.heads.beta import beta_quantile, beta_quantile_start


def _cases(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    a = np.exp(rng.uniform(np.log(0.05), np.log(1e5), n))
    b = np.exp(rng.uniform(np.log(0.05), np.log(1e5), n))
    return a, b, rng.uniform(1e-4, 1 - 1e-4, n)


def _residual(a, b, q, y, ym) -> np.ndarray:
    """``|F(y) - q|``, with the complement near 1, which float64 keeps where y rounds to 1."""
    cdf = np.where(y > 0.5, 1 - special.betainc(b, a, ym), special.betainc(a, b, y))
    return np.abs(cdf - q)


def test_quantiles_reach_the_accuracy_of_the_cdf() -> None:
    """Seven Halley steps, float64: below 1e-9 where the series applies (``ab/(a+b) <= 1000``)."""
    a, b, q = _cases(20_000)
    y, ym = (v.numpy() for v in beta_quantile(*(torch.tensor(v) for v in (a, b, q))))
    err = _residual(a, b, q, y, ym)
    series = a * b / (a + b) <= 1000
    assert err[series].max() <= 1e-9
    assert err[~series].max() <= 1e-5  # Paulson's approximation sets the bound there


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_start_is_finite_and_close(dtype) -> None:
    """Every branch of the start stays finite, and Halley needs only a few steps from it."""
    a, b, q = _cases(20_000)
    t = beta_quantile_start(*(torch.tensor(v, dtype=dtype) for v in (a, b, q)))
    assert torch.isfinite(t).all()
    exact = special.betaincinv(a, b, q)
    with np.errstate(divide="ignore"):
        logit = np.log(exact) - np.log1p(-exact)
    err = np.abs(t.double().numpy() - logit)
    normal = np.isfinite(logit) & (a >= 1) & (b >= 1)  # Abramowitz and Stegun 26.5.22
    tails = np.isfinite(logit) & ~normal  # the power laws of the two tails
    # 99 % of the starts within these distances in logit y (measured: 0.24 and 2.5).
    assert np.quantile(err[normal], 0.99) <= 0.5
    assert np.quantile(err[tails], 0.99) <= 3.0


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("steps", [5, 6, 7, 8])
def test_quantile_below_the_smallest_float_is_the_least_subnormal(
    dtype, steps, monkeypatch
) -> None:
    """Tiny shapes put Q(1e-4) below every float: the answer is the least subnormal.

    Newton on ``F - q`` moves ``logit y`` by only ``1 / a`` per step there, and stopped at
    ``y = 7e-323`` with ``F(y) = 3e-3`` (design 0009, D1); on the log of the tail the step
    leaves the bracket and goes to its end, the least subnormal, where the cdf is finite
    (D8). Below it, y rounded to 0, the cdf to 0 and the steps alternated between 0 and
    0.5 with the parity of their count. The mirrored level ``1 - 1e-4`` with swapped shapes
    checks the upper tail.
    """
    import kleros.layers.heads.beta as beta_module

    monkeypatch.setattr(beta_module, "QUANTILE_STEPS", steps)
    # The third level is above 1/2 with its quantile on the lower side: 0.6 ** 2000.
    a = torch.tensor([0.0075, 0.04, 0.0005], dtype=dtype)
    b = torch.tensor([0.04, 0.0075, 0.47], dtype=dtype)
    q = torch.tensor([1e-4, 1 - 1e-4, 0.6], dtype=dtype)
    y, ym = beta_quantile(a, b, q)
    least = torch.finfo(dtype).tiny * torch.finfo(dtype).eps
    assert y[0] == least and ym[1] == least and y[2] == least
