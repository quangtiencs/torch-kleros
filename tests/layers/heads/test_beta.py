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
    """Five Halley steps, float64: below 1e-9 where the series applies (``ab/(a+b) <= 1000``)."""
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
    # 99 % of the starts within these distances in logit y (measured: 0.21 and 2.4).
    assert np.quantile(err[normal], 0.99) <= 0.5
    assert np.quantile(err[tails], 0.99) <= 3.0


def _hard_cases(n: int) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Where the start of ``invbetai`` lies units of ``logit y`` from the root (design 0038).

    ``a >= 1 > b`` with the level in the lower tail, mirrored onto the upper tail, and
    ``a, b >= 1`` with ``a`` near 1 at levels down to 1e-300. The levels stay above 1e-6
    where the quantile lies above 1/2: below, ``F = 1 - I_{1 - y}(b, a)`` keeps fewer digits
    than the steps would show.
    """
    rng = np.random.default_rng(0)

    def lu(lo: float, hi: float) -> np.ndarray:
        return np.exp(rng.uniform(np.log(lo), np.log(hi), n))

    a, b, t = lu(1, 1e5), lu(0.01, 1), lu(1e-6, 0.5)
    return {
        "lower": (a, b, t),
        "upper": (b, a, 1 - t),
        "deep": (lu(1, 4), lu(1, 3), lu(1e-300, 1e-100)),
    }


@pytest.mark.parametrize("case", ["lower", "upper", "deep"])
def test_start_is_close_where_invbetai_is_not(case) -> None:
    """The gamma limit and the power-law bound put the start near the root (design 0038).

    Measured on the mirrored problem: median distance in ``logit y`` 0.013 (``a >= 1 > b``,
    the start of ``invbetai`` 1.2) and below 1e-12 at the deep levels (``invbetai`` 44).
    """
    a, b, q = _hard_cases(20_000)[case]
    mirror = q > 0.5
    aa, bb = np.where(mirror, b, a), np.where(mirror, a, b)
    tail = np.where(mirror, 1 - q, q)
    t = beta_quantile_start(*(torch.tensor(v) for v in (aa, bb, tail))).numpy()
    exact = special.betaincinv(aa, bb, tail)
    with np.errstate(divide="ignore"):
        logit = np.log(exact) - np.log1p(-exact)
    ok = np.isfinite(logit)
    err = np.abs(t - logit)[ok]
    assert ok.mean() > 0.8
    assert np.median(err) <= (0.05 if case != "deep" else 1e-9)


@pytest.mark.parametrize("case", ["lower", "upper", "deep"])
def test_four_steps_reach_the_root_of_twelve(case, monkeypatch) -> None:
    """``QUANTILE_STEPS`` is one more than the steps the start needs, in float64.

    Four steps agree with twelve within 1e-8 relative on the smaller of ``y`` and
    ``1 - y`` (measured: 3.1e-10; three steps leave 5.4e-9; from the start of ``invbetai``
    four steps left 0.4 to 0.75).
    """
    import kleros.layers.heads.beta as beta_module

    a, b, q = (torch.tensor(v) for v in _hard_cases(20_000)[case])
    out = {}
    for steps in (4, 12):
        monkeypatch.setattr(beta_module, "QUANTILE_STEPS", steps)
        y, ym = beta_quantile(a, b, q)
        out[steps] = torch.where(y <= 0.5, y, ym)
    assert ((out[4] - out[12]).abs() / out[12]).max() <= 1e-8


@pytest.mark.parametrize(("a", "b"), [(1173.0, 65.0), (100.0, 5.0), (30.0, 2.0)])
def test_float32_lower_tail_above_one_half(a, b) -> None:
    """Quantiles at levels down to 1e-7 whose root lies above 1/2, in float32.

    There the cdf of the series before design 0039 was ``1 - I_{1-y}(b, a)``, which rounds
    to 0: the solver bisected ``log 0`` and 10 in 2 million samples of Beta(1173, 65) fell
    more than 3 standard deviations off. The continued fraction keeps the tail relative.
    Measured: ``F(Q(q))`` within 2.1e-5 of ``q``, relative.
    """
    q = torch.tensor(np.geomspace(1e-7, 1e-2, 60), dtype=torch.float32)
    y, _ = beta_quantile(torch.full_like(q, a), torch.full_like(q, b), q)
    level = special.betainc(a, b, y.double().numpy())
    assert np.all(y.double().numpy() > 0.5)
    assert np.max(np.abs(level / q.double().numpy() - 1)) <= 1e-4


@pytest.mark.parametrize(("a", "b"), [(1000.0, 0.5), (1e4, 0.9), (50.0, 0.2), (10.0, 0.001)])
def test_float32_lower_tail_above_one_half_where_b_is_below_one(a, b) -> None:
    """As above, where the series remains: ``bgrat`` gives that cdf (design 0040).

    Before it, 1 to 11 in 2 million float32 samples of these shapes fell more than 3
    standard deviations off. Measured: ``F(Q(q))`` within 6e-6 of ``q``, relative.
    """
    q = torch.tensor(np.geomspace(1e-7, 1e-3, 40), dtype=torch.float32)
    y, ym = beta_quantile(torch.full_like(q, a), torch.full_like(q, b), q)
    y64 = y.double().numpy()
    level = np.where(
        y64 > 0.5, special.betaincc(b, a, ym.double().numpy()), special.betainc(a, b, y64)
    )
    assert np.max(np.abs(level / q.double().numpy() - 1)) <= 1e-4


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
