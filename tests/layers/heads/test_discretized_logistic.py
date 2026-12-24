"""Tests specific to IndependentMixtureDiscretizedLogistic (design 0036)."""

import math

import mpmath
import pytest
import torch

import kleros
from kleros.layers.heads.discretized_logistic import log_cell_mass

F32, F64 = torch.float32, torch.float64
Head = kleros.layers.IndependentMixtureDiscretizedLogistic


def _mp_log_cell(a: float, b: float) -> float:
    def s(x: mpmath.mpf) -> mpmath.mpf:
        return 1 / (1 + mpmath.exp(-x))

    return float(mpmath.log(s(mpmath.mpf(b)) - s(mpmath.mpf(a))))


@pytest.mark.parametrize(("dtype", "tol"), [(F32, 4e-7), (F64, 1e-13)])
def test_log_cell_mass_against_mpmath(dtype: torch.dtype, tol: float) -> None:
    # Narrow and wide cells, at the peak and in both far tails: relative to max(1, |log P|).
    mpmath.mp.dps = 400  # sigmoids within e^-700 of 1 must still differ
    worst = 0.0
    for scale in (1e-4, 1e-2, 0.3, 0.9, 1.0, 1.1, 3.0, 30.0, 1e3, 1e5):
        for loc in (-1e4, -300, -50, -20, -1, -0.5, -0.3, 0, 0.2, 0.5, 1, 5, 20, 50, 300, 1e4):
            a, b = (-0.5 - loc) / scale, (0.5 - loc) / scale
            ref = _mp_log_cell(a, b)
            if ref < -3e4:  # below the float32 range of the mass itself
                continue
            got = float(
                log_cell_mass(
                    torch.tensor(a, dtype=dtype),
                    torch.tensor(b, dtype=dtype),
                    torch.tensor(1 / scale, dtype=dtype),
                )
            )
            worst = max(worst, abs(got - ref) / max(1.0, abs(ref)))
    assert worst <= tol


def test_log_cell_mass_gradients_are_finite_in_every_branch() -> None:
    a = torch.tensor([-1e3, -2.0, -0.5, 0.0, 0.5, 3.0, 1e3], dtype=F64, requires_grad=True)
    for width in (1e-6, 0.5, 1.0, 1.5, 1e6):
        d = torch.full_like(a, width).requires_grad_()
        out = log_cell_mass(a, a + d, d).sum()
        ga, gd = torch.autograd.grad(out, (a, d))
        assert torch.isfinite(ga).all() and torch.isfinite(gd).all()


def _params(loc: list[float], scale: list[float], logits: list[float]) -> dict[str, torch.Tensor]:
    return {
        "logits": torch.tensor([logits], dtype=F64),
        "loc": torch.tensor([loc], dtype=F64),
        "scale": torch.tensor([scale], dtype=F64),
    }


@pytest.mark.parametrize(
    ("loc", "scale"),
    [([3.0, 7.5], [0.6, 2.0]), ([-40.0, 90.0], [1.0, 5.0]), ([5.0, 5.2], [1e-5, 1e4])],
)
def test_masses_sum_to_one(loc: list[float], scale: list[float]) -> None:
    # Components inside, far beyond both ends, and narrower and wider than a cell.
    head = Head(num_components=2, low=0, high=10)
    p = _params(loc, scale, [0.3, -0.2])
    values = torch.arange(0, 11, dtype=F64)[:, None]
    wide = {k: v.expand(11, 2) for k, v in p.items()}
    total = head.pdf(wide, values[:, 0]).sum()
    torch.testing.assert_close(total, torch.tensor(1.0, dtype=F64), rtol=0, atol=1e-12)
    assert float(head.cdf(p, torch.tensor([9.0], dtype=F64))) < 1.0 + 1e-15


def test_two_values_equal_a_bernoulli() -> None:
    # low = 0, high = 1: P(1) = sigmoid((loc - 1/2) / scale), the cdf, quantiles, moments,
    # entropy and score of a Bernoulli head with those logits.
    g = torch.Generator().manual_seed(0)
    head = Head(num_components=1, low=0, high=1, event_shape=3)
    p = head(torch.randn(50, head.input_size, generator=g, dtype=F64))
    logits = ((p["loc"] - 0.5) / p["scale"])[..., 0]
    bern = kleros.layers.IndependentBernoulli(event_shape=3)
    q = {"logits": logits}
    y = (torch.rand(50, 3, generator=g, dtype=F64) < 0.5).double()
    torch.testing.assert_close(head.log_prob(p, y), bern.log_prob(q, y))
    torch.testing.assert_close(head.mean(p), bern.mean(q))
    torch.testing.assert_close(head.stddev(p), bern.stddev(q))
    torch.testing.assert_close(head.entropy(p), bern.entropy(q))
    torch.testing.assert_close(head.cdf(p, y), bern.cdf(q, y))
    torch.testing.assert_close(head.quantiles(p, (0.2, 0.7)), bern.quantiles(q, (0.2, 0.7)))
    for t in (-0.7, 0.0, 0.4, 1.0, 1.6):
        target = torch.full((50, 3), t, dtype=F64)
        torch.testing.assert_close(head.crps(p, target), bern.crps(q, target))


def test_out_of_range_and_non_integers() -> None:
    head = Head(num_components=2, low=1, high=5)
    p = head(torch.zeros(4, head.input_size, dtype=F64))
    y = torch.tensor([0.0, 6.0, 2.5, math.nan], dtype=F64)
    assert torch.all(head.log_prob(p, y) == -math.inf)
    # The score beyond the range is the score at the end value plus the distance to it.
    at_end = head.crps(p, torch.tensor([1.0, 5.0, 1.0, 5.0], dtype=F64))
    beyond = head.crps(p, torch.tensor([-1.5, 8.0, 1.0, 5.0], dtype=F64))
    torch.testing.assert_close(beyond - at_end, torch.tensor([2.5, 3.0, 0, 0], dtype=F64))


def test_loc_and_scale_are_in_the_units_of_y() -> None:
    # Standardisation scales loc and scale, never the unit cells.
    head = Head(num_components=1, low=0, high=255, target_loc=100.0, target_scale=10.0)
    p = head(torch.zeros(2, head.input_size, dtype=F64))
    torch.testing.assert_close(p["loc"], torch.full((2, 1), 100.0, dtype=F64))
    torch.testing.assert_close(p["scale"], torch.full((2, 1), 10 * (math.log(2) + 1e-6), dtype=F64))
    torch.testing.assert_close(head.mean(p), torch.full((2,), 100.0, dtype=F64))
    torch.testing.assert_close(
        head.quantiles(p, (0.5,))[..., 0], torch.full((2,), 100.0, dtype=F64)
    )


def test_a_narrow_component_puts_its_mass_on_one_integer() -> None:
    head = Head(num_components=1, low=0, high=10)
    p = _params([4.0], [1e-6], [0.0])
    lp = head.log_prob(p, torch.tensor([4.0], dtype=F64))
    assert -1e-12 < float(lp) <= 0.0
    assert float(head.entropy(p)) < 1e-12
    assert float(head.stddev(p)) < 1e-6


@pytest.mark.parametrize("dtype", [F32, F64])
def test_large_raw_values_keep_finite_gradients(dtype: torch.dtype) -> None:
    g = torch.Generator().manual_seed(1)
    head = Head(num_components=3, low=0, high=255, target_loc=128.0, target_scale=60.0)
    raw = (30 * torch.randn(64, head.input_size, generator=g, dtype=dtype)).requires_grad_()
    p = head(raw)
    y = torch.randint(0, 256, (64,), generator=g).to(dtype)
    loss = head.nll(p, y).sum() + head.crps(p, y).sum() + head.entropy(p).sum()
    (grad,) = torch.autograd.grad(loss, raw)
    assert torch.isfinite(grad).all()
    assert torch.isfinite(head.log_prob(p, y)).all()


def test_quantiles_of_noise_and_levels_agree_in_float32() -> None:
    g = torch.Generator().manual_seed(2)
    head = Head(num_components=4, low=-20, high=40, target_loc=10.0, target_scale=8.0)
    p = head(torch.randn(32, head.input_size, generator=g))
    levels = (1e-4, 0.05, 0.3, 0.5, 0.8, 0.999)
    qs = head.quantiles(p, levels)
    assert torch.all(qs[..., 1:] >= qs[..., :-1])
    noise = torch.tensor(levels)[:, None].expand(len(levels), 32).contiguous()
    torch.testing.assert_close(head.transform_noise(p, noise), qs.permute(1, 0))


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"num_components": 0, "low": 0, "high": 4}, "num_components >= 1"),
        ({"num_components": 2, "low": 0.5, "high": 4}, "int low.*got 0.5"),
        ({"num_components": 2, "low": 0, "high": 4.0}, "pass high=4"),
        ({"num_components": 2, "low": 3, "high": 3}, "low < high"),
        ({"num_components": 2, "low": True, "high": 3}, "int low"),
    ],
)
def test_constructor_errors(kwargs: dict[str, object], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        Head(**kwargs)  # type: ignore[arg-type]
