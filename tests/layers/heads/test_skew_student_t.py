"""Tests specific to IndependentSkewStudentT."""

import pytest
import torch

import kleros


def test_asymmetry_one_recovers_student_t() -> None:
    skew = kleros.layers.IndependentSkewStudentT(event_shape=2, df=4.0)
    sym = kleros.layers.IndependentStudentT(event_shape=2, df=4.0)
    g = torch.Generator().manual_seed(0)
    loc = torch.randn(8, 2, generator=g, dtype=torch.float64)
    scale = torch.rand(8, 2, generator=g, dtype=torch.float64) + 0.5
    p_sym = {"loc": loc, "scale": scale}
    p_skew = {"loc": loc, "scale": scale, "asymmetry": torch.ones_like(scale)}
    y = torch.randn(8, 2, generator=g, dtype=torch.float64) * 3.0
    torch.testing.assert_close(skew.log_prob(p_skew, y), sym.log_prob(p_sym, y))
    torch.testing.assert_close(skew.cdf(p_skew, y), sym.cdf(p_sym, y))
    torch.testing.assert_close(skew.mean(p_skew), sym.mean(p_sym))
    torch.testing.assert_close(skew.stddev(p_skew), sym.stddev(p_sym))
    torch.testing.assert_close(
        skew.quantiles(p_skew, (0.1, 0.5, 0.9)),
        sym.quantiles(p_sym, (0.1, 0.5, 0.9)),
        atol=1e-5,
        rtol=1e-5,
    )


def test_df_validation_and_moment_existence() -> None:
    for bad in (0.0, -2.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="df > 0"):
            kleros.layers.IndependentSkewStudentT(df=bad)

    h1 = kleros.layers.IndependentSkewStudentT(df=1.0)
    assert h1.supported_summaries() == ("entropy",)
    assert h1.default_summaries() == ()
    p = h1(torch.zeros(2, h1.input_size))
    with pytest.raises(ValueError, match="mean"):
        h1.mean(p)
    with pytest.raises(ValueError, match="stddev"):
        h1.stddev(p)

    h15 = kleros.layers.IndependentSkewStudentT(df=1.5)
    assert h15.supported_summaries() == ("mean", "entropy")
    assert h15.default_summaries() == ("mean",)
    p15 = h15(torch.zeros(2, h15.input_size))
    assert torch.isfinite(h15.mean(p15)).all()
    with pytest.raises(ValueError, match="stddev"):
        h15.stddev(p15)


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32], ids=["f64", "f32"])
@pytest.mark.parametrize("df", [4.0, 30.0, 1e3, 1e6])
def test_quantiles_invert_the_cdf_for_every_df(df, dtype) -> None:
    head = kleros.layers.IndependentSkewStudentT(df=df)
    g = torch.tensor([0.3, 1.0, 3.0], dtype=torch.float64)
    p64 = {"loc": torch.zeros(3, dtype=torch.float64), "scale": torch.ones(3).double()}
    p64["asymmetry"] = g
    levels = (1e-4, 0.01, 0.5, 0.99, 1 - 1e-4)
    q = head.quantiles({k: v.to(dtype) for k, v in p64.items()}, levels).double()
    wide = {k: v[:, None].expand(3, len(levels)) for k, v in p64.items()}
    err = (head.cdf(wide, q) - torch.tensor(levels, dtype=torch.float64)).abs()
    assert float(err.max()) <= (1e-12 if dtype == torch.float64 else 2e-6)


@pytest.mark.parametrize("df", [1.0, 4.0, 30.0])
def test_float32_log_prob_and_gradient_far_from_loc(df) -> None:
    # An asymmetry far from 1 puts u = z * asymmetry beyond 1.8e19, where u * u overflows
    # float32, while the log density is a few hundred (design 0041): the reference is the
    # same formula in float64, where u * u does not overflow.
    import math

    head = kleros.layers.IndependentSkewStudentT(df=df)
    g = torch.Generator().manual_seed(0)
    n = 512
    p64 = {
        "loc": torch.randn(n, generator=g, dtype=torch.float64) * 30,
        "scale": torch.exp(torch.empty(n, dtype=torch.float64).uniform_(-14, 3, generator=g)),
        # the range of the constraint: from min_positive to exp(80)
        "asymmetry": torch.exp(
            torch.empty(n, dtype=torch.float64).uniform_(math.log(1e-6), 80, generator=g)
        ),
    }
    p64 = {k: v.float().double() for k, v in p64.items()}  # representable in float32
    y64 = (torch.randn(n, generator=g, dtype=torch.float64) * 30).float().double()
    z = (y64 - p64["loc"]) / p64["scale"]
    a = p64["asymmetry"]
    u = torch.where(z >= 0, z / a, z * a)
    log_norm = math.lgamma((df + 1) / 2) - math.lgamma(df / 2) - 0.5 * math.log(df * math.pi)
    ref = (
        math.log(2.0)
        + torch.log(a)
        - torch.log1p(a * a)
        - torch.log(p64["scale"])
        + log_norm
        - (df + 1) / 2 * torch.log1p(u * u / df)
    )
    assert bool((u.abs() > 1e19).any()) and bool((u.abs() < 1e4).any())
    p32 = {k: v.float().requires_grad_() for k, v in p64.items()}
    lp = head.log_prob(p32, y64.float())
    torch.testing.assert_close(lp.double(), ref, rtol=1e-6, atol=1e-5)
    grads = torch.autograd.grad(lp.sum(), list(p32.values()))
    assert all(bool(torch.isfinite(t).all()) for t in grads)
    q64 = {k: v.clone().requires_grad_() for k, v in p64.items()}
    grads64 = torch.autograd.grad(head.log_prob(q64, y64).sum(), list(q64.values()))
    for t32, t64 in zip(grads, grads64, strict=True):
        torch.testing.assert_close(t32.double(), t64, rtol=1e-4, atol=1e-5)
