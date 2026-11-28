"""BayesianLinear: posterior mean in eval, local reparameterisation, closed-form KL."""

import math

import pytest
import torch
import torch.nn.functional as F

import kleros
from kleros.layers.bayesian._base import scale_of


def _layer(**kwargs) -> kleros.layers.BayesianLinear:
    torch.manual_seed(0)
    return kleros.layers.BayesianLinear(**{"in_features": 3, "out_features": 2, **kwargs})


def test_constructor_is_keyword_only_and_validated() -> None:
    with pytest.raises(TypeError):
        kleros.layers.BayesianLinear(3, 2)  # type: ignore[misc]
    for kwargs, match in [
        ({"in_features": 0, "out_features": 2}, "in_features >= 1"),
        ({"in_features": 3, "out_features": True}, "out_features >= 1"),
        ({"in_features": 3, "out_features": 2, "prior_scale": 0.0}, "prior_scale > 0"),
        ({"in_features": 3, "out_features": 2, "init_scale": 2.0}, "init_scale <= 1"),
    ]:
        with pytest.raises(ValueError, match=match):
            kleros.layers.BayesianLinear(**kwargs)


def test_default_prior_and_initial_posterior() -> None:
    layer = _layer(in_features=16, init_scale=0.1)
    assert layer.prior_scale == pytest.approx(0.25)
    torch.testing.assert_close(
        scale_of(layer.weight_rho, layer.prior_scale), torch.full((2, 16), 0.025)
    )
    assert "prior_scale=0.25" in repr(layer)


def test_eval_uses_the_posterior_mean() -> None:
    layer = _layer().eval()
    x = torch.randn(5, 3)
    torch.testing.assert_close(layer(x), F.linear(x, layer.weight_loc, layer.bias_loc))
    assert not layer.sampling
    layer.train()
    assert layer.sampling and not torch.equal(layer(x), layer(x))


def test_samples_have_the_local_reparameterisation_moments() -> None:
    layer = _layer(init_scale=1.0)  # wide posterior: easy to measure
    x = torch.tensor([[0.5, -2.0, 1.0]], dtype=torch.float64).expand(40_000, 3)
    layer = layer.double().train()
    torch.manual_seed(1)
    with torch.no_grad():
        out = layer(x)
        mean = F.linear(x[:1], layer.weight_loc, layer.bias_loc)[0]
        w_var = scale_of(layer.weight_rho, layer.prior_scale) ** 2
        b_var = scale_of(layer.bias_rho, layer.prior_scale) ** 2
        var = F.linear(x[:1] ** 2, w_var, b_var)[0]
    n = x.shape[0]
    assert torch.all((out.mean(0) - mean).abs() <= 6 * torch.sqrt(var / n))
    assert torch.all((out.var(0) - var).abs() <= 6 * var * math.sqrt(2 / n))


def test_kl_matches_torch_and_vanishes_at_the_prior() -> None:
    layer = _layer().double()
    q_w = torch.distributions.Normal(
        layer.weight_loc, scale_of(layer.weight_rho, layer.prior_scale)
    )
    q_b = torch.distributions.Normal(layer.bias_loc, scale_of(layer.bias_rho, layer.prior_scale))
    f64 = torch.float64
    prior = torch.distributions.Normal(
        torch.zeros((), dtype=f64), torch.tensor(layer.prior_scale, dtype=f64)
    )
    want = (
        torch.distributions.kl_divergence(q_w, prior).sum()
        + torch.distributions.kl_divergence(q_b, prior).sum()
    )
    torch.testing.assert_close(layer.kl(), want.double(), rtol=1e-10, atol=0)
    # Posterior equal to the prior, up to the scale floor: KL is 0 to rounding, also in float32.
    near = _layer(init_scale=1.0)
    with torch.no_grad():
        near.weight_loc.zero_()
        near.bias_loc.zero_()
    assert 0 <= near.kl().item() < 1e-9


def test_gradients_are_finite_for_zero_inputs_and_under_autocast() -> None:
    layer = _layer(bias=False).train()
    x = torch.zeros(4, 3, requires_grad=True)  # a ReLU output that is exactly 0
    (layer(x).sum() + layer.kl()).backward()
    for p in (layer.weight_loc, layer.weight_rho, x):
        assert p.grad is not None and torch.isfinite(p.grad).all()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = layer(300 * torch.randn(4, 3))  # x**2 = 9e4 overflows fp16, not float32
    assert out.dtype == torch.bfloat16 and torch.isfinite(out.float()).all()


def test_no_bias() -> None:
    layer = _layer(bias=False)
    assert layer.bias_loc is None and layer.bias_rho is None
    assert layer.eval()(torch.zeros(2, 3)).abs().max() == 0
