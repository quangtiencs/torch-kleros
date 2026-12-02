"""SpectralLinear: power iteration, soft bound, eval determinism, persistence."""

import pytest
import torch
import torch.nn.functional as F

import kleros


def _layer(**kwargs) -> kleros.layers.SpectralLinear:
    torch.manual_seed(0)
    return kleros.layers.SpectralLinear(
        **{"in_features": 6, "out_features": 4, "coeff": 0.5, **kwargs}
    )


def _applied(layer: kleros.layers.SpectralLinear) -> torch.Tensor:
    """The weight the layer applies, read from its eval-mode outputs."""
    with torch.no_grad():
        eye = torch.eye(layer.in_features, dtype=layer.weight.dtype)
        out = layer.eval()(eye)
        return (out - (layer.bias if layer.bias is not None else 0)).T


def test_constructor_is_keyword_only_and_validated() -> None:
    with pytest.raises(TypeError):
        kleros.layers.SpectralLinear(6, 4, 0.5)  # type: ignore[misc]
    for kwargs, match in [
        ({"in_features": 0}, "in_features >= 1"),
        ({"out_features": True}, "out_features >= 1"),
        ({"coeff": 0.0}, "finite coeff > 0"),
        ({"coeff": float("inf")}, "finite coeff > 0"),
        ({"n_power_iterations": 0}, "n_power_iterations >= 1"),
    ]:
        with pytest.raises(ValueError, match=match):
            _layer(**kwargs)
    assert "coeff=0.5" in repr(_layer())


def test_converged_layer_has_norm_coeff() -> None:
    layer = _layer().double()
    layer._power_iteration(500)
    sigma = torch.linalg.matrix_norm(layer.weight.detach(), 2)
    assert sigma > 0.5
    torch.testing.assert_close(
        torch.linalg.matrix_norm(_applied(layer), 2),
        torch.tensor(0.5, dtype=torch.float64),
        rtol=1e-6,
        atol=0,
    )


def test_initial_estimate_is_close() -> None:
    layer = _layer(in_features=32, out_features=32)
    sigma = torch.linalg.matrix_norm(layer.weight.detach(), 2)
    estimate = layer.weight_u @ layer.weight.detach() @ layer.weight_v
    assert float(estimate / sigma) == pytest.approx(1.0, abs=0.05)


def test_weights_below_coeff_are_unchanged() -> None:
    layer = _layer(coeff=100.0).eval()
    x = torch.randn(5, 6)
    torch.testing.assert_close(layer(x), F.linear(x, layer.weight, layer.bias))


def test_eval_is_deterministic_and_training_refines() -> None:
    layer = _layer().eval()
    u = layer.weight_u.clone()
    x = torch.randn(5, 6)
    assert torch.equal(layer(x), layer(x))
    assert torch.equal(layer.weight_u, u)
    layer.train()(x)
    assert not torch.equal(layer.weight_u, u)


def test_gradient_flows_through_the_norm() -> None:
    layer = _layer().double().eval()
    x = torch.randn(3, 6, dtype=torch.float64)
    weight = layer.weight.detach().clone().requires_grad_(True)
    buffers = {"weight_u": layer.weight_u, "weight_v": layer.weight_v, "bias": layer.bias}

    def applied(w: torch.Tensor) -> torch.Tensor:
        return torch.func.functional_call(layer, {**buffers, "weight": w}, (x,))

    assert torch.autograd.gradcheck(applied, (weight,))


def test_state_dict_round_trip_and_bias() -> None:
    layer = _layer()
    layer.train()(torch.randn(5, 6))
    other = kleros.layers.SpectralLinear(in_features=6, out_features=4, coeff=0.5)
    other.load_state_dict(layer.state_dict())
    x = torch.randn(5, 6)
    assert torch.equal(other.eval()(x), layer.eval()(x))
    assert set(layer.state_dict()) == {"weight", "bias", "weight_u", "weight_v"}
    assert _layer(bias=False).bias is None


def test_dtype_follows_the_input() -> None:
    layer = _layer().double()
    assert layer(torch.randn(2, 6, dtype=torch.float64)).dtype == torch.float64
