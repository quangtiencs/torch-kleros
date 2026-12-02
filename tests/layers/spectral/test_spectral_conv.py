"""SpectralConv1d/2d: the operator norm on the input size, against the explicit matrix."""

import pytest
import torch
import torch.nn.functional as F

import kleros


def _operator(layer, weight: torch.Tensor) -> torch.Tensor:
    """The convolution without bias as a dense matrix on flattened inputs, float64."""
    n = layer.in_channels * torch.Size(layer.input_size).numel()
    basis = torch.eye(n, dtype=torch.float64).reshape(n, layer.in_channels, *layer.input_size)
    out = type(layer)._conv(
        basis, weight.double(), None, layer.stride, layer.padding, layer.dilation, layer.groups
    )
    return out.reshape(n, -1).T


CASES = [
    (
        kleros.layers.SpectralConv2d,
        {
            "in_channels": 2,
            "out_channels": 3,
            "kernel_size": 3,
            "padding": 1,
            "stride": 2,
            "input_size": (5, 6),
        },
    ),
    (
        kleros.layers.SpectralConv2d,
        {
            "in_channels": 4,
            "out_channels": 4,
            "kernel_size": 3,
            "padding": 1,
            "groups": 2,
            "input_size": 4,
        },
    ),
    (
        kleros.layers.SpectralConv1d,
        {
            "in_channels": 2,
            "out_channels": 3,
            "kernel_size": 3,
            "dilation": 2,
            "padding": 2,
            "input_size": 9,
        },
    ),
]


@pytest.mark.parametrize(("cls", "kwargs"), CASES)
def test_operator_norm_matches_the_explicit_matrix(cls, kwargs) -> None:
    torch.manual_seed(0)
    layer = cls(coeff=0.5, **kwargs).double()
    layer._power_iteration(2000)
    sigma = torch.linalg.matrix_norm(_operator(layer, layer.weight.detach()), 2)
    estimate = (layer.weight_u * layer._conv_only(layer.weight_v, layer.weight.detach())).sum()
    torch.testing.assert_close(estimate, sigma, rtol=1e-6, atol=0)
    assert sigma > 0.5
    applied = layer._weight().detach()
    torch.testing.assert_close(
        torch.linalg.matrix_norm(_operator(layer, applied), 2),
        torch.tensor(0.5, dtype=torch.float64),
        rtol=1e-6,
        atol=0,
    )


def test_forward_matches_the_plain_convolution_below_coeff() -> None:
    torch.manual_seed(0)
    layer = kleros.layers.SpectralConv2d(
        in_channels=2, out_channels=3, kernel_size=3, padding=1, input_size=8, coeff=1e3
    ).eval()
    x = torch.randn(4, 2, 8, 8)
    torch.testing.assert_close(layer(x), F.conv2d(x, layer.weight, layer.bias, padding=1))
    assert layer.output_size == (8, 8)


def test_input_size_is_checked() -> None:
    layer = kleros.layers.SpectralConv2d(
        in_channels=1, out_channels=1, kernel_size=3, input_size=8, coeff=1.0
    )
    with pytest.raises(ValueError, match=r"build the layer with input_size=\(9, 8\)"):
        layer(torch.randn(2, 1, 9, 8))


def test_constructor_is_keyword_only_and_validated() -> None:
    cls = kleros.layers.SpectralConv1d
    base = {"in_channels": 2, "out_channels": 2, "kernel_size": 3, "input_size": 8, "coeff": 1.0}
    with pytest.raises(TypeError):
        cls(2, 2, 3)  # type: ignore[misc]
    for change, match in [
        ({"in_channels": 0}, "in_channels >= 1"),
        ({"groups": 3}, "divisible by groups"),
        ({"kernel_size": (3, 3)}, "tuple of 1 ints"),
        ({"input_size": 2}, "empty output"),
        ({"coeff": -1.0}, "finite coeff > 0"),
        ({"n_power_iterations": 1.5}, "n_power_iterations >= 1"),
    ]:
        with pytest.raises(ValueError, match=match):
            cls(**{**base, **change})


def test_eval_is_deterministic_and_state_dict_round_trips() -> None:
    torch.manual_seed(0)
    kwargs = {"in_channels": 2, "out_channels": 3, "kernel_size": 3, "input_size": 7, "coeff": 0.5}
    layer = kleros.layers.SpectralConv1d(**kwargs)
    x = torch.randn(4, 2, 7)
    layer.train()(x)
    v = layer.weight_v.clone()
    layer.eval()
    assert torch.equal(layer(x), layer(x)) and torch.equal(layer.weight_v, v)
    other = kleros.layers.SpectralConv1d(**kwargs)
    other.load_state_dict(layer.state_dict())
    assert torch.equal(other.eval()(x), layer(x))
