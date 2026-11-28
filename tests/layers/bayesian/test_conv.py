"""BayesianConv1d and BayesianConv2d: the linear layer's rules for convolutions."""

import math

import pytest
import torch
import torch.nn.functional as F

import kleros
from kleros.layers.bayesian._base import scale_of

CONVS = [
    (kleros.layers.BayesianConv1d, F.conv1d, (2, 3, 16)),
    (kleros.layers.BayesianConv2d, F.conv2d, (2, 3, 8, 8)),
]


@pytest.mark.parametrize(("cls", "conv", "shape"), CONVS)
def test_eval_is_the_plain_convolution(cls, conv, shape) -> None:
    torch.manual_seed(0)
    layer = cls(in_channels=3, out_channels=4, kernel_size=3, padding=1, stride=2).eval()
    x = torch.randn(shape)
    want = conv(x, layer.weight_loc, layer.bias_loc, stride=2, padding=1)
    torch.testing.assert_close(layer(x), want)
    assert layer.prior_scale == pytest.approx(1 / math.sqrt(3 * 3 ** (len(shape) - 2)))


@pytest.mark.parametrize(("cls", "conv", "shape"), CONVS)
def test_samples_have_the_local_reparameterisation_moments(cls, conv, shape) -> None:
    torch.manual_seed(0)
    layer = cls(in_channels=3, out_channels=2, kernel_size=3, groups=1, init_scale=1.0).double()
    x = torch.randn((1, *shape[1:]), dtype=torch.float64).expand((20_000, *shape[1:]))
    with torch.no_grad():
        out = layer.train()(x)
        mean = conv(x[:1], layer.weight_loc, layer.bias_loc)[0]
        w_var = scale_of(layer.weight_rho, layer.prior_scale) ** 2
        b_var = scale_of(layer.bias_rho, layer.prior_scale) ** 2
        var = conv(x[:1] ** 2, w_var, b_var)[0]
    n = x.shape[0]
    assert torch.all((out.mean(0) - mean).abs() <= 6 * torch.sqrt(var / n))
    assert torch.all((out.var(0) - var).abs() <= 6 * var * math.sqrt(2 / n))


@pytest.mark.parametrize(("cls", "conv", "shape"), CONVS)
def test_kl_matches_torch_and_gradients_stay_finite(cls, conv, shape) -> None:
    torch.manual_seed(0)
    layer = cls(in_channels=4, out_channels=2, kernel_size=3, groups=2).double()
    f64 = torch.float64
    prior = torch.distributions.Normal(
        torch.zeros((), dtype=f64), torch.tensor(layer.prior_scale, dtype=f64)
    )
    want = sum(
        torch.distributions.kl_divergence(
            torch.distributions.Normal(loc, scale_of(rho, layer.prior_scale)), prior
        ).sum()
        for loc, rho in ((layer.weight_loc, layer.weight_rho), (layer.bias_loc, layer.bias_rho))
    )
    torch.testing.assert_close(layer.kl(), want, rtol=1e-10, atol=0)
    x = torch.zeros((2, 4, *shape[2:]), dtype=f64)  # exactly 0, as after a ReLU
    (layer.train()(x).sum() + layer.kl()).backward()
    assert all(torch.isfinite(p.grad).all() for p in layer.parameters())


def test_constructor_errors() -> None:
    conv = kleros.layers.BayesianConv2d
    with pytest.raises(TypeError):
        conv(3, 4, 3)  # type: ignore[misc]
    with pytest.raises(ValueError, match="divisible by groups"):
        conv(in_channels=3, out_channels=4, kernel_size=3, groups=2)
    with pytest.raises(ValueError, match="tuple of 2 ints"):
        conv(in_channels=3, out_channels=4, kernel_size=(3, 3, 3))
    with pytest.raises(ValueError, match="out_channels >= 1"):
        conv(in_channels=3, out_channels=0, kernel_size=3)
    assert "kernel_size=(3, 3)" in repr(conv(in_channels=3, out_channels=4, kernel_size=3))


@pytest.mark.onnx
def test_onnx_export_is_the_posterior_mean(tmp_path) -> None:
    ort = pytest.importorskip("onnxruntime")
    torch.manual_seed(0)
    head = kleros.layers.IndependentNormal(event_shape=1)
    model = torch.nn.Sequential(
        kleros.layers.BayesianConv2d(in_channels=1, out_channels=2, kernel_size=3),
        torch.nn.Flatten(),
        kleros.layers.BayesianLinear(in_features=2 * 6 * 6, out_features=head.input_size),
        head,
    )
    path = tmp_path / "m.onnx"
    kleros.serving.export_onnx(model, torch.randn(4, 1, 8, 8), path)
    x = 30 * torch.randn(3, 1, 8, 8)
    with torch.no_grad():
        want = head.mean(model.eval()(x))
    got = ort.InferenceSession(str(path)).run(["mean"], {"x": x.numpy()})[0]
    torch.testing.assert_close(torch.from_numpy(got), want, rtol=1e-4, atol=1e-4)
