"""SpectralBatchNorm1d/2d: equal to BatchNorm below coeff, bounded slope above."""

import pytest
import torch
import torch.nn as nn

import kleros


@pytest.mark.parametrize(
    ("cls", "plain", "shape"),
    [
        (kleros.layers.SpectralBatchNorm1d, nn.BatchNorm1d, (16, 3)),
        (kleros.layers.SpectralBatchNorm1d, nn.BatchNorm1d, (16, 3, 5)),
        (kleros.layers.SpectralBatchNorm2d, nn.BatchNorm2d, (8, 3, 4, 4)),
    ],
)
def test_equals_batchnorm_below_coeff(cls, plain, shape) -> None:
    torch.manual_seed(0)
    layer, ref = cls(num_features=3, coeff=1e3), plain(3)
    for _ in range(3):
        x = 3 * torch.randn(shape) + 1
        torch.testing.assert_close(layer(x), ref(x))
    torch.testing.assert_close(layer.running_var, ref.running_var)
    torch.testing.assert_close(layer.running_mean, ref.running_mean)
    assert int(layer.num_batches_tracked) == 3
    x = torch.randn(shape)
    torch.testing.assert_close(layer.eval()(x), ref.eval()(x))
    assert set(layer.state_dict()) == set(ref.state_dict())


def test_slope_is_bounded_in_eval() -> None:
    layer = kleros.layers.SpectralBatchNorm1d(num_features=4, coeff=2.0).double().eval()
    with torch.no_grad():
        layer.running_var.copy_(torch.tensor([1e-4, 0.5, 1.0, 4.0]))
        layer.weight.copy_(torch.tensor([1.0, -3.0, 0.5, 2.0]))
    x = torch.randn(3, 4, dtype=torch.float64)
    slopes = (layer(x + torch.eye(4, dtype=torch.float64)[0]) - layer(x))[:, 0]
    torch.testing.assert_close(slopes, torch.full((3,), 2.0, dtype=torch.float64))


def test_validation_and_input_dims() -> None:
    cls = kleros.layers.SpectralBatchNorm2d
    with pytest.raises(TypeError):
        cls(3, 1.0)  # type: ignore[misc]
    for kwargs, match in [
        ({"num_features": 0, "coeff": 1.0}, "num_features >= 1"),
        ({"num_features": 3, "coeff": 0}, "finite coeff > 0"),
        ({"num_features": 3, "coeff": 1.0, "momentum": None}, r"momentum \(0, 1\]"),
        ({"num_features": 3, "coeff": 1.0, "eps": 0.0}, "eps > 0"),
    ]:
        with pytest.raises(ValueError, match=match):
            cls(**kwargs)
    with pytest.raises(ValueError, match="expects an input with 4 dims"):
        cls(num_features=3, coeff=1.0)(torch.randn(2, 3))
    layer = cls(num_features=3, coeff=1.0, affine=False)
    assert layer.weight is None and layer(torch.randn(2, 3, 4, 4)).shape == (2, 3, 4, 4)
