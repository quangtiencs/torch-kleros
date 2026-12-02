"""A spectral backbone exports like a plain one: ONNX and torch.export round-trips."""

import numpy as np
import pytest
import torch
import torch.nn as nn

import kleros


def _model() -> nn.Sequential:
    torch.manual_seed(0)
    head = kleros.layers.IndependentNormal(event_shape=1)
    model = nn.Sequential(
        kleros.layers.SpectralConv2d(
            in_channels=1, out_channels=4, kernel_size=3, padding=1, input_size=6, coeff=3.0
        ),
        kleros.layers.SpectralBatchNorm2d(num_features=4, coeff=3.0),
        nn.ReLU(),
        nn.Flatten(),
        kleros.layers.SpectralLinear(in_features=144, out_features=head.input_size, coeff=0.9),
        head,
    )
    for _ in range(3):
        model(torch.randn(16, 1, 6, 6))  # training mode: power iteration, running stats
    return model.eval()


@pytest.mark.onnx
def test_onnx_round_trip(tmp_path) -> None:
    ort = pytest.importorskip("onnxruntime")
    model = _model()
    path = tmp_path / "m.onnx"
    kleros.serving.export_onnx(model, torch.randn(4, 1, 6, 6), path, summaries=("mean",))
    x = torch.cat([torch.randn(5, 1, 6, 6), 1e3 * torch.randn(2, 1, 6, 6)])
    got = ort.InferenceSession(str(path)).run(None, {"x": x.numpy()})[0]
    with torch.no_grad():
        want = model[-1].mean(model(x)).numpy()
    np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-5 * np.abs(want).max())


@pytest.mark.pt2
def test_pt2_round_trip(tmp_path) -> None:
    model = _model()
    path = tmp_path / "m.pt2"
    kleros.serving.export_pt2(model, torch.randn(4, 1, 6, 6), path, summaries=("mean",))
    x = torch.randn(7, 1, 6, 6)
    with torch.no_grad():
        want = model[-1].mean(model(x))
    torch.testing.assert_close(kleros.serving.load_pt2(path)(x)["mean"], want)
