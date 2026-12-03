"""Numerical embeddings export like any backbone: ONNX and torch.export round-trips."""

import warnings

import numpy as np
import pytest
import torch
import torch.nn as nn

import kleros

L = kleros.layers
F = 3


def _x_train() -> torch.Tensor:
    g = torch.Generator().manual_seed(0)
    x = torch.randn(400, F, generator=g)
    x[:, 1] = torch.randint(0, 3, (400,), generator=g).float()  # fewer bins: padding
    return x


def _embeddings(name: str) -> nn.Module:
    torch.manual_seed(0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        if name == "linear":
            return L.LinearEmbeddings(num_features=F, embedding_dim=4)
        if name == "linear_relu":
            return L.LinearReLUEmbeddings(num_features=F, embedding_dim=4)
        if name == "periodic_lite":
            return L.PeriodicEmbeddings(
                num_features=F, embedding_dim=8, num_frequencies=6, frequency_init_scale=0.5,
                lite=True,
            )  # fmt: skip
        if name == "periodic":
            return L.PeriodicEmbeddings(
                num_features=F, embedding_dim=8, num_frequencies=6, frequency_init_scale=0.5,
                activation=False, lite=False,
            )  # fmt: skip
        if name == "ple_encoding":
            return L.PiecewiseLinearEncoding(num_features=F, num_bins=8).estimate_bins_(_x_train())
        if name == "ple_b":
            layer = L.PiecewiseLinearEmbeddings(num_features=F, embedding_dim=4, num_bins=8)
            nn.init.normal_(layer.estimate_bins_(_x_train()).linear.weight)
            return layer
        assert name == "ple_a_two_bins"
        return L.PiecewiseLinearEmbeddings(
            num_features=F, embedding_dim=4, num_bins=2, version="A", activation=True
        ).estimate_bins_(_x_train())


NAMES = [
    "linear",
    "linear_relu",
    "periodic_lite",
    "periodic",
    "ple_encoding",
    "ple_b",
    "ple_a_two_bins",
]


def _model(name: str) -> nn.Sequential:
    embeddings = _embeddings(name)
    head = kleros.layers.IndependentNormal(event_shape=1)
    return nn.Sequential(
        embeddings,
        nn.Flatten(),
        nn.Linear(embeddings.output_shape.numel(), 16),
        nn.ReLU(),
        nn.Linear(16, head.input_size),
        head,
    ).eval()


def _inputs() -> torch.Tensor:
    g = torch.Generator().manual_seed(1)
    corners = torch.tensor([[40.0, -40.0, 40.0], [-40.0, 40.0, -40.0]])
    return torch.cat([torch.randn(9, F, generator=g), 40 * torch.randn(3, F, generator=g), corners])


@pytest.mark.onnx
@pytest.mark.parametrize("name", NAMES)
def test_onnx_round_trip(name: str, tmp_path) -> None:
    ort = pytest.importorskip("onnxruntime")
    model = _model(name)
    path = tmp_path / "m.onnx"
    kleros.serving.export_onnx(model, torch.randn(4, F), path, include_params=True)
    x = _inputs()
    session = ort.InferenceSession(str(path))
    got = dict(
        zip(
            [o.name for o in session.get_outputs()],
            session.run(None, {"x": x.numpy()}),
            strict=True,
        )
    )
    with torch.no_grad():
        params = model(x)
    for key, want in params.items():
        want = want.numpy()
        np.testing.assert_allclose(got[f"params.{key}"], want, rtol=1e-4, atol=1e-5)


@pytest.mark.pt2
@pytest.mark.parametrize("name", NAMES)
def test_pt2_round_trip(name: str, tmp_path) -> None:
    model = _model(name)
    path = tmp_path / "m.pt2"
    kleros.serving.export_pt2(model, torch.randn(4, F), path, summaries=("mean",))
    x = _inputs()
    with torch.no_grad():
        want = model[-1].mean(model(x))
    torch.testing.assert_close(kleros.serving.load_pt2(path)(x)["mean"], want)


def test_export_refuses_a_layer_without_bins(tmp_path) -> None:
    head = kleros.layers.IndependentNormal(event_shape=1)
    model = nn.Sequential(
        L.PiecewiseLinearEncoding(num_features=F, num_bins=4),
        nn.Linear(4 * F, head.input_size),
        head,
    )
    with pytest.raises(ValueError, match="has no bin edges yet"):
        kleros.serving.export_pt2(model, torch.randn(4, F), tmp_path / "m.pt2")
