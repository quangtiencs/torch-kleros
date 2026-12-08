"""Random Fourier features export like any layer: ONNX and torch.export round-trips."""

import numpy as np
import pytest
import torch
import torch.nn as nn

import kleros

SUMMARIES = ("mean", "epistemic_stddev")


def _model() -> nn.Sequential:
    torch.manual_seed(0)
    x = torch.randn(200, 3) * torch.tensor([1.0, 5.0, 0.2]) + torch.tensor([0.0, 30.0, -4.0])
    features = kleros.layers.RandomFourierFeatures(in_features=3, out_features=32)
    features.estimate_lengthscale_(x)
    head = kleros.layers.VariationalRegressionNormal(in_features=32, event_shape=1, prior_scale=1.0)
    nn.init.normal_(head.weight_loc)
    return nn.Sequential(features, head).eval()


def _inputs() -> torch.Tensor:
    g = torch.Generator().manual_seed(1)
    corners = torch.tensor([[40.0, -40.0, 40.0], [-40.0, 40.0, -40.0]])
    return torch.cat([torch.randn(9, 3, generator=g), 40 * torch.randn(3, 3, generator=g), corners])


@pytest.mark.onnx
def test_onnx_round_trip(tmp_path) -> None:
    ort = pytest.importorskip("onnxruntime")
    onnx = pytest.importorskip("onnx")
    model = _model()
    path = tmp_path / "m.onnx"
    kleros.serving.export_onnx(model, torch.randn(4, 3), path, summaries=SUMMARIES)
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
    for name in SUMMARIES:
        want = getattr(model[-1], name)(params).numpy()
        np.testing.assert_allclose(got[name], want, rtol=1e-4, atol=1e-5)
    # the frequencies are constants of the graph: nothing is drawn when serving
    ops = {node.op_type for node in onnx.load(str(path)).graph.node}
    assert {"Cos", "Sin"} <= ops
    assert not ops & {"RandomNormal", "RandomNormalLike", "RandomUniform", "RandomUniformLike"}


@pytest.mark.pt2
def test_pt2_round_trip(tmp_path) -> None:
    model = _model()
    path = tmp_path / "m.pt2"
    kleros.serving.export_pt2(model, torch.randn(4, 3), path, summaries=SUMMARIES)
    x = _inputs()
    with torch.no_grad():
        params = model(x)
    served = kleros.serving.load_pt2(path)(x)
    for name in SUMMARIES:
        torch.testing.assert_close(served[name], getattr(model[-1], name)(params))


def test_export_refuses_a_layer_without_a_lengthscale(tmp_path) -> None:
    head = kleros.layers.IndependentNormal(event_shape=1)
    model = nn.Sequential(
        kleros.layers.RandomFourierFeatures(in_features=3, out_features=8),
        nn.Linear(8, head.input_size),
        head,
    )
    with pytest.raises(ValueError, match="has no lengthscale yet"):
        kleros.serving.export_pt2(model, torch.randn(4, 3), tmp_path / "m.pt2")
