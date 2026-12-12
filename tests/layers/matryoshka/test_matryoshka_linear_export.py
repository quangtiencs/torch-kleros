"""MatryoshkaLinear exports like any layer: every size, or one selected size."""

import numpy as np
import pytest
import torch
import torch.nn as nn

import kleros

SUMMARIES = ("mean", "stddev")


def _model(select: int | None) -> nn.Sequential:
    torch.manual_seed(0)
    head = kleros.layers.IndependentNormal(event_shape=2)
    head.estimate_target_stats_(torch.randn(100, 2) * 4 + 30)
    proj = kleros.layers.MatryoshkaLinear(
        in_features=8, out_features=head.input_size, nested_sizes=(2, 4, 8)
    )
    if select is not None:
        proj.select_size_(select)
    return nn.Sequential(nn.Linear(3, 8), nn.Tanh(), proj, head).eval()


def _inputs() -> torch.Tensor:
    g = torch.Generator().manual_seed(1)
    corners = torch.tensor([[60.0, -60.0, 60.0], [-60.0, 60.0, -60.0]])
    return torch.cat([torch.randn(9, 3, generator=g), 40 * torch.randn(3, 3, generator=g), corners])


@pytest.mark.onnx
@pytest.mark.parametrize("select", [None, 4])
def test_onnx_round_trip(tmp_path, select) -> None:
    ort = pytest.importorskip("onnxruntime")
    model = _model(select)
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
        assert got[name].shape == ((14, 2) if select else (14, 3, 2))
        np.testing.assert_allclose(got[name], want, rtol=1e-4, atol=1e-5 * 30)


@pytest.mark.pt2
@pytest.mark.parametrize("select", [None, 2])
def test_pt2_round_trip(tmp_path, select) -> None:
    model = _model(select)
    path = tmp_path / "m.pt2"
    kleros.serving.export_pt2(model, torch.randn(4, 3), path, summaries=SUMMARIES)
    x = _inputs()
    with torch.no_grad():
        params = model(x)
    served = kleros.serving.load_pt2(path)(x)
    for name in SUMMARIES:
        torch.testing.assert_close(served[name], getattr(model[-1], name)(params))
