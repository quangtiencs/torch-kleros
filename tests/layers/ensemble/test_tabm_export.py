"""TabM models export like any backbone: ONNX and torch.export round-trips."""

import numpy as np
import pytest
import torch
import torch.nn as nn

import kleros

L = kleros.layers
D, K = 5, 6

CASES = [(s, a) for s in ("batch", "mini") for a in ("relu", "leaky_relu", "gelu", "silu")]


def _model(sharing: str, activation: str, pruned: bool) -> nn.Sequential:
    torch.manual_seed(0)
    head = L.IndependentNormal(event_shape=1)
    backbone = L.TabMBackbone(
        in_features=D,
        ensemble_size=K,
        num_layers=2,
        hidden_size=16,
        activation=activation,
        sharing=sharing,
        per_member_batches=True,  # eval mode: one row for every member
    )
    proj = L.LinearEnsemble(in_features=16, out_features=head.input_size, ensemble_size=K)
    model = nn.Sequential(backbone, proj, head).eval()
    if pruned:
        L.select_members_(model, [4, 0, 2])
    return model


def _inputs() -> torch.Tensor:
    g = torch.Generator().manual_seed(1)
    return torch.cat([torch.randn(11, D, generator=g), 40 * torch.randn(3, D, generator=g)])


@pytest.mark.onnx
@pytest.mark.parametrize(("sharing", "activation"), CASES)
@pytest.mark.parametrize("pruned", [False, True])
def test_onnx_round_trip(sharing: str, activation: str, pruned: bool, tmp_path) -> None:
    ort = pytest.importorskip("onnxruntime")
    model = _model(sharing, activation, pruned)
    path = tmp_path / "m.onnx"
    kleros.serving.export_onnx(model, torch.randn(4, D), path, include_params=True)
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
    assert got["mean"].shape == (14, 3 if pruned else K, 1)
    for key, want in params.items():
        want = want.numpy()
        scale = max(1.0, float(np.abs(want).max()))
        np.testing.assert_allclose(got[f"params.{key}"], want, rtol=1e-4, atol=1e-5 * scale)


@pytest.mark.pt2
@pytest.mark.parametrize("sharing", ["batch", "mini"])
@pytest.mark.parametrize("pruned", [False, True])
def test_pt2_round_trip(sharing: str, pruned: bool, tmp_path) -> None:
    model = _model(sharing, "relu", pruned)
    head = model[-1]
    path = tmp_path / "m.pt2"
    kleros.serving.export_pt2(model, torch.randn(4, D), path, summaries=("mean",))
    x = _inputs()
    with torch.no_grad():
        want = head.mean(model(x))
    torch.testing.assert_close(kleros.serving.load_pt2(path)(x)["mean"], want)
