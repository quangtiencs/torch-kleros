import json

import numpy as np
import pytest
import torch
import torch.nn as nn

import kleros
from kleros.serving import _quantile_name

onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")


@pytest.mark.parametrize(
    ("q", "name"),
    [
        (0.5, "p50"),
        (0.025, "p2_5"),
        (0.9999999, "p99_99999"),
        (1e-7, "p0_00001"),
        (0.1, "p10"),
        (0.999, "p99_9"),
    ],
)
def test_quantile_names(q: float, name: str) -> None:
    assert _quantile_name(q) == name


def test_find_head() -> None:
    head = kleros.layers.IndependentNormal()
    assert kleros.serving.find_head(nn.Sequential(nn.Linear(2, 2), head)) is head
    with pytest.raises(ValueError, match="no distribution head"):
        kleros.serving.find_head(nn.Linear(2, 2))
    two = nn.ModuleList([kleros.layers.IndependentNormal(), kleros.layers.IndependentNormal()])
    with pytest.raises(ValueError, match="2 outermost heads"):
        kleros.serving.find_head(two)


def _model(head=None):
    head = head or kleros.layers.IndependentNormal(event_shape=2, target_loc=5.0)
    return nn.Sequential(nn.Linear(3, 16), nn.Dropout(0.1), nn.Linear(16, head.input_size), head)


def test_defaults_metadata_and_parity(tmp_path) -> None:
    model = _model()
    model.train()
    path = tmp_path / "m.onnx"
    kleros.serving.export_onnx(model, torch.randn(8, 3), path)
    assert model.training and all(m.training for m in model.modules())  # modes restored
    m = onnx.load(path)
    assert [o.name for o in m.graph.output] == ["mean", "p50", "p90"]
    meta = json.loads({p.key: p.value for p in m.metadata_props}["kleros"])
    assert meta["kleros_version"] == kleros.__version__
    assert meta["head"] == {
        "class": "IndependentNormal",
        "kwargs": {"event_shape": [2], "min_positive": 1e-6},
    }
    assert meta["inputs"] == [{"name": "x", "shape": ["batch", 3]}]
    assert meta["outputs"][1] == {"name": "p50", "shape": ["batch", 2], "level": 0.5}
    assert isinstance(meta["opset_version"], int)
    x = torch.randn(5, 3)
    model.eval()
    with torch.no_grad():
        p = model(x)
        expected = [model[-1].mean(p), *model[-1].quantiles(p, (0.5, 0.9)).unbind(-1)]
    got = ort.InferenceSession(str(path)).run(None, {"x": x.numpy()})
    for g, e in zip(got, expected, strict=True):
        np.testing.assert_allclose(g, e.numpy(), rtol=1e-4, atol=1e-5)


def test_exact_levels_in_metadata(tmp_path) -> None:
    path = tmp_path / "m.onnx"
    kleros.serving.export_onnx(_model(), torch.randn(4, 3), path, summaries=(), quantiles=(0.025,))
    meta = json.loads(onnx.load(path).metadata_props[0].value)
    assert meta["outputs"] == [{"name": "p2_5", "shape": ["batch", 2], "level": 0.025}]


def test_input_names_and_noise_inputs(tmp_path) -> None:
    # A model input whose name starts with "noise" got the shape labels of the noise,
    # and a model input named "noise" made a program that no call could feed.
    path = tmp_path / "m.onnx"
    model = _model()
    kleros.serving.export_onnx(
        model, torch.randn(4, 3), path, input_names=("noise_level",), noise_input=True
    )
    meta = json.loads(onnx.load(path).metadata_props[0].value)
    assert meta["inputs"] == [
        {"name": "noise_level", "shape": ["batch", 3]},
        {"name": "noise", "shape": ["samples", "batch", 2]},
    ]
    with pytest.raises(ValueError, match=r"already holds \['noise'\]; rename"):
        kleros.serving.export_onnx(
            model, torch.randn(4, 3), path, input_names=("noise",), noise_input=True
        )


def test_multiple_inputs_need_names(tmp_path) -> None:
    head = kleros.layers.IndependentNormal()

    class TwoInputs(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(4, head.input_size)
            self.head = head

        def forward(self, a: torch.Tensor, b: torch.Tensor) -> dict[str, torch.Tensor]:
            return self.head(self.proj(torch.cat([a, b], -1)))

    model = TwoInputs()
    inputs = (torch.randn(4, 2), torch.randn(4, 2))
    with pytest.raises(ValueError, match="input_names"):
        kleros.serving.export_onnx(model, inputs, tmp_path / "m.onnx")
    kleros.serving.export_onnx(model, inputs, tmp_path / "m.onnx", input_names=("a", "b"))
    sess = ort.InferenceSession(str(tmp_path / "m.onnx"))
    assert [i.name for i in sess.get_inputs()] == ["a", "b"]


def test_errors(tmp_path) -> None:
    model = _model()
    path = tmp_path / "m.onnx"
    with pytest.raises(ValueError, match="batch size >= 2"):
        kleros.serving.export_onnx(model, torch.randn(1, 3), path)
    with pytest.raises(ValueError, match="does not support the summary 'p50'.*quantiles="):
        kleros.serving.export_onnx(model, torch.randn(4, 3), path, summaries=("p50",))
    with pytest.raises(ValueError, match="nothing to export"):
        kleros.serving.export_onnx(model, torch.randn(4, 3), path, summaries=(), quantiles=())
    with pytest.raises(ValueError, match=r"\(0, 1\)"):
        kleros.serving.export_onnx(model, torch.randn(4, 3), path, quantiles=(1.5,))
    head = model[-1]
    not_ending = nn.Sequential(model, nn.Identity())
    wrapped = nn.Sequential(nn.Linear(3, head.input_size), _Unwrap(head))
    with pytest.raises(ValueError, match="end in the head"):
        kleros.serving.export_onnx(wrapped, torch.randn(4, 3), path, head=head)
    kleros.serving.export_onnx(not_ending, torch.randn(4, 3), path)  # Identity passes dicts


class _Unwrap(nn.Module):
    def __init__(self, head: kleros.layers.DistributionHead) -> None:
        super().__init__()
        self.head = head

    def forward(self, raw: torch.Tensor) -> torch.Tensor:
        return self.head(raw)["loc"]


def test_static_batch(tmp_path) -> None:
    path = tmp_path / "m.onnx"
    kleros.serving.export_onnx(_model(), torch.randn(1, 3), path, dynamic_batch=False)
    meta = json.loads(onnx.load(path).metadata_props[0].value)
    assert meta["inputs"] == [{"name": "x", "shape": [1, 3]}]


class _ExposureModel(nn.Module):
    """A count model whose per-row target_scale is an input: the exposure of each row."""

    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.head = kleros.layers.IndependentPoisson()
        self.proj = nn.Linear(3, self.head.input_size)

    def forward(self, x: torch.Tensor, exposure: torch.Tensor) -> dict[str, torch.Tensor]:
        return self.head(self.proj(x), target_scale=0.1 * exposure)


def test_per_row_stats_are_graph_inputs(tmp_path) -> None:
    model = _ExposureModel().eval()
    path = tmp_path / "m.onnx"
    example = (torch.randn(4, 3), torch.rand(4) + 0.5)
    kleros.serving.export_onnx(model, example, path, input_names=("x", "exposure"))
    x = torch.cat([torch.randn(5, 3), torch.tensor([[30.0, -30.0, 30.0]])])
    exposure = torch.tensor([0.1, 0.5, 1.0, 2.0, 10.0, 3.0])
    with torch.no_grad():
        p = model(x, exposure)
        expected = [model.head.mean(p), *model.head.quantiles(p, (0.5, 0.9)).unbind(-1)]
    got = ort.InferenceSession(str(path)).run(None, {"x": x.numpy(), "exposure": exposure.numpy()})
    for g, e in zip(got, expected, strict=True):
        np.testing.assert_allclose(g, e.numpy(), rtol=1e-4, atol=1e-5)
    # A single row, as when one policy is priced.
    one = ort.InferenceSession(str(path)).run(
        None, {"x": x[:1].numpy(), "exposure": exposure[:1].numpy()}
    )
    np.testing.assert_allclose(one[0], expected[0][:1].numpy(), rtol=1e-4, atol=1e-5)


class _Centre(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.offset = nn.Parameter(torch.randn(3, 4))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Both are named "mean" by the exporter: a value, and a folded constant.
        return x - x.mean(-1, keepdim=True) - self.offset.mean(0)


def test_backbone_values_do_not_clash_with_output_names(tmp_path) -> None:
    head = kleros.layers.IndependentNormal(event_shape=1)
    model = nn.Sequential(nn.Linear(4, 4), _Centre(), nn.Linear(4, head.input_size), head).eval()
    path = tmp_path / "m.onnx"
    kleros.serving.export_onnx(model, torch.randn(8, 4), path, summaries=("mean",))
    assert [o.name for o in onnx.load(path).graph.output] == ["mean", "p50", "p90"]
    x = torch.randn(5, 4)
    got = ort.InferenceSession(str(path)).run(None, {"x": x.numpy()})[0]
    with torch.no_grad():
        want = head.mean(model(x)).numpy()
    np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-5)
