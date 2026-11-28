"""export_pt2 and load_pt2: PyTorch programs without ONNX (the contract tests cover every head)."""

import zipfile

import pytest
import torch
import torch.nn as nn

import kleros


def _model(head: kleros.layers.DistributionHead | None = None) -> nn.Sequential:
    torch.manual_seed(0)
    head = kleros.layers.IndependentNormal(event_shape=2) if head is None else head
    return nn.Sequential(nn.Linear(3, 8), nn.SiLU(), nn.Linear(8, head.input_size), head)


def test_defaults_metadata_and_parity(tmp_path) -> None:
    model = _model()
    model.train()
    path = tmp_path / "m.pt2"
    kleros.serving.export_pt2(model, torch.randn(8, 3), path)
    assert model.training and all(m.training for m in model.modules())  # modes restored
    program = kleros.serving.load_pt2(path)
    assert program.format == "exported_program"
    assert program.input_names == ("x",) and program.output_names == ("mean", "p50", "p90")
    meta = program.metadata
    assert meta["format"] == "exported_program" and "opset_version" not in meta
    assert (
        meta["kleros_version"] == kleros.__version__ and meta["torch_version"] == torch.__version__
    )
    assert meta["head"] == {
        "class": "IndependentNormal",
        "kwargs": {"event_shape": [2], "min_positive": 1e-6},
    }
    assert meta["inputs"] == [{"name": "x", "shape": ["batch", 3]}]
    assert meta["outputs"][1] == {"name": "p50", "shape": ["batch", 2], "level": 0.5}
    head = model[-1]
    model.eval()
    x = torch.randn(5, 3)
    with torch.no_grad():
        p = model(x)
        expected = [head.mean(p), *head.quantiles(p, (0.5, 0.9)).unbind(-1)]
    out = program(x)
    for name, want in zip(program.output_names, expected, strict=True):
        torch.testing.assert_close(out[name], want, rtol=0, atol=0)  # the same aten ops


def test_metadata_matches_export_onnx(tmp_path) -> None:
    pytest.importorskip("onnxscript")
    import json

    import onnx

    model = _model()
    kwargs = {"summaries": ("mean", "stddev"), "quantiles": (0.025, 0.5), "noise_input": True}
    kleros.serving.export_onnx(model, torch.randn(4, 3), tmp_path / "m.onnx", **kwargs)
    kleros.serving.export_pt2(model, torch.randn(4, 3), tmp_path / "m.pt2", **kwargs)
    onnx_meta = json.loads(onnx.load(tmp_path / "m.onnx").metadata_props[0].value)
    pt2_meta = dict(kleros.serving.load_pt2(tmp_path / "m.pt2").metadata)
    del onnx_meta["opset_version"], pt2_meta["format"]
    assert pt2_meta == onnx_meta


def test_integer_outputs_and_named_inputs(tmp_path) -> None:
    head = kleros.layers.IndependentCategorical(num_categories=3)

    class TwoInputs(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(3, head.input_size)
            self.head = head

        def forward(self, a: torch.Tensor, b: torch.Tensor) -> dict[str, torch.Tensor]:
            return self.head(self.proj(a * b))

    model = TwoInputs()
    path = tmp_path / "m.pt2"
    example = (torch.randn(4, 3), torch.randn(4, 3))
    kleros.serving.export_pt2(
        model, example, path, summaries=("probs", "mode"), input_names=("a", "b")
    )
    program = kleros.serving.load_pt2(path)
    a, b = torch.randn(6, 3), torch.randn(6, 3)
    out = program({"b": b, "a": a})  # by name, in any order
    with torch.no_grad():
        p = model(a, b)
    assert out["mode"].dtype == torch.int64
    torch.testing.assert_close(out["mode"], head.mode(p))
    torch.testing.assert_close(out["probs"], head.probs(p))


def test_static_batch(tmp_path) -> None:
    path = tmp_path / "m.pt2"
    kleros.serving.export_pt2(_model(), torch.randn(1, 3), path, dynamic_batch=False)
    program = kleros.serving.load_pt2(path)
    assert program.metadata["inputs"] == [{"name": "x", "shape": [1, 3]}]
    assert program(torch.randn(1, 3))["mean"].shape == (1, 2)


def test_errors(tmp_path) -> None:
    model, path = _model(), tmp_path / "m.pt2"
    with pytest.raises(ValueError, match="inductor_configs only applies with aoti=True"):
        kleros.serving.export_pt2(model, torch.randn(4, 3), path, inductor_configs={})
    with pytest.raises(ValueError, match="does not support the summary 'probs'"):
        kleros.serving.export_pt2(model, torch.randn(4, 3), path, summaries=("probs",))
    with pytest.raises(ValueError, match="batch size >= 2"):
        kleros.serving.export_pt2(model, torch.randn(1, 3), path)
    kleros.serving.export_pt2(model, torch.randn(4, 3), path)
    program = kleros.serving.load_pt2(path)
    with pytest.raises(ValueError, match=r"takes the inputs \['x'\], got \['y'\]"):
        program({"y": torch.randn(2, 3)})
    (tmp_path / "text.pt2").write_text("not an archive")
    with pytest.raises(ValueError, match="not a .pt2 archive"):
        kleros.serving.load_pt2(tmp_path / "text.pt2")
    plain = torch.export.export(nn.Linear(3, 2), (torch.randn(4, 3),))
    torch.export.save(plain, tmp_path / "plain.pt2")
    with pytest.raises(ValueError, match="has no kleros metadata"):
        kleros.serving.load_pt2(tmp_path / "plain.pt2")
    assert zipfile.is_zipfile(path)


@pytest.mark.aoti
@pytest.mark.parametrize(
    "head",
    [
        kleros.layers.IndependentNormal(event_shape=2),
        kleros.layers.IndependentGamma(event_shape=2, bisection_steps=12),
        kleros.layers.IndependentMixtureNormal(event_shape=2, num_components=2),
    ],
    ids=repr,
)
def test_aoti_round_trip(head: kleros.layers.DistributionHead, tmp_path) -> None:
    model = _model(head)
    path = tmp_path / "m.pt2"
    summaries = head.supported_summaries()
    kleros.serving.export_pt2(
        model,
        torch.randn(8, 3),
        path,
        summaries=summaries,
        quantiles=(0.1, 0.9),
        noise_input=True,
        aoti=True,
        inductor_configs={"aot_inductor.metadata": {"owner": "test"}},
    )
    program = kleros.serving.load_pt2(path)
    assert program.format == "aoti" and program.metadata["format"] == "aoti"
    assert program.metadata["head"]["class"] == type(head).__name__
    x = torch.cat([torch.randn(13, 3), torch.full((2, 3), 30.0)])
    model.eval()
    with torch.no_grad():
        p = model(x)
        noise = head.base_noise(p, (4,), generator=torch.Generator().manual_seed(0))
        expected = {s: getattr(head, s)(p) for s in summaries}
        expected.update(p10=head.quantile(p, 0.1), p90=head.quantile(p, 0.9))
        expected["sample"] = head.transform_noise(p, noise)
    feeds = {"x": x}
    if isinstance(noise, dict):
        feeds.update({f"noise.{k}": v for k, v in noise.items()})
    else:
        feeds["noise"] = noise
    out = program(feeds)
    for key, want in expected.items():
        torch.testing.assert_close(out[key], want, rtol=1e-4, atol=1e-5, msg=key)


def test_per_row_stats_are_program_inputs(tmp_path) -> None:
    head = kleros.layers.IndependentNormal(event_shape=1)

    class Baseline(nn.Module):
        """A residual model: target_loc is a baseline prediction passed with each row."""

        def __init__(self) -> None:
            super().__init__()
            torch.manual_seed(0)
            self.head = head
            self.proj = nn.Linear(3, head.input_size)

        def forward(self, x: torch.Tensor, baseline: torch.Tensor) -> dict[str, torch.Tensor]:
            return self.head(self.proj(x), target_loc=baseline)

    model = Baseline().eval()
    path = tmp_path / "m.pt2"
    kleros.serving.export_pt2(
        model, (torch.randn(4, 3), torch.randn(4, 1)), path, input_names=("x", "baseline")
    )
    program = kleros.serving.load_pt2(path)
    assert program.input_names == ("x", "baseline")
    x, baseline = torch.randn(6, 3), 1e4 * torch.randn(6, 1)
    with torch.no_grad():
        want = head.mean(model(x, baseline))
    torch.testing.assert_close(program({"x": x, "baseline": baseline})["mean"], want)
