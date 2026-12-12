import math

import numpy as np
import pytest
import torch
from scipy import stats

import kleros


def test_centred_log_prob_keeps_float32_accuracy_for_large_counts() -> None:
    head = kleros.layers.IndependentPoisson()
    k = torch.tensor([0.0, 1.0, 50.0, 1e4, 1e6, 3e6])
    rate = k * 1.001 + 0.5
    ref = torch.as_tensor(stats.poisson.logpmf(k.double().numpy(), rate.double().numpy()))
    got = head.log_prob({"rate": rate}, k).double()
    naive = torch.distributions.Poisson(rate).log_prob(k).double()
    assert (got - ref).abs().max() < 1e-3
    assert (naive - ref).abs().max() > 0.05  # the direct form loses this much in float32


def test_integer_targets_in_any_dtype() -> None:
    head = kleros.layers.IndependentPoisson(event_shape=1)
    p = head(torch.zeros(3, 1))
    y_float = torch.tensor([[0.0], [2.0], [5.0]])
    for y in (y_float, y_float.long(), y_float.int()):
        torch.testing.assert_close(head.log_prob(p, y), head.log_prob(p, y_float))
    assert torch.all(head.log_prob(p, torch.tensor([[0.5], [-1.0], [2.5]])) == -torch.inf)


@pytest.mark.parametrize(
    ("head", "p"),
    [
        (kleros.layers.IndependentPoisson, {"rate": [30.0, 1e6]}),
        (kleros.layers.IndependentNegativeBinomial, {"rate": [1e5], "concentration": [0.1]}),
    ],
)
def test_documented_bisection_steps_are_enough(head, p) -> None:
    # The User Guide: levels in [1e-3, 1 - 1e-3] are exact with ceil(log2(32 sigma + 2)).
    p = {k: torch.tensor(v, dtype=torch.float64) for k, v in p.items()}
    levels = (0.001, 0.5, 0.999)
    sigma = float(head().stddev(p).max())
    steps = math.ceil(math.log2(32 * sigma + 2))
    exact = head(bisection_steps=40).quantiles(p, levels)
    assert torch.equal(head(bisection_steps=steps).quantiles(p, levels), exact)


# ---------------------------------------------------------------- max_stddev (design 0021)

COUNT_HEADS = {
    "IndependentPoisson": lambda g: {"rate": 400 * torch.rand(64, generator=g)},
    "IndependentNegativeBinomial": lambda g: {
        "rate": 100 * torch.rand(64, generator=g),
        "concentration": 25 + 100 * torch.rand(64, generator=g),
    },
    "IndependentZeroInflatedPoisson": lambda g: {
        "gate_logits": torch.randn(64, generator=g),
        "rate": 400 * torch.rand(64, generator=g),
    },
    "IndependentZeroInflatedNegativeBinomial": lambda g: {
        "gate_logits": torch.randn(64, generator=g),
        "rate": 100 * torch.rand(64, generator=g),
        "concentration": 25 + 100 * torch.rand(64, generator=g),
    },
}


def _count_params(name: str, dtype: torch.dtype) -> dict[str, torch.Tensor]:
    # Standard deviations of the count component up to 20.
    p = COUNT_HEADS[name](torch.Generator().manual_seed(0))
    return {k: v.to(dtype) for k, v in p.items()}


@pytest.mark.parametrize("name", list(COUNT_HEADS))
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_max_stddev_keeps_the_quantiles_and_samples(name, dtype) -> None:
    cls = getattr(kleros.layers, name)
    head, exact = cls(max_stddev=20.0), cls(bisection_steps=60)
    p = _count_params(name, dtype)
    with torch.no_grad():
        levels = [1e-4, 0.05, 0.5, 0.95, 1 - 1e-4]
        assert torch.equal(head.quantiles(p, levels), exact.quantiles(p, levels))
        info = torch.finfo(dtype)
        u = torch.tensor([info.tiny, 1e-6, 0.3, 1 - 1e-6, 1 - info.eps / 2], dtype=dtype)
        noise = u[:, None].expand(5, 64).contiguous()
        assert torch.equal(head.transform_noise(p, noise), exact.transform_noise(p, noise))


def test_max_stddev_derives_the_steps() -> None:
    head = kleros.layers.IndependentPoisson(max_stddev=10.0)
    assert head._steps(0.05, 0.95) == 7
    info = torch.finfo(torch.float32)
    assert head._steps(info.tiny, 1 - info.eps / 2) == 16  # float32 noise
    assert kleros.layers.IndependentPoisson()._steps(0.05, 0.95) == 30
    assert kleros.layers.IndependentPoisson(bisection_steps=9)._steps(0.05, 0.95) == 9


@pytest.mark.parametrize(
    "kwargs",
    [
        {"bisection_steps": 8, "max_stddev": 10.0},
        {"max_stddev": 0.0},
        {"max_stddev": -1.0},
        {"max_stddev": float("nan")},
        {"max_stddev": True},
        {"bisection_steps": 0},
    ],
)
@pytest.mark.parametrize("name", list(COUNT_HEADS))
def test_max_stddev_rejects_invalid_arguments(name, kwargs) -> None:
    with pytest.raises(ValueError, match="bisection_steps|max_stddev"):
        getattr(kleros.layers, name)(**kwargs)


@pytest.mark.parametrize("name", list(COUNT_HEADS))
def test_max_stddev_warns_beyond_it(name) -> None:
    cls = getattr(kleros.layers, name)
    p = _count_params(name, torch.float64)  # standard deviations up to 20
    y, observed = torch.zeros(64), torch.ones(64, dtype=torch.bool)
    assert cls(max_stddev=25.0)._loss_warnings(p, y, observed) == []
    (message,) = cls(max_stddev=5.0)._export_warnings(p, ("mean",))
    assert "max_stddev=5," in message and "Pass max_stddev=" in message
    assert cls()._export_warnings(p, ()) == []
    assert cls(bisection_steps=8)._export_warnings(p, ()) == []


def test_max_stddev_warns_for_an_infinite_stddev() -> None:
    head = kleros.layers.IndependentNegativeBinomial(max_stddev=10.0)
    p = head(torch.tensor([[100.0, -100.0]]))  # rate 5.5e34, concentration 1e-6
    assert not bool(torch.isfinite(head._stddev(p)).all())
    (message,) = head._export_warnings(p, ())
    assert "up to inf" in message and "No max_stddev covers it" in message


@pytest.mark.onnx
def test_max_stddev_export(tmp_path) -> None:
    import onnxruntime as ort

    torch.manual_seed(0)
    head = kleros.layers.IndependentPoisson(event_shape=1, max_stddev=50.0)
    model = torch.nn.Sequential(torch.nn.Linear(4, head.input_size), head)
    path = tmp_path / "poisson.onnx"
    levels = (0.001, 0.5, 0.999)
    kleros.serving.export_onnx(model, torch.randn(8, 4), path, quantiles=levels)
    sess = ort.InferenceSession(str(path))
    x = torch.cat([torch.randn(11, 4), torch.full((2, 4), 2.0), torch.full((2, 4), -40.0)])
    names = [o.name for o in sess.get_outputs()]
    out = dict(zip(names, sess.run(None, {"x": x.numpy()}), strict=True))
    with torch.no_grad():
        expected = head.quantiles(model(x), levels)
    got = np.stack([out["p0_1"], out["p50"], out["p99_9"]], -1)
    np.testing.assert_array_equal(got, expected.numpy())
