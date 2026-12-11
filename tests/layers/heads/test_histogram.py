"""IndependentHistogram: the training targets, the bounds and their errors (design 0017).

test_contract.py checks the distribution itself against a reference written bin by bin;
this file checks what is specific to the head.
"""

import io
import json
import math
import warnings

import numpy as np
import pytest
import torch
from scipy import stats
from torch import nn

import kleros

F64 = torch.float64


def _head(**kwargs: object) -> kleros.layers.IndependentHistogram:
    return kleros.layers.IndependentHistogram(**{"bounds": (-1.0, 3.0), "num_bins": 8, **kwargs})


def _params(head, rows: int = 16, seed: int = 0) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    return head(torch.randn(rows, head.input_size, generator=g, dtype=F64))


def _target(kind: str, y: float, low: float, high: float, k: int, width: float) -> np.ndarray:
    """The target over the bins, written from its definition on the edges."""
    edges = np.linspace(low, high, k + 1)
    y = min(max(y, low), high)
    t = np.zeros(k)
    if kind == "none":
        t[min(int(np.searchsorted(edges, y, side="right")) - 1, k - 1)] = 1.0
    elif kind == "two_hot":
        centres = (edges[:-1] + edges[1:]) / 2
        yc = min(max(y, centres[0]), centres[-1])
        i = min(int(np.searchsorted(centres, yc, side="right")) - 1, k - 2)
        share = (yc - centres[i]) / (centres[i + 1] - centres[i])
        t[i], t[i + 1] = 1 - share, share
    else:
        sigma = width * (edges[1] - edges[0])
        mass = np.diff(stats.norm.cdf(edges, loc=y, scale=sigma))
        t = mass / mass.sum()
    return t


# ---------------------------------------------------------------- the training targets


@pytest.mark.parametrize("kind", ["none", "two_hot", "gaussian"])
def test_train_nll_is_the_cross_entropy_of_its_target(kind: str) -> None:
    head = _head(target_smoothing=kind, smoothing_width=0.6)
    p = _params(head)
    y = torch.linspace(-1.7, 3.4, 16, dtype=F64)  # both bounds crossed
    got = head.train_nll(p, y)
    log_pi = torch.log_softmax(p["logits"], -1).detach().numpy()
    for i in range(16):
        t = _target(kind, float(y[i]), -1.0, 3.0, 8, 0.6)
        want = -(t * log_pi[i]).sum() + math.log(0.5)
        np.testing.assert_allclose(float(got[i]), want, rtol=1e-6)


def test_two_hot_target_keeps_the_mean() -> None:
    edges = np.linspace(-1.0, 3.0, 9)
    centres = (edges[:-1] + edges[1:]) / 2
    for y in np.linspace(centres[0], centres[-1], 13):
        np.testing.assert_allclose(_target("two_hot", y, -1.0, 3.0, 8, 0.0) @ centres, y)


@pytest.mark.parametrize("kind", ["none", "gaussian"])
def test_train_nll_minimum_is_the_frequencies_of_the_target(kind: str) -> None:
    """With logits free, the loss is minimal where the probabilities are the mean target."""
    head = _head(target_smoothing=kind)
    y = torch.tensor([-0.3, 0.1, 0.2, 1.4, 1.5, 2.9], dtype=F64)
    mean_target = np.mean([_target(kind, float(v), -1.0, 3.0, 8, 0.75) for v in y], 0)
    logits = torch.log(torch.as_tensor(mean_target).clamp(min=1e-300)).requires_grad_()
    loss = head.train_nll({"logits": logits.expand(6, 8)}, y).mean()
    (grad,) = torch.autograd.grad(loss, logits)
    torch.testing.assert_close(grad, torch.zeros_like(grad), rtol=0, atol=1e-12)


def test_none_equals_minus_log_prob() -> None:
    head = _head(target_smoothing="none")
    p = _params(head)
    y = head.sample(p, generator=torch.Generator().manual_seed(1))
    torch.testing.assert_close(head.train_nll(p, y), -head.log_prob(p, y))


def test_smoothing_leaves_log_prob_and_the_summaries_alone() -> None:
    p = _params(_head())
    y = torch.linspace(-0.9, 2.9, 16, dtype=F64)
    heads = [_head(target_smoothing=k) for k in ("none", "two_hot", "gaussian")]
    for head in heads[1:]:
        torch.testing.assert_close(head.log_prob(p, y), heads[0].log_prob(p, y))
        torch.testing.assert_close(head.quantiles(p, (0.1, 0.9)), heads[0].quantiles(p, (0.1, 0.9)))


# ---------------------------------------------------------------- targets outside the bounds


def test_targets_outside_are_clamped_in_training_and_minus_inf_in_log_prob() -> None:
    head = _head(target_smoothing="none")
    p = _params(head, rows=2)
    torch.testing.assert_close(
        head.train_nll(p, torch.tensor([-50.0, 80.0], dtype=F64)),
        head.train_nll(p, torch.tensor([-1.0, 3.0], dtype=F64)),
    )
    assert torch.all(head.log_prob(p, torch.tensor([-1.01, 3.01], dtype=F64)) == -math.inf)
    assert torch.isfinite(head.log_prob(p, torch.tensor([-1.0, 3.0], dtype=F64))).all()


def test_the_loss_warns_once_about_targets_outside() -> None:
    head = _head()
    loss_fn = kleros.losses.NLLLoss(head)
    p = _params(head, rows=4)
    y = torch.tensor([0.0, 5.0, 1.0, -9.0], dtype=F64)
    with pytest.warns(UserWarning, match=r"2 of 4 observed targets .* outside the bounds"):
        loss_fn(p, y)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        loss_fn(p, y)  # once per loss
        kleros.losses.NLLLoss(head)(p, torch.zeros(4, dtype=F64))  # none outside


def test_a_masked_target_outside_does_not_warn() -> None:
    head = _head()
    p = _params(head, rows=2)
    y = torch.tensor([0.0, float("nan")], dtype=F64)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        loss = kleros.losses.NLLLoss(head)(p, y, mask=torch.tensor([True, False]))
    assert torch.isfinite(loss)


# ---------------------------------------------------------------- bounds="auto"


def test_auto_bounds_span_the_targets_with_a_margin() -> None:
    head = kleros.layers.IndependentHistogram(bounds="auto", event_shape=2, num_bins=4)
    y = torch.tensor([[0.0, -3.0], [10.0, 1.0], [float("nan"), 50.0], [4.0, 0.0]])
    mask = torch.tensor([True, True, False, True])
    head.estimate_target_stats_(y, mask=mask)
    torch.testing.assert_close(head.low, torch.tensor([-0.5, -3.2]))
    torch.testing.assert_close(head.high, torch.tensor([10.5, 1.2]))
    assert head.low.dtype == torch.float32


def test_robust_bounds_are_quantiles_of_the_observed_targets() -> None:
    g = torch.Generator().manual_seed(0)
    y = torch.randn(400, 2, generator=g, dtype=F64) ** 3  # heavy tails
    y[3, 0] = float("nan")
    mask = torch.rand(400, 2, generator=g) < 0.8
    head = kleros.layers.IndependentHistogram(bounds="auto", event_shape=2, num_bins=4)
    head.estimate_target_stats_(y, mask=mask, robust=True)
    for j in range(2):
        kept = y[:, j][mask[:, j] & ~torch.isnan(y[:, j])].numpy()
        low, high = np.quantile(kept, [0.005, 0.995])
        assert head.low[j].item() == pytest.approx(low, rel=1e-6)
        assert head.high[j].item() == pytest.approx(high, rel=1e-6)
    # Narrower than the range of every target, which robust=False widens by 5 %.
    full = kleros.layers.IndependentHistogram(bounds="auto", event_shape=2, num_bins=4)
    full.estimate_target_stats_(y, mask=mask)
    assert bool((head.high - head.low < full.high - full.low).all())


def test_auto_bounds_must_be_estimated_first() -> None:
    head = kleros.layers.IndependentHistogram(bounds="auto")
    with pytest.raises(RuntimeError, match=r"no bounds yet: call head.estimate_target_stats_"):
        head(torch.zeros(2, head.input_size))
    with pytest.raises(RuntimeError, match="no bounds yet"):
        head.mean({"logits": torch.zeros(2, head.num_bins)})
    head.estimate_target_stats_(torch.tensor([0.0, 1.0]))
    assert head(torch.zeros(2, head.input_size))["logits"].shape == (2, 64)


def test_auto_bounds_survive_a_state_dict_round_trip() -> None:
    head = kleros.layers.IndependentHistogram(bounds="auto", num_bins=8)
    head.estimate_target_stats_(torch.tensor([2.0, 5.0, 3.0]))
    buffer = io.BytesIO()
    torch.save(head.state_dict(), buffer)
    buffer.seek(0)
    fresh = kleros.layers.IndependentHistogram(bounds="auto", num_bins=8)
    fresh.load_state_dict(torch.load(buffer))
    raw = torch.randn(3, 8)
    torch.testing.assert_close(fresh.mean(fresh(raw)), head.mean(head(raw)))


@pytest.mark.onnx
def test_auto_bounds_are_served_after_a_state_dict_round_trip(tmp_path) -> None:
    import onnx
    import onnxruntime as ort

    head = kleros.layers.IndependentHistogram(bounds="auto", event_shape=2, num_bins=8)
    y = torch.randn(64, 2, generator=torch.Generator().manual_seed(0)) * torch.tensor([1.0, 30.0])
    head.estimate_target_stats_(y + torch.tensor([0.0, 100.0]))
    # The path of a trained model: save, then load into a fresh head that has no bounds yet.
    torch.manual_seed(0)
    trained = nn.Sequential(nn.Linear(4, head.input_size), head)
    buffer = io.BytesIO()
    torch.save(trained.state_dict(), buffer)
    buffer.seek(0)
    fresh = kleros.layers.IndependentHistogram(bounds="auto", event_shape=2, num_bins=8)
    model = nn.Sequential(nn.Linear(4, fresh.input_size), fresh).eval()
    model.load_state_dict(torch.load(buffer))
    path = tmp_path / "histogram.onnx"
    levels = (0.01, 0.5, 0.99)
    kleros.serving.export_onnx(
        model,
        torch.randn(8, 4),
        path,
        summaries=("mean", "stddev"),
        quantiles=levels,
        include_params=True,
    )
    meta = json.loads(onnx.load(str(path)).metadata_props[0].value)
    low, high = head.low.tolist(), head.high.tolist()
    assert meta["head"]["kwargs"]["bounds"] == [low, high]
    session = ort.InferenceSession(str(path))
    x = torch.cat([torch.randn(11, 4), torch.full((2, 4), 40.0), torch.full((2, 4), -40.0)])
    names = [o.name for o in session.get_outputs()]
    out = dict(zip(names, session.run(None, {"x": x.numpy()}), strict=True))
    with torch.no_grad():
        p = model(x)
        expected = {"mean": head.mean(p), "stddev": head.stddev(p)}
        qs = head.quantiles(p, levels)
    quantile_names = [n for n in names if n.startswith("p") and not n.startswith("params.")]
    assert len(quantile_names) == len(levels)
    for i, name in enumerate(quantile_names):
        expected[name] = qs[..., i]
    np.testing.assert_allclose(out["params.logits"], p["logits"].numpy(), rtol=1e-4, atol=1e-5)
    width = float((head.high - head.low).max())  # the scale of the target, as in SPEC tests
    for name, want in expected.items():
        np.testing.assert_allclose(
            out[name], want.numpy(), rtol=1e-4, atol=1e-5 * width, err_msg=name
        )
    # The served values lie within the estimated bounds, not within the NaN of a fresh head.
    assert np.all(out["mean"] >= np.array(low)) and np.all(out["mean"] <= np.array(high))


def test_auto_bounds_errors() -> None:
    head = kleros.layers.IndependentHistogram(bounds="auto", event_shape=2)
    with pytest.raises(ValueError, match="zero spread"):
        head.estimate_target_stats_(torch.ones(5, 2))
    with pytest.raises(ValueError, match="infinite"):
        head.estimate_target_stats_(torch.tensor([[0.0, 1.0], [math.inf, 2.0]]))
    with pytest.raises(ValueError, match="event_shape"):
        head.estimate_target_stats_(torch.ones(5, 3))
    with pytest.raises(ValueError, match="zero spread.*or use robust=False"):
        head.estimate_target_stats_(torch.ones(5, 2), robust=True)
    with pytest.raises(ValueError, match="no observed value"):
        head.estimate_target_stats_(torch.ones(5, 2), mask=torch.zeros(5, 2, dtype=torch.bool))
    with pytest.raises(TypeError, match="bool"):
        head.estimate_target_stats_(torch.randn(5, 2), mask=torch.ones(5))
    with pytest.raises(TypeError, match="fixed bounds .* bounds='auto'"):
        _head().estimate_target_stats_(torch.randn(5))


# ---------------------------------------------------------------- constructor


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"bounds": None}, r"needs bounds: pass bounds=\(low, high\).*bounds='auto'"),
        ({}, "needs bounds"),
        ({"bounds": "minmax"}, "takes bounds='auto' or a pair"),
        ({"bounds": (0.0, 1.0, 2.0)}, "a pair"),
        ({"bounds": (1.0, 1.0)}, "high > low"),
        ({"bounds": (0.0, math.inf)}, "finite"),
        ({"bounds": (0.0, torch.ones(3))}, "scalar or exactly event_shape"),
        ({"bounds": (0.0, 1.0), "num_bins": 1}, "num_bins >= 2"),
        ({"bounds": (0.0, 1.0), "num_bins": 8.0}, "int num_bins"),
        ({"bounds": (0.0, 1.0), "target_smoothing": "label"}, "target_smoothing in"),
        ({"bounds": (0.0, 1.0), "smoothing_width": 0.0}, "smoothing_width > 0"),
    ],
)
def test_constructor_errors(kwargs: dict[str, object], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        kleros.layers.IndependentHistogram(**kwargs)


def test_repr_and_export_metadata() -> None:
    head = _head(event_shape=2)
    assert repr(head) == "IndependentHistogram(event_shape=2, bounds=(-1.0, 3.0), num_bins=8)"
    kwargs = json.loads(json.dumps(head._constructor_kwargs()))
    assert kleros.layers.IndependentHistogram(**{**kwargs, "bounds": tuple(kwargs["bounds"])})
    per_element = _head(event_shape=2, bounds=(torch.tensor([0.0, 1.0]), 5.0))
    assert per_element._constructor_kwargs()["bounds"] == [[0.0, 1.0], [5.0, 5.0]]
    auto = kleros.layers.IndependentHistogram(bounds="auto")
    assert auto._constructor_kwargs()["bounds"] == "auto"
    auto.estimate_target_stats_(torch.tensor([0.0, 10.0]))
    assert auto._constructor_kwargs()["bounds"] == [-0.5, 10.5]


# ---------------------------------------------------------------- training


def test_training_recovers_a_bimodal_target() -> None:
    """A network learns two modes that no single family of the head's neighbours fits."""
    torch.manual_seed(0)
    g = torch.Generator().manual_seed(0)
    x = torch.rand(4000, 1, generator=g) * 2 - 1
    sign = torch.where(torch.rand(4000, generator=g) < 0.5, -1.0, 1.0)
    y = sign * (1 + 0.3 * x[:, 0]) + 0.1 * torch.randn(4000, generator=g)
    head = kleros.layers.IndependentHistogram(bounds="auto", num_bins=32)
    head.estimate_target_stats_(y)
    model = torch.nn.Sequential(
        torch.nn.Linear(1, 32), torch.nn.SiLU(), torch.nn.Linear(32, head.input_size), head
    )
    loss_fn = kleros.losses.NLLLoss(head)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    for _ in range(300):
        idx = torch.randint(0, 4000, (256,), generator=g)
        optimizer.zero_grad()
        loss_fn(model(x[idx]), y[idx]).backward()
        optimizer.step()
    with torch.no_grad():
        p = model(torch.zeros(1, 1))
        q = head.quantiles(p, (0.25, 0.75))[0]
        middle = head.cdf(p, torch.tensor([0.3])) - head.cdf(p, torch.tensor([-0.3]))
    assert abs(float(q[0]) + 1) < 0.15 and abs(float(q[1]) - 1) < 0.15
    assert float(middle) < 0.05  # little mass between the modes
