"""IndependentHistogram: the training targets, the bounds and their errors (design 0017),
quantile edges and tails (design 0032).

test_contract.py checks the distribution itself against a reference written bin by bin,
with and without tails; this file checks what is specific to the head.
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


def test_auto_edges_are_float32_whatever_the_default_dtype() -> None:
    default = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        head = kleros.layers.IndependentHistogram(bounds="auto")
    finally:
        torch.set_default_dtype(default)
    assert head.edges.dtype == torch.float32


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
        ({"bounds": (0.0, 1.0), "spacing": "log"}, "spacing in"),
        ({"bounds": (0.0, 1.0), "tails": "normal"}, "tails in"),
        ({"bounds": (0.0, 1.0), "spacing": "quantile"}, "spacing='quantile'.*bounds='auto'"),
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
    tailed = kleros.layers.IndependentHistogram(bounds="auto", spacing="quantile", tails="gpd")
    assert repr(tailed) == (
        "IndependentHistogram(event_shape=(), bounds='auto', num_bins=64, spacing='quantile', "
        "tails='gpd')"
    )
    tailed.estimate_target_stats_(torch.randn(1000, generator=torch.Generator().manual_seed(0)))
    kwargs = tailed._constructor_kwargs()
    assert (kwargs["bounds"], kwargs["spacing"], kwargs["tails"]) == ("auto", "quantile", "gpd")


# ---------------------------------------------------------------- quantile edges and tails


def _tailed(**kwargs: object) -> kleros.layers.IndependentHistogram:
    return kleros.layers.IndependentHistogram(
        **{"bounds": "auto", "num_bins": 8, "spacing": "quantile", "tails": "gpd", **kwargs}
    )


def _heavy(n: int, seed: int = 0) -> torch.Tensor:
    """Student's t with 3 degrees of freedom: tails of shape 1/3."""
    g = torch.Generator().manual_seed(seed)
    chi = (torch.randn(3, n, generator=g, dtype=F64) ** 2).sum(0)
    return torch.randn(n, generator=g, dtype=F64) / torch.sqrt(chi / 3)


def test_quantile_edges_are_quantiles_of_the_observed_targets() -> None:
    g = torch.Generator().manual_seed(0)
    y = torch.randn(500, 2, generator=g, dtype=F64) * torch.tensor([1.0, 20.0])
    y[5, 1] = float("nan")
    mask = torch.rand(500, 2, generator=g) < 0.9
    head = _tailed(event_shape=2, tails=None)
    head.estimate_target_stats_(y, mask=mask)
    for j in range(2):
        kept = y[:, j][mask[:, j] & ~torch.isnan(y[:, j])].numpy()
        inner = np.quantile(kept, np.arange(1, 8) / 8)
        np.testing.assert_allclose(head.edges[j, 1:-1].numpy(), inner, rtol=1e-6)
        span = kept.max() - kept.min()
        np.testing.assert_allclose(head.low[j], kept.min() - 0.05 * span, rtol=1e-6)
        np.testing.assert_allclose(head.high[j], kept.max() + 0.05 * span, rtol=1e-6)


def test_repeated_targets_raise_instead_of_an_empty_bin() -> None:
    counts = torch.tensor([0.0] * 60 + [1.0, 2.0, 3.0, 5.0] * 10)
    with pytest.raises(
        ValueError, match=r"coinciding edges at flat element \[0\].*spacing='uniform'"
    ):
        _tailed().estimate_target_stats_(counts)
    _tailed(spacing="uniform").estimate_target_stats_(counts)  # equal bins need no spread


def test_fixed_bounds_give_exponential_tails_with_half_their_mass_in_one_bin() -> None:
    head = _head(tails="gpd")  # bounds (-1, 3), 8 bins of width 0.5
    torch.testing.assert_close(head.tail_scale, torch.full((2,), 0.5 / math.log(2)))
    torch.testing.assert_close(head.tail_shape, torch.zeros(2))
    p = _params(head, rows=3)
    probs = torch.softmax(p["logits"], -1)
    torch.testing.assert_close(head.cdf(p, torch.full((3,), -1.0, dtype=F64)), probs[:, 0] / 2)
    upper = 1 - head.cdf(p, torch.full((3,), 3.0, dtype=F64))
    torch.testing.assert_close(upper, probs[:, -1] / 2)


def test_tails_extend_the_support_and_training_keeps_far_targets() -> None:
    head = _tailed(target_smoothing="none")
    head.estimate_target_stats_(_heavy(4000))
    p = _params(head, rows=4)
    far = torch.tensor([-1e4, -5e3, 6e3, 1e5], dtype=F64)
    lp = head.log_prob(p, far)
    assert torch.isfinite(lp).all()
    torch.testing.assert_close(head.train_nll(p, far), -lp)  # nothing is clamped
    assert torch.all(head.train_nll(p, far) > head.train_nll(p, far / 100))  # all in the tails
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no warning about targets outside the bounds
        kleros.losses.NLLLoss(head)(p, far)


@pytest.mark.parametrize("kind", ["two_hot", "gaussian"])
def test_tailed_targets_follow_the_bins_in_bin_units(kind: str) -> None:
    """The target in bin units; with tails the mass beyond the inner edges goes to them."""
    head = _tailed(target_smoothing=kind, smoothing_width=0.6)
    head.estimate_target_stats_(_heavy(2000))
    edges = head.edges.double().numpy()
    p = _params(head)
    y = torch.linspace(-12.0, 15.0, 16, dtype=F64)
    got = head.train_nll(p, y)
    log_pi = torch.log_softmax(p["logits"], -1).detach().numpy()
    widths = np.diff(edges)
    for i, v in enumerate(y.tolist()):
        j = min(max(int(np.searchsorted(edges[1:-1], v, side="right")), 0), 7)
        u = j + (v - edges[j]) / widths[j]  # linear within the bin and beyond the edges
        if kind == "gaussian":
            cdf = stats.norm.cdf(np.arange(9), loc=u, scale=0.6)
            cdf[0], cdf[-1] = 0.0, 1.0
            t = np.diff(cdf)
        else:
            c = min(max(u - 0.5, 0.0), 7.0)
            lo = min(int(np.floor(c)), 6)
            t = np.zeros(8)
            t[lo], t[lo + 1] = 1 - (c - lo), c - lo
        unit = -float(head.log_prob(p, y)[i]) + float(log_pi[i, j])  # log w, or a tail's
        np.testing.assert_allclose(float(got[i]), -(t * log_pi[i]).sum() + unit, rtol=1e-6)


def test_the_tail_fit_recovers_the_shape_and_scale_of_a_gpd() -> None:
    """Zhang and Stephens' estimator (design 0032, D5) on 2000 distances per tail."""
    g = torch.Generator().manual_seed(0)
    xi, scale = 0.3, 2.0
    u = torch.rand(16_000, generator=g, dtype=F64)
    gpd = scale * torch.expm1(-xi * torch.log(u)) / xi
    sign = torch.where(torch.rand(16_000, generator=g) < 0.5, -1.0, 1.0).to(F64)
    # A uniform bulk on [-1, 1] and a GPD beyond +-1 with probability 1/8 on each side:
    # the quantile edges b_1 and b_7 of 8 bins fall at -1 and 1, where the GPDs start.
    bulk = torch.rand(16_000, generator=g, dtype=F64) * 2 - 1
    outer = torch.rand(16_000, generator=g) < 0.25
    y = torch.where(outer, sign * (1 + gpd), bulk)
    head = _tailed(num_bins=8).estimate_target_stats_(y)
    np.testing.assert_allclose(head.edges[[1, -2]].numpy(), [-1.0, 1.0], atol=0.05)
    assert len(y[y > head.edges[-2]]) > 1900
    # The standard error of the shape at n = 2000 is about (1 + xi) / sqrt(n) = 0.03.
    np.testing.assert_allclose(head.tail_shape.numpy(), [xi, xi], atol=0.1)
    np.testing.assert_allclose(head.tail_scale.numpy(), [scale, scale], rtol=0.15)
    light = _tailed().estimate_target_stats_(torch.randn(20_000, generator=g, dtype=F64))
    assert float(light.tail_shape.max()) < 0.1  # a normal tail: exponential or close


def test_the_tail_shape_is_clamped_and_its_scale_refitted() -> None:
    g = torch.Generator().manual_seed(1)
    u = torch.rand(8000, generator=g, dtype=F64)
    y = torch.where(torch.rand(8000, generator=g) < 0.5, -1.0, 1.0).to(F64) * u**-1.5  # xi 1.5
    head = _tailed().estimate_target_stats_(y)
    torch.testing.assert_close(head.tail_shape, torch.full((2,), 0.75))
    # The scale is the maximum likelihood scale at xi = 0.75: its score vanishes.
    b = head.edges.double()
    d = (y - b[-2])[y > b[-2]]
    s, xi = float(head.tail_scale[1]), 0.75
    score = float((xi * d / (s + xi * d)).sum()) - len(d) * xi / (1 + xi)
    assert abs(score) < 1e-3 * len(d)
    p = _params(head, rows=2)
    assert torch.isfinite(head.mean(p)).all()
    assert torch.isinf(head.stddev(p)).all()  # xi >= 1/2 has no variance


def test_few_targets_beyond_an_edge_give_the_exponential_rule() -> None:
    y = torch.linspace(-1.0, 1.0, 40, dtype=F64)  # 5 targets per bin of 8
    head = _tailed().estimate_target_stats_(y)
    e = head.edges.double()
    want = torch.stack([e[1] - e[0], e[-1] - e[-2]]) / math.log(2)
    torch.testing.assert_close(head.tail_scale.double(), want, rtol=1e-6, atol=0)
    torch.testing.assert_close(head.tail_shape, torch.zeros(2))


def test_tails_survive_a_state_dict_round_trip() -> None:
    head = _tailed(event_shape=2).estimate_target_stats_(_heavy(4000).reshape(2000, 2))
    fresh = _tailed(event_shape=2)
    fresh.load_state_dict(head.state_dict())
    for name in ("edges", "tail_scale", "tail_shape"):
        torch.testing.assert_close(getattr(fresh, name), getattr(head, name))
    raw = torch.randn(3, head.input_size, dtype=F64)
    torch.testing.assert_close(
        fresh.quantiles(fresh(raw), (0.01,)), head.quantiles(head(raw), (0.01,))
    )


def test_a_checkpoint_with_low_and_high_loads_into_edges() -> None:
    """State dicts from before design 0032 stored the bounds, not the edges."""
    head = kleros.layers.IndependentHistogram(bounds="auto", event_shape=2, num_bins=8)
    old = {"low": torch.tensor([-1.0, 0.0]), "high": torch.tensor([3.0, 40.0])}
    head.load_state_dict(old)
    want = kleros.layers.IndependentHistogram(
        bounds=(torch.tensor([-1.0, 0.0]), torch.tensor([3.0, 40.0])), event_shape=2, num_bins=8
    )
    torch.testing.assert_close(head.edges, want.edges)
    raw = torch.randn(4, 16)
    torch.testing.assert_close(head.mean(head(raw)), want.mean(want(raw)))


# ---------------------------------------------------------------- training


def test_training_with_tails_scores_heavy_tailed_targets() -> None:
    """Quantile edges and tails give every heavy-tailed test target a finite density."""
    torch.manual_seed(0)
    g = torch.Generator().manual_seed(0)
    y = _heavy(4000, seed=1).float()
    x = torch.rand(4000, 1, generator=g)
    head = _tailed(num_bins=32).estimate_target_stats_(y)
    model = torch.nn.Sequential(
        torch.nn.Linear(1, 16), torch.nn.SiLU(), torch.nn.Linear(16, 32), head
    )
    loss_fn = kleros.losses.NLLLoss(head)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    for _ in range(200):
        idx = torch.randint(0, 4000, (256,), generator=g)
        optimizer.zero_grad()
        loss_fn(model(x[idx]), y[idx]).backward()
        optimizer.step()
    test = _heavy(20_000, seed=2).float()
    with torch.no_grad():
        p = model(torch.rand(20_000, 1, generator=g))
        lp = head.log_prob(p, test)
        q = head.quantiles(p, (0.01, 0.99))
    assert torch.isfinite(lp).all()
    # 1 % in each tail, within 5 standard errors of a binomial share of 20 000.
    for share in ((test < q[:, 0]).float().mean(), (test > q[:, 1]).float().mean()):
        assert abs(float(share) - 0.01) < 5 * math.sqrt(0.01 * 0.99 / 20_000) + 0.003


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
