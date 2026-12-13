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


def _poisson_quantile(lam: np.ndarray, q: np.ndarray) -> np.ndarray:
    """min{k : F(k) >= q} in float64 by a local search, the survival function above 1/2."""
    from scipy import special

    k = np.maximum(stats.poisson.ppf(q, lam) - 3, 0)
    up = q > 0.5

    def ok(k):
        return np.where(up, special.pdtrc(k, lam) <= 1 - q, special.pdtr(k, lam) >= q)

    while not ok(k).all():
        k = np.where(ok(k), k, k + 1)
    while ((k > 0) & ok(np.maximum(k - 1, 0))).any():
        k = np.where((k > 0) & ok(np.maximum(k - 1, 0)), k - 1, k)
    return k


def test_signed_root_brackets_the_quantile() -> None:
    # F(k - 1) <= Phi(G(k)) <= F(k) (Harremoes 2016, Cor. 3): the quantile is ceil(x) - 1
    # or ceil(x) for the root x of G(x) = Phi^-1(q) (design 0024, D1).
    from kleros import _math

    rng = np.random.default_rng(0)
    lam = np.exp(rng.uniform(np.log(1e-4), np.log(1e6), 20_000))
    q = rng.uniform(1e-4, 1 - 1e-4, lam.size)
    x = _math.poisson_signed_root(torch.tensor(lam), torch.tensor(stats.norm.ppf(q))).numpy()
    k = _poisson_quantile(lam, q)
    assert np.all((k == np.ceil(x)) | (k == np.ceil(x) - 1))


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_quantiles_are_exact(dtype) -> None:
    """Signed root and two bisection steps (design 0024, D1), rates 1e-4 to 1e6."""
    head = kleros.layers.IndependentPoisson()
    rate = torch.logspace(-4, 6, 400, dtype=dtype)
    levels = [1e-4, 1e-3, 0.05, 0.5, 0.95, 0.999, 1 - 1e-4]
    got = head.quantiles({"rate": rate}, levels).double().numpy()
    lam = rate.double().numpy()[:, None]
    q = np.broadcast_to(np.array(levels), got.shape)
    want = _poisson_quantile(np.broadcast_to(lam, got.shape), q)
    wrong = got != want
    if dtype == torch.float64:
        assert not wrong.any()
        return
    # float32: off by one only where the float32 cdf cannot tell q from a jump of F, as in
    # 0.16.0 (the same six cases, all at q = 1e-4): the distance of q to F(got) stays
    # within the accuracy of the float32 incomplete gamma function.
    assert np.abs(got - want).max() <= 1
    near = stats.poisson.cdf(np.minimum(got, want), np.broadcast_to(lam, got.shape))
    assert np.abs(near - q)[wrong].max() <= 2e-6


@pytest.mark.parametrize("name", ["IndependentPoisson", "IndependentZeroInflatedPoisson"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_noise_at_the_extreme_levels_stays_near_the_quantile(name, dtype) -> None:
    # The 30-step bisection between Cantelli brackets ended up to 1e5 counts off at levels
    # the cdf cannot resolve; the signed root stays within two counts of the quantile.
    head = getattr(kleros.layers, name)()
    rate = torch.logspace(-3, 6, 64, dtype=dtype)
    p = {"rate": rate}
    if name == "IndependentZeroInflatedPoisson":
        p["gate_logits"] = torch.full_like(rate, -30.0)  # no structural zeros
    info = torch.finfo(dtype)
    u = torch.tensor([info.tiny, 1e-30, 1e-7, 1 - 1e-6, 1 - info.eps / 2], dtype=dtype)
    got = head.transform_noise(p, u[:, None].expand(5, 64).contiguous()).double().numpy()
    q = np.broadcast_to(u.double().numpy()[:, None], got.shape)
    pi = torch.sigmoid(p.get("gate_logits", torch.full_like(rate, -torch.inf))).double()
    pi = np.broadcast_to(pi.numpy(), got.shape)
    level = np.where(q > pi, (q - pi) / (1 - pi), 0.5)
    base = _poisson_quantile(np.broadcast_to(rate.double().numpy(), got.shape), level)
    want = np.where(q > pi, base, 0)
    assert np.isfinite(got).all() and np.abs(got - want).max() <= 2


def test_zero_inflated_quantiles_follow_the_base() -> None:
    zip_head = kleros.layers.IndependentZeroInflatedPoisson()
    g = torch.Generator().manual_seed(0)
    rate = torch.exp(10 * torch.rand(500, generator=g, dtype=torch.float64) - 3)
    gate = torch.randn(500, generator=g, dtype=torch.float64)
    levels = [1e-4, 0.05, 0.3, 0.5, 0.9, 1 - 1e-4]
    got = zip_head.quantiles({"gate_logits": gate, "rate": rate}, levels).numpy()
    pi = torch.sigmoid(gate).numpy()[:, None]
    q = np.broadcast_to(np.array(levels), got.shape)
    level = np.clip((q - pi) / (1 - pi), 1e-300, 1)
    want = np.where(
        q > pi, _poisson_quantile(np.broadcast_to(rate.numpy()[:, None], q.shape), level), 0
    )
    assert np.array_equal(got, want)


@pytest.mark.onnx
@pytest.mark.parametrize("name", ["IndependentPoisson", "IndependentZeroInflatedPoisson"])
def test_signed_root_quantiles_export(tmp_path, name) -> None:
    import onnxruntime as ort

    torch.manual_seed(0)
    head = getattr(kleros.layers, name)(event_shape=1, target_scale=50.0)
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


# ---------------------------------------------------------------- max_stddev (design 0021)

COUNT_HEADS = {
    "IndependentNegativeBinomial": lambda g: {
        "rate": 100 * torch.rand(64, generator=g),
        "concentration": 25 + 100 * torch.rand(64, generator=g),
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
    nb = kleros.layers.IndependentNegativeBinomial
    head = nb(max_stddev=10.0)
    assert head._steps(0.05, 0.95) == 7
    info = torch.finfo(torch.float32)
    assert head._steps(info.tiny, 1 - info.eps / 2) == 16  # float32 noise
    assert nb()._steps(0.05, 0.95) == 30
    assert nb(bisection_steps=9)._steps(0.05, 0.95) == 9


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
