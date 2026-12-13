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
@pytest.mark.parametrize(
    "name",
    [
        "IndependentPoisson",
        "IndependentZeroInflatedPoisson",
        "IndependentNegativeBinomial",
        "IndependentZeroInflatedNegativeBinomial",
    ],
)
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
    # The float32 incomplete beta function of onnxruntime can differ by an ulp from
    # PyTorch's, which moves a quantile by one where q sits on a jump of the cdf.
    atol = 1.0 if "NegativeBinomial" in name else 0.0
    np.testing.assert_allclose(got, expected.numpy(), rtol=0, atol=atol)


# ------------------------------------------------- negative binomial (design 0024, D3)


def _nb_cdf(k: np.ndarray, mu: np.ndarray, r: np.ndarray) -> np.ndarray:
    from scipy import special

    kk = np.floor(k)
    c = special.betainc(r, np.maximum(kk, 0) + 1, r / (r + mu))
    return np.where(kk < 0, 0.0, c)


def _nb_sf(k: np.ndarray, mu: np.ndarray, r: np.ndarray) -> np.ndarray:
    from scipy import special

    kk = np.floor(k)
    s = special.betainc(np.maximum(kk, 0) + 1, r, mu / (r + mu))
    return np.where(kk < 0, 1.0, s)


def _negative_binomial_quantile(mu: np.ndarray, r: np.ndarray, q: np.ndarray) -> np.ndarray:
    """min{k : F(k) >= q} in float64 by integer bisection, the survival function above 1/2."""
    up = q > 0.5

    def ok(k):
        return np.where(up, _nb_sf(k, mu, r) <= 1 - q, _nb_cdf(k, mu, r) >= q)

    lo, hi = np.full(q.shape, -1.0), np.maximum(np.ceil(mu), 1.0)
    while not ok(hi).all():
        hi = np.where(ok(hi), hi, 2 * hi)
    while (hi - lo > 1).any():
        mid = np.floor((lo + hi) / 2)
        good = ok(mid)
        lo, hi = np.where(good, lo, mid), np.where(good, mid, hi)
    return hi


def _nb_level_error(k, mu, r, q) -> np.ndarray:
    """Distance of q to [F(k - 1), F(k)]: 0 for the exact quantile."""
    below, at = _nb_cdf(k - 1, mu, r), _nb_cdf(k, mu, r)
    return np.maximum(np.maximum(below - q, q - at), 0.0)


def test_negative_binomial_signed_root_brackets_the_quantile() -> None:
    # P(Y < m) <= q <= P(Y <= m) for the root m of G(m) = G_gamma(x_q) (Harremoes 2016,
    # Theorem 7.1): the quantile is ceil(m) - 1 or ceil(m).
    from scipy import special

    from kleros import _math

    rng = np.random.default_rng(0)
    mu = np.exp(rng.uniform(np.log(1e-3), np.log(1e6), 20_000))
    r = np.exp(rng.uniform(np.log(0.05), np.log(1e4), mu.size))
    q = rng.uniform(1e-4, 1 - 1e-4, mu.size)
    x_gamma = np.where(q <= 0.5, special.gammaincinv(r, q), special.gammainccinv(r, 1 - q)) * (
        mu / r
    )
    m = _math.negative_binomial_signed_root(
        torch.tensor(mu), torch.tensor(r), torch.tensor(x_gamma)
    ).numpy()
    k = _negative_binomial_quantile(mu, r, q)
    assert np.all((k == np.ceil(m)) | (k == np.ceil(m) - 1))


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_negative_binomial_quantiles_are_exact(dtype) -> None:
    """Means 1e-3 to 1e6 and concentrations 0.1 to 1e4, at any standard deviation."""
    head = kleros.layers.IndependentNegativeBinomial()
    grid = torch.cartesian_prod(torch.logspace(-3, 6, 40), torch.logspace(-1, 4, 12))
    p = {"rate": grid[:, 0].to(dtype), "concentration": grid[:, 1].to(dtype)}
    levels = [1e-4, 1e-3, 0.05, 0.5, 0.95, 0.999, 1 - 1e-4]
    got = head.quantiles(p, levels).double().numpy()
    mu, r = (np.broadcast_to(v.double().numpy()[:, None], got.shape) for v in p.values())
    q = np.broadcast_to(np.array(levels), got.shape)
    want = _negative_binomial_quantile(mu, r, q)
    # Off only where the cdf cannot tell q from a jump of F, as in 0.16.0 (36 of 3 360 in
    # float64, at most 2 counts off): within the accuracy of the incomplete beta function,
    # 1e-6 in float64, the special tier in float32.
    tol = 1e-6 if dtype == torch.float64 else 3e-5
    assert np.isfinite(got).all() and _nb_level_error(got, mu, r, q).max() <= tol
    if dtype == torch.float64:
        assert (got != want).sum() <= 40 and np.abs(got - want).max() <= 2


@pytest.mark.parametrize(
    "name", ["IndependentNegativeBinomial", "IndependentZeroInflatedNegativeBinomial"]
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_negative_binomial_noise_at_the_extreme_levels(name, dtype) -> None:
    # The 30-step bisection between Cantelli brackets ended up to 4e10 counts off; the
    # gamma quantile and the signed root stay within the accuracy of the cdf.
    head = getattr(kleros.layers, name)()
    grid = torch.cartesian_prod(torch.logspace(-3, 6, 16), torch.logspace(-1, 4, 6))
    p = {"rate": grid[:, 0].to(dtype), "concentration": grid[:, 1].to(dtype)}
    if name == "IndependentZeroInflatedNegativeBinomial":
        p["gate_logits"] = torch.full_like(p["rate"], -30.0)  # no structural zeros
    info = torch.finfo(dtype)
    u = torch.tensor([info.tiny, 1e-30, 1e-7, 1 - 1e-6, 1 - info.eps / 2], dtype=dtype)
    rows = grid.shape[0]
    got = head.transform_noise(p, u[:, None].expand(5, rows).contiguous()).double().numpy()
    mu, r = (np.broadcast_to(p[k].double().numpy(), got.shape) for k in ("rate", "concentration"))
    q = np.broadcast_to(u.double().numpy()[:, None], got.shape)
    tol = 1e-6 if dtype == torch.float64 else 3e-5
    assert np.isfinite(got).all() and _nb_level_error(got, mu, r, q).max() <= tol


def test_zero_inflated_negative_binomial_quantiles_follow_the_base() -> None:
    zinb = kleros.layers.IndependentZeroInflatedNegativeBinomial()
    g = torch.Generator().manual_seed(0)
    rate = torch.exp(10 * torch.rand(500, generator=g, dtype=torch.float64) - 3)
    conc = torch.exp(6 * torch.rand(500, generator=g, dtype=torch.float64) - 2)
    gate = torch.randn(500, generator=g, dtype=torch.float64)
    levels = [1e-4, 0.05, 0.3, 0.5, 0.9, 1 - 1e-4]
    got = zinb.quantiles({"gate_logits": gate, "rate": rate, "concentration": conc}, levels)
    got = got.numpy()
    pi = torch.sigmoid(gate).numpy()[:, None]
    q = np.broadcast_to(np.array(levels), got.shape)
    mu, r = (np.broadcast_to(v.numpy()[:, None], q.shape) for v in (rate, conc))
    level = np.where(q > pi, (q - pi) / (1 - pi), 0.5)
    want = np.where(q > pi, _negative_binomial_quantile(mu, r, level), 0)
    assert np.mean(got != want) < 0.01
    above = q > pi
    assert _nb_level_error(got[above], mu[above], r[above], level[above]).max() <= 1e-6
