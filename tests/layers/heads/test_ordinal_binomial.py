"""Accuracy and known parameters of the ordinal and binomial heads (design 0003, Appendix A)."""

import math

import numpy as np
import pytest
import torch
from scipy import stats

import kleros
from kleros.layers.heads.beta_binomial import log_pmf

Ordinal = kleros.layers.IndependentOrdinalLogistic
Binomial = kleros.layers.IndependentBinomial
BetaBinomial = kleros.layers.IndependentBetaBinomial


def _grid(n: float, mean: float, sd: float) -> np.ndarray:
    k = np.concatenate([mean + sd * np.linspace(-6, 6, 61), [0, 1, 2, n - 2, n - 1, n]])
    return np.unique(np.clip(np.round(k), 0, n))


# ---------------------------------------------------------------- ordinal


@pytest.mark.parametrize("centre", [-60.0, -20.0, -5.0, 0.0, 5.0, 20.0, 60.0])
def test_ordinal_tails_float32(centre: float) -> None:
    """P1: the interval probability keeps 1e-5 nats where the difference of sigmoids fails."""
    head = Ordinal(num_categories=3)
    for width in (1e-3, 0.1, 1.0, 5.0):
        c = torch.tensor([centre - width / 2, centre + width / 2], dtype=torch.float64)
        loc = torch.zeros(1, dtype=torch.float64)
        p32 = {"loc": loc.float(), "cutpoints": c.float()[None]}
        got = head.log_prob(p32, torch.ones(1)).double()
        c32 = c.float().double()  # the reference sees the cutpoints the head sees
        la = stats.logistic.logcdf(float(c32[1]))
        lb = stats.logistic.logcdf(float(c32[0]))
        ref = la + math.log(-math.expm1(lb - la))
        assert abs(float(got) - ref) < 1e-5, (centre, width)


def test_ordinal_cutpoints_stay_ordered_and_estimate() -> None:
    head = Ordinal(num_categories=4)
    with torch.no_grad():
        head.cutpoints_raw.copy_(torch.tensor([3.0, -50.0, -50.0]))
    c = head._cutpoints()
    assert torch.all(c[1:] > c[:-1])
    y = torch.tensor([0.0, 1.0, 1.0, 3.0, 3.0, 3.0, 3.0])
    head.estimate_class_cutpoints_(y)
    probs = head.probs(head(torch.zeros(1, 1)))[0].detach()
    counts = torch.tensor([1.0, 2.0, 0.0, 4.0]) + 0.5
    torch.testing.assert_close(probs, counts / counts.sum(), rtol=1e-5, atol=1e-6)
    with pytest.raises(ValueError, match="labels 0, ..., 3"):
        head.estimate_class_cutpoints_(torch.tensor([4.0]))


def test_ordinal_owns_its_cutpoints() -> None:
    head = Ordinal(num_categories=3)
    assert [n for n, _ in head.named_parameters()] == ["cutpoints_raw"]
    proj = torch.nn.Linear(2, head.input_size)
    with pytest.raises(ValueError, match="does not come from proj"):
        head.init_bias_(proj, cutpoints=torch.zeros(2))
    loss = kleros.losses.NLLLoss(head)(head(proj(torch.randn(8, 2))), torch.randint(0, 3, (8,)))
    loss.backward()
    assert head.cutpoints_raw.grad is not None


# ---------------------------------------------------------------- binomial


@pytest.mark.parametrize("n", [10.0, 1e3, 1e5, 1e7])
@pytest.mark.parametrize("prob", [1e-4, 0.3, 0.99])
def test_binomial_log_mass_float32(n: float, prob: float) -> None:
    """P2: the centred mass, within 1e-4 relative up to n = 1e7."""
    head = Binomial()
    sd = math.sqrt(n * prob * (1 - prob)) + 1
    k = _grid(n, n * prob, sd)
    ref = stats.binom.logpmf(k, n, prob)
    logit = math.log(prob) - math.log1p(-prob)
    p = {"logits": torch.full((len(k),), logit), "total_count": torch.full((len(k),), n)}
    got = head.log_prob(p, torch.tensor(k, dtype=torch.float32)).double().numpy()
    assert np.max(np.abs(got - ref) / (1 + np.abs(ref))) < 1e-4


def test_binomial_extreme_logits_stay_exact() -> None:
    head = Binomial()
    p = {"logits": torch.tensor([-200.0, -200.0, 200.0]), "total_count": torch.full((3,), 5.0)}
    got = head.log_prob(p, torch.tensor([0.0, 1.0, 5.0])).double()
    ref = torch.tensor(
        [-5 * math.exp(-200), math.log(5) - 200, -5 * math.exp(-200)], dtype=torch.float64
    )
    torch.testing.assert_close(got, ref, rtol=1e-6, atol=1e-5)  # float32 log terms


def test_known_total_count() -> None:
    head = Binomial(event_shape=2)
    raw = torch.zeros(3, 2)
    with pytest.raises(TypeError, match="needs total_count"):
        head(raw)
    n = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    p = head(raw, total_count=n)
    torch.testing.assert_close(p["total_count"], n)
    with pytest.raises(ValueError, match="one value per row"):
        head(raw, total_count=torch.ones(3))
    with pytest.raises(TypeError, match="unexpected keywords"):
        head(raw, trials=n)
    fixed = Binomial(event_shape=2, total_count=7)
    torch.testing.assert_close(fixed(raw)["total_count"], torch.full((3, 2), 7.0))
    torch.testing.assert_close(fixed(raw, total_count=n)["total_count"], n)
    with pytest.raises(ValueError, match="whole numbers"):
        Binomial(total_count=2.5)
    loss = kleros.losses.NLLLoss(head)
    with pytest.raises(ValueError, match="outside the support"):
        loss(p, torch.tensor([[1.0, 3.0], [0.0, 0.0], [0.0, 0.0]]))  # 3 > 2 trials


# ---------------------------------------------------------------- beta-binomial


@pytest.mark.parametrize("n", [1.0, 10.0, 1e3, 1e5, 1e7])
@pytest.mark.parametrize(
    "ab", [(0.1, 0.5), (2.0, 5.0), (1e4, 3e4), (0.5, 1e5), (1e6, 1e6), (3.0, 1e7)]
)
def test_beta_binomial_log_mass_float32(n: float, ab: tuple[float, float]) -> None:
    """P2d: the two-divergence form, within 5e-5 relative over the whole grid."""
    a, b = ab
    mean = n * a / (a + b)
    sd = math.sqrt(n * a * b * (a + b + n) / ((a + b) ** 2 * (a + b + 1))) + 1
    k = _grid(n, mean, sd)
    ref = stats.betabinom.logpmf(k, n, a, b)
    t = [torch.tensor(k, dtype=torch.float32)] + [
        torch.full((len(k),), float(v)) for v in (n, a, b)
    ]
    p0 = torch.full((len(k),), a / (a + b))
    got = log_pmf(*t, p0, 1 - p0).double().numpy()
    assert np.max(np.abs(got - ref) / (1 + np.abs(ref))) < 5e-5


def test_beta_binomial_cdf_above_the_bound_is_nan() -> None:
    head = BetaBinomial(max_total_count=10)
    p = head(torch.zeros(2, 2), total_count=torch.tensor([10.0, 11.0]))
    cdf = head.cdf(p, torch.tensor([3.0, 3.0]))
    assert torch.isfinite(cdf[0]) and torch.isnan(cdf[1])
    assert torch.isnan(head.quantiles(p, (0.5,))[1]).all()
    draws = head.sample(p, (200,), generator=torch.Generator().manual_seed(0))
    assert torch.all(draws[:, 1] <= 11)  # direct sampling works for any number of trials


def test_beta_binomial_table_follows_the_constructor_total_count() -> None:
    """The table stops at the constructor total_count, with the same values (design 0023)."""
    assert BetaBinomial(total_count=20).max_total_count == 20
    assert BetaBinomial(total_count=torch.tensor([3.0, 7.0]), event_shape=2).max_total_count == 7
    assert BetaBinomial(total_count=0).max_total_count == 1
    assert BetaBinomial().max_total_count == 1000
    assert BetaBinomial(total_count=20, max_total_count=50).max_total_count == 50
    small, full = BetaBinomial(total_count=20), BetaBinomial(total_count=20, max_total_count=1000)
    raw = torch.randn(64, 2, dtype=torch.float64) * 3
    p = small(raw)
    y = torch.arange(-1.0, 23.0, dtype=torch.float64).repeat(3)[:64]
    torch.testing.assert_close(small.cdf(p, y), full.cdf(p, y), rtol=0, atol=0)
    levels = (1e-4, 0.1, 0.5, 0.9, 1 - 1e-4)
    torch.testing.assert_close(small.quantiles(p, levels), full.quantiles(p, levels))
    a = (p["proportion"] * p["concentration"]).numpy()
    b = ((1 - p["proportion"]) * p["concentration"]).numpy()
    ref = stats.betabinom.cdf(y.numpy(), 20, a, b)
    np.testing.assert_allclose(small.cdf(p, y).numpy(), ref, rtol=1e-9, atol=1e-12)


def test_beta_binomial_warns_when_rows_exceed_the_derived_table() -> None:
    head = BetaBinomial(total_count=20)
    raw = torch.zeros(4, 2)
    ok = head(raw, total_count=torch.full((4,), 20.0))
    assert head._export_warnings(ok, ("mean",)) == []
    big = head(raw, total_count=torch.full((4,), 100.0))
    (message,) = head._export_warnings(big, ("mean",))
    assert "max_total_count=100" in message
    assert head._loss_warnings(big, torch.zeros(4), torch.ones(4, dtype=torch.bool)) == [message]
    assert torch.isnan(head.cdf(big, torch.zeros(4))).all()
    assert BetaBinomial(total_count=20, max_total_count=20)._export_warnings(big, ()) == []
    assert BetaBinomial()._export_warnings(big, ()) == []


def test_beta_binomial_load_state_dict_derives_the_table_again() -> None:
    head = BetaBinomial(total_count=10)
    head.load_state_dict(BetaBinomial(total_count=500).state_dict())
    assert head.max_total_count == 500
    p = head(torch.zeros(1, 2))
    assert head.quantile(p, 0.5).item() == 250.0  # symmetric about n / 2


def _binomial_quantile(n: np.ndarray, p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """min{k : F(k) >= q} in float64 by integer bisection, the survival function above 1/2."""
    from scipy import special

    up = q > 0.5

    def ok(k):
        kk, ni = np.clip(k, 0, n), n.astype(np.int64)
        below = np.where(up, special.bdtrc(kk, ni, p) <= 1 - q, special.bdtr(kk, ni, p) >= q)
        return (k >= n) | ((k >= 0) & below)

    lo, hi = np.full(q.shape, -1.0), np.broadcast_to(n, q.shape).astype(float)
    while (hi - lo > 1).any():
        mid = np.floor((lo + hi) / 2)
        good = ok(mid)
        hi, lo = np.where(good, mid, hi), np.where(good, lo, mid)
    return hi


@pytest.mark.parametrize("n", [0, 1, 20, 1000, 10**5, 10**6])
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_binomial_quantiles_from_the_signed_root(n: int, dtype) -> None:
    """Six Newton steps and two bisection steps for any n (design 0024, D2)."""
    head = Binomial(total_count=n)
    logits = torch.linspace(-12, 12, 97, dtype=dtype)
    p = head(logits[:, None])
    levels = (1e-4, 0.001, 0.1, 0.5, 0.9, 0.999, 1 - 1e-4)
    got = head.quantiles(p, levels).double().numpy()
    probs = torch.sigmoid(logits.double()).numpy()[:, None]
    q = np.broadcast_to(np.array(levels), got.shape)
    want = _binomial_quantile(np.full(got.shape, float(n)), np.broadcast_to(probs, got.shape), q)
    wrong = got != want
    if dtype == torch.float64:
        assert not wrong.any()
        return
    # float32: off by one only where the float32 cdf cannot tell q from a jump.
    assert np.abs(got - want).max() <= 1
    near = stats.binom.cdf(np.minimum(got, want), n, np.broadcast_to(probs, got.shape))
    assert not wrong.any() or np.abs(near - q)[wrong].max() <= 1e-5


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_binomial_noise_at_the_extreme_levels_stays_near_the_quantile(dtype) -> None:
    # The bisection between Cantelli brackets ended up to 244 counts off for n = 1000 at
    # levels the cdf cannot resolve; the signed root stays within three.
    head = Binomial(total_count=1000)
    logits = torch.linspace(-9, 9, 37, dtype=dtype)
    p = head(logits[:, None])
    info = torch.finfo(dtype)
    u = torch.tensor([info.tiny, 1e-30, 1e-7, 1 - 1e-6, 1 - info.eps / 2], dtype=dtype)
    got = head.transform_noise(p, u[:, None].expand(5, 37).contiguous()).double().numpy()
    probs = np.broadcast_to(torch.sigmoid(logits.double()).numpy(), got.shape)
    q = np.broadcast_to(u.double().numpy()[:, None], got.shape)
    want = _binomial_quantile(np.full(got.shape, 1000.0), probs, q)
    assert np.isfinite(got).all() and np.abs(got - want).max() <= 3


def test_binomial_per_row_total_count_needs_no_steps() -> None:
    # The steps once followed the constructor's total_count, and larger rows warned.
    head = Binomial(total_count=20)
    big = head(torch.zeros(4, 1), total_count=torch.full((4,), 1e6))
    assert head._export_warnings(big, ("mean",)) == []
    assert head.quantile(big, 0.5).tolist() == [5e5] * 4
    head.load_state_dict(Binomial(total_count=1000).state_dict())
    assert head.quantile(head(torch.zeros(1, 1)), 0.5).item() == 500.0


@pytest.mark.onnx
def test_binomial_signed_root_export(tmp_path) -> None:
    import onnxruntime as ort

    torch.manual_seed(0)
    head = Binomial(event_shape=1, total_count=20)
    model = torch.nn.Sequential(torch.nn.Linear(4, head.input_size), head)
    path = tmp_path / "binomial.onnx"
    levels = (0.001, 0.5, 0.999)
    kleros.serving.export_onnx(model, torch.randn(8, 4), path, quantiles=levels)
    sess = ort.InferenceSession(str(path))
    x = torch.cat([torch.randn(11, 4), torch.full((2, 4), 40.0), torch.full((2, 4), -40.0)])
    names = [o.name for o in sess.get_outputs()]
    out = dict(zip(names, sess.run(None, {"x": x.numpy()}), strict=True))
    with torch.no_grad():
        expected = head.quantiles(model(x), levels)
    got = np.stack([out["p0_1"], out["p50"], out["p99_9"]], -1)
    np.testing.assert_array_equal(got, expected.numpy())


@pytest.mark.parametrize("method", ["expected_excess", "upper_cvar", "lower_cvar"])
def test_ordinal_tail_risk_says_why_it_has_no_meaning(method: str) -> None:
    head = Ordinal(num_categories=4)
    p = head(torch.zeros(2, head.input_size))
    arg = torch.ones(2) if method == "expected_excess" else 0.9
    with pytest.raises(NotImplementedError, match=f"no {method}: ordered classes") as err:
        getattr(head, method)(p, arg)
    assert "Estimate it from samples" not in str(err.value)
    assert "head.quantile(p, level)" in str(err.value)
