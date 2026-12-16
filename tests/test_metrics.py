"""kleros.metrics against explicit references (design 0025)."""

import math

import numpy as np
import pytest
import torch
from scipy import stats

import kleros
import kleros.layers as L
from kleros import metrics

N = 20_000
# Kolmogorov-Smirnov distance to the uniform: the 99.9 % critical value for N draws.
KS_CRIT = 1.95 / math.sqrt(N)


def _params(head: L.DistributionHead, n: int = N, seed: int = 0, spread: float = 0.5):
    g = torch.Generator().manual_seed(seed)
    raw = torch.randn(n, head.input_size, generator=g, dtype=torch.float64) * spread
    with torch.no_grad():
        return head.double()(raw)


def _draw(head: L.DistributionHead, p, seed: int = 1) -> torch.Tensor:
    return head.sample(p, generator=torch.Generator().manual_seed(seed))


# ---------------------------------------------------------------- pit

CORRECT = {
    "normal": lambda: L.IndependentNormal(),
    "poisson": lambda: L.IndependentPoisson(),
    "negative_binomial": lambda: L.IndependentNegativeBinomial(),
    "zero_inflated_poisson": lambda: L.IndependentZeroInflatedPoisson(),
    "hurdle_gamma": lambda: L.IndependentHurdleGamma(),
    "censored_normal": lambda: L.IndependentCensoredNormal(low=-0.5, high=0.5),
    "zero_one_inflated_beta": lambda: L.IndependentZeroOneInflatedBeta(),
    "bernoulli": lambda: L.IndependentBernoulli(),
    "ordinal": lambda: L.IndependentOrdinalLogistic(num_categories=4),
    "discrete_laplace": lambda: L.IndependentDiscreteLaplace(),
    "ensemble_ordinal": lambda: L.EnsembleAverageDistribution(
        member=L.IndependentOrdinalLogistic(num_categories=4), ensemble_size=3
    ),
}


@pytest.mark.parametrize("name", CORRECT)
def test_pit_of_the_true_model_is_uniform(name: str) -> None:
    head = CORRECT[name]()
    if isinstance(head, L.EnsembleAverageDistribution):
        g = torch.Generator().manual_seed(0)
        raw = torch.randn(N, 3, head.input_size, generator=g, dtype=torch.float64) * 0.5
        with torch.no_grad():
            p = head.double()(raw)
    else:
        p = _params(head)
    y = _draw(head, p)
    u = metrics.pit(head, p, y, generator=torch.Generator().manual_seed(2))
    assert u.shape == y.shape
    assert torch.all((u >= 0) & (u <= 1))
    assert stats.kstest(u.numpy(), "uniform").statistic < KS_CRIT


def test_pit_without_randomisation_is_not_uniform_for_counts() -> None:
    # The reason for cdf_below: F(y) alone fails for a correct count model (M1).
    head = L.IndependentPoisson()
    p = _params(head)
    y = _draw(head, p)
    assert stats.kstest(head.cdf(p, y).numpy(), "uniform").statistic > 10 * KS_CRIT


def test_pit_is_the_cdf_without_atoms() -> None:
    head = L.IndependentStudentT(df=4.0, event_shape=2)
    p = _params(head, n=50)
    y = _draw(head, p)
    torch.testing.assert_close(metrics.pit(head, p, y), head.cdf(p, y), rtol=0, atol=0)


def test_pit_of_a_too_narrow_model_is_u_shaped() -> None:
    head = L.IndependentNormal()
    p = _params(head)
    y = _draw(head, p)
    narrow = {"loc": p["loc"], "scale": p["scale"] / 2}
    u = metrics.pit(head, narrow, y)
    outer = ((u < 0.1) | (u > 0.9)).double().mean()
    assert outer > 0.4  # 0.2 if calibrated; 2 * Phi(-1.2816 / 2) = 0.52 at half the scale


def test_pit_right_censored() -> None:
    head = L.IndependentRightCensoredWeibull()
    raw = torch.zeros(4, head.input_size, dtype=torch.float64)
    y = torch.tensor([0.5, 1.0, 2.0, 3.0], dtype=torch.float64)
    p = head.double()(raw, uncensored=torch.tensor([1.0, 1.0, 0.0, 1.0], dtype=torch.float64))
    with pytest.raises(ValueError, match=r"got 1 right-censored targets .*keep = params"):
        metrics.pit(head, p, y)
    keep = p["uncensored"] == 1
    u = metrics.pit(head, {k: v[keep] for k, v in p.items()}, y[keep])
    torch.testing.assert_close(u, head.cdf({k: v[keep] for k, v in p.items()}, y[keep]))


def test_pit_needs_an_order() -> None:
    head = L.IndependentCategorical(num_categories=3)
    p = _params(head, n=4)
    with pytest.raises(NotImplementedError, match="no order"):
        metrics.pit(head, p, torch.zeros(4, dtype=torch.float64))


def test_metrics_take_the_head_first() -> None:
    head = L.IndependentNormal()
    p = _params(head, n=2)
    with pytest.raises(TypeError, match=r"pit\(head, params, y\), got dict"):
        metrics.pit(p, head, torch.zeros(2))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="shape"):
        metrics.coverage(head, p, torch.zeros(3, dtype=torch.float64), levels=(0.5,))


# ---------------------------------------------------------------- intervals and quantiles


def test_coverage_and_interval_score_match_scipy() -> None:
    head = L.IndependentLaplace(event_shape=2)
    p = _params(head, n=200)
    y = _draw(head, p)
    loc, scale = p["loc"].numpy(), p["scale"].numpy()
    levels = (0.5, 0.8, 0.95)
    cov = metrics.coverage(head, p, y, levels=levels)
    assert cov.shape == (200, 2, 3) and cov.dtype == torch.bool
    for i, level in enumerate(levels):
        lo = stats.laplace.ppf((1 - level) / 2, loc, scale)
        hi = stats.laplace.ppf((1 + level) / 2, loc, scale)
        np.testing.assert_array_equal(cov[..., i].numpy(), (lo <= y.numpy()) & (y.numpy() <= hi))
        alpha = 1 - level
        ref = (hi - lo) + 2 / alpha * (
            np.clip(lo - y.numpy(), 0, None) + np.clip(y.numpy() - hi, 0, None)
        )
        score = metrics.interval_score(head, p, y, level=level)
        np.testing.assert_allclose(score.numpy(), ref, rtol=1e-6)


def test_coverage_of_the_true_model_matches_the_level() -> None:
    head = L.IndependentGamma()
    p = _params(head)
    y = _draw(head, p)
    levels = (0.5, 0.9)
    rate = metrics.coverage(head, p, y, levels=levels).double().mean(0)
    for got, level in zip(rate.tolist(), levels, strict=True):
        assert abs(got - level) < 4 * math.sqrt(level * (1 - level) / N)


def test_coverage_of_counts_is_at_least_the_level() -> None:
    # Closed intervals: a discrete interval holds at least its level.
    head = L.IndependentPoisson()
    p = _params(head)
    y = _draw(head, p)
    rate = metrics.coverage(head, p, y, levels=(0.5, 0.9)).double().mean(0)
    assert rate[0] > 0.5 - 4 * math.sqrt(0.25 / N) and rate[1] > 0.9 - 4 * math.sqrt(0.09 / N)


def test_intervals_of_angles_cross_the_cut() -> None:
    # Von Mises quantiles lie on the branch (m - pi, m + pi] around the mean direction;
    # targets in [-pi, pi) are compared on that branch, so arcs across the cut count.
    head = L.IndependentVonMises()
    n = N
    p = {
        "loc": torch.full((n,), math.pi - 0.2, dtype=torch.float64),
        "concentration": torch.full((n,), 2.0, dtype=torch.float64),
    }
    y = _draw(head, p)
    y = torch.remainder(y + math.pi, 2 * math.pi) - math.pi  # targets as angles in [-pi, pi)
    rate = metrics.coverage(head, p, y, levels=(0.5, 0.9)).double().mean(0)
    for got, level in zip(rate.tolist(), (0.5, 0.9), strict=True):
        assert abs(got - level) < 4 * math.sqrt(level * (1 - level) / n)
    # The interval score is that of the same angle on the branch of the quantiles.
    shifted = y + 2 * math.pi * (y < 0).double()
    torch.testing.assert_close(
        metrics.interval_score(head, p, y, level=0.9),
        metrics.interval_score(head, p, shifted, level=0.9),
    )
    torch.testing.assert_close(
        metrics.quantile_score(head, p, y, qs=(0.2, 0.8)),
        metrics.quantile_score(head, p, shifted, qs=(0.2, 0.8)),
    )


@pytest.mark.parametrize("levels", [(), (0.0,), (1.0,), (0.5, 0.5), (1.5,)])
def test_coverage_levels_are_checked(levels) -> None:
    head = L.IndependentNormal()
    p = _params(head, n=2)
    with pytest.raises(ValueError, match=r"distinct levels in \(0, 1\)"):
        metrics.coverage(head, p, torch.zeros(2, dtype=torch.float64), levels=levels)


def test_interval_score_level_is_checked() -> None:
    head = L.IndependentNormal()
    p = _params(head, n=2)
    with pytest.raises(ValueError, match=r"one level in \(0, 1\)"):
        metrics.interval_score(head, p, torch.zeros(2, dtype=torch.float64), level=1.0)


@pytest.mark.parametrize("qs", [(), (0.0,), (0.5, 0.5)])
def test_quantile_score_levels_are_checked(qs) -> None:
    head = L.IndependentNormal()
    p = _params(head, n=2)
    with pytest.raises(ValueError, match=r"distinct qs in \(0, 1\)"):
        metrics.quantile_score(head, p, torch.zeros(2, dtype=torch.float64), qs=qs)


def test_one_float_level_is_a_list_of_one() -> None:
    head = L.IndependentNormal()
    p = _params(head, n=5)
    y = _draw(head, p)
    torch.testing.assert_close(
        metrics.quantile_score(head, p, y, qs=0.3), metrics.quantile_score(head, p, y, qs=[0.3])
    )
    assert torch.equal(
        metrics.coverage(head, p, y, levels=0.5), metrics.coverage(head, p, y, levels=[0.5])
    )


def test_levels_are_keyword_only() -> None:
    head = L.IndependentNormal()
    p = _params(head, n=2)
    y = torch.zeros(2, dtype=torch.float64)
    for fn, arg in (
        (metrics.coverage, (0.5,)),
        (metrics.interval_score, 0.9),
        (metrics.quantile_score, (0.5,)),
    ):
        with pytest.raises(TypeError):
            fn(head, p, y, arg)


@pytest.mark.parametrize("fn", [metrics.energy_score, metrics.variogram_score])
def test_sample_scores_refuse_angles(fn) -> None:
    # Differences of angles wrap around the circle: a correct model near the cut at pi
    # would score as if it were far off.
    head = L.IndependentVonMises(event_shape=2)
    p = {
        "loc": torch.full((3, 2), math.pi - 0.1, dtype=torch.float64),
        "concentration": torch.full((3, 2), 4.0, dtype=torch.float64),
    }
    with pytest.raises(NotImplementedError, match="angles from IndependentVonMises"):
        fn(head, p, torch.zeros(3, 2, dtype=torch.float64))


def test_quantile_score_integrates_to_the_crps() -> None:
    # CRPS = 2 * integral of the pinball loss over the levels (midpoint rule).
    head = L.IndependentNormal()
    p = _params(head, n=100)
    y = _draw(head, p) + 0.3
    k = 2000
    qs = [(i + 0.5) / k for i in range(k)]
    qscore = metrics.quantile_score(head, p, y, qs=qs)
    assert qscore.shape == (100, k)
    torch.testing.assert_close(2 * qscore.mean(-1), head.crps(p, y), rtol=1e-3, atol=0)


def test_quantile_score_matches_the_pinball_loss() -> None:
    head = L.IndependentNormal()
    p = {"loc": torch.zeros(2, dtype=torch.float64), "scale": torch.ones(2, dtype=torch.float64)}
    y = torch.tensor([1.0, -1.0], dtype=torch.float64)
    s = metrics.quantile_score(head, p, y, qs=(0.1, 0.9))
    q = stats.norm.ppf([0.1, 0.9])
    ref = [
        [max(t * (yi - qi), (t - 1) * (yi - qi)) for t, qi in zip((0.1, 0.9), q, strict=True)]
        for yi in (1, -1)
    ]
    np.testing.assert_allclose(s.numpy(), ref, rtol=1e-6)


# ---------------------------------------------------------------- energy and variogram scores


def _explicit_energy(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """x [m, rows, d], y [rows, d]: the fair estimator with an explicit double loop."""
    m = x.shape[0]
    near = (x - y).norm(dim=-1).mean(0)
    pairs = sum((x[i] - x[j]).norm(dim=-1) for i in range(m) for j in range(m) if i != j)
    return near - pairs / (2 * m * (m - 1))


@pytest.mark.parametrize(
    "make",
    [
        lambda: L.IndependentNormal(),
        lambda: L.IndependentNormal(event_shape=(2, 2)),
        lambda: L.MultivariateNormalTriL(event_shape=3),
    ],
)
def test_energy_score_matches_the_explicit_estimator(make) -> None:
    head = make()
    p = _params(head, n=7)
    y = _draw(head, p)
    m = 12
    got = metrics.energy_score(
        head, p, y, num_samples=m, generator=torch.Generator().manual_seed(3)
    )
    x = head.sample(p, (m,), generator=torch.Generator().manual_seed(3))
    ref = _explicit_energy(x.reshape(m, 7, -1), y.reshape(7, -1))
    assert got.shape == (7,)
    torch.testing.assert_close(got, ref, rtol=1e-10, atol=0)


def test_energy_score_of_a_scalar_is_the_crps() -> None:
    head = L.IndependentNormal()
    p = _params(head, n=4000)
    y = _draw(head, p) * 1.3
    es = metrics.energy_score(
        head, p, y, num_samples=200, generator=torch.Generator().manual_seed(4)
    )
    crps = head.crps(p, y)
    # Relative sd per row 0.07 at m = 200 (design 0025, M2): the mean is within 4 sd / sqrt(n).
    assert abs((es.mean() / crps.mean()).item() - 1) < 4 * 0.07 / math.sqrt(4000)


def test_energy_score_without_a_mean_grows_with_the_samples() -> None:
    """Lévy: the median over rows grows by (4c/pi) log 10 per factor 10 of samples.

    The estimate integrates (1 - F)^2 ~ 2c / (pi x) up to the largest draw, ~ c m^2. Over
    ten seeds of 4000 rows the measured slope stays within 5 % of the formula.
    """
    head = L.IndependentLevy()
    rows, scale = 4000, 2.0
    p = {"scale": torch.full((rows,), scale, dtype=torch.float64)}
    y = torch.full((rows,), 3.0, dtype=torch.float64)
    medians = [
        float(
            metrics.energy_score(
                head, p, y, num_samples=m, generator=torch.Generator().manual_seed(0)
            ).median()
        )
        for m in (20, 200)
    ]
    slope = 4 * scale / math.pi * math.log(10)
    assert medians[1] - medians[0] == pytest.approx(slope, rel=0.1)


def test_energy_and_variogram_scores_prefer_the_true_correlation() -> None:
    head = L.MultivariateNormalTriL(event_shape=2)
    n = 4000
    cov = torch.tensor([[1.0, 0.9], [0.9, 1.0]], dtype=torch.float64)
    true = {
        "loc": torch.zeros(n, 2, dtype=torch.float64),
        "scale_tril": torch.linalg.cholesky(cov).expand(n, 2, 2),
    }
    wrong = {"loc": true["loc"], "scale_tril": torch.eye(2, dtype=torch.float64).expand(n, 2, 2)}
    y = _draw(head, true)
    g = torch.Generator().manual_seed(5)
    for score in (metrics.energy_score, metrics.variogram_score):
        assert score(head, true, y, generator=g).mean() < score(head, wrong, y, generator=g).mean()


def test_variogram_score_matches_the_explicit_formula() -> None:
    head = L.IndependentNormal(event_shape=4)
    p = _params(head, n=6)
    y = _draw(head, p)
    m, order = 9, 0.7
    got = metrics.variogram_score(
        head, p, y, order=order, num_samples=m, generator=torch.Generator().manual_seed(6)
    )
    x = head.sample(p, (m,), generator=torch.Generator().manual_seed(6))
    ref = torch.zeros(6, dtype=torch.float64)
    for i in range(4):
        for j in range(i + 1, 4):
            expected = (x[..., i] - x[..., j]).abs().pow(order).mean(0)
            ref += ((y[:, i] - y[:, j]).abs().pow(order) - expected) ** 2
    torch.testing.assert_close(got, ref, rtol=1e-10, atol=0)


def test_sample_scores_check_their_arguments() -> None:
    head = L.IndependentNormal()
    p = _params(head, n=3)
    y = torch.zeros(3, dtype=torch.float64)
    with pytest.raises(ValueError, match="num_samples >= 2"):
        metrics.energy_score(head, p, y, num_samples=1)
    with pytest.raises(ValueError, match="1 element per row"):
        metrics.variogram_score(head, p, y)
    vec = L.IndependentNormal(event_shape=2)
    with pytest.raises(ValueError, match="order > 0"):
        metrics.variogram_score(
            vec, _params(vec, n=3), torch.zeros(3, 2, dtype=torch.float64), order=0
        )
    cat = L.IndependentCategorical(num_categories=3, event_shape=2)
    with pytest.raises(NotImplementedError, match="class labels without an order"):
        metrics.energy_score(cat, _params(cat, n=3), torch.zeros(3, 2, dtype=torch.float64))


# ---------------------------------------------------------------- reliability


def _explicit_reliability(conf: np.ndarray, hit: np.ndarray, edges: np.ndarray):
    k = len(edges) - 1
    index = np.clip(np.searchsorted(edges[1:-1], conf, side="right"), 0, k - 1)
    count = np.bincount(index, minlength=k)
    c_sum = np.bincount(index, weights=conf, minlength=k)
    h_sum = np.bincount(index, weights=hit, minlength=k)
    return count, c_sum, h_sum, np.abs(c_sum - h_sum).sum() / len(conf)


@pytest.mark.parametrize("binning", ["uniform", "quantile"])
def test_reliability_of_a_bernoulli_head(binning: str) -> None:
    head = L.IndependentBernoulli(event_shape=2)
    p = _params(head, n=3000, spread=2.0)
    y = _draw(head, p)
    r = metrics.reliability(head, p, y, n_bins=10, binning=binning)
    conf = head.mean(p).reshape(-1).numpy()
    hit = y.reshape(-1).numpy()
    count, c_sum, h_sum, ece = _explicit_reliability(conf, hit, r["edges"].numpy())
    np.testing.assert_array_equal(r["count"].numpy(), count)
    seen = count > 0
    np.testing.assert_allclose(r["confidence"].numpy()[seen], c_sum[seen] / count[seen], rtol=1e-12)
    np.testing.assert_allclose(r["frequency"].numpy()[seen], h_sum[seen] / count[seen], rtol=1e-12)
    np.testing.assert_allclose(r["ece"].item(), ece, rtol=1e-12)
    if binning == "quantile":
        assert count.max() - count.min() <= 1


def test_reliability_top_label_of_a_categorical_head() -> None:
    head = L.IndependentCategorical(num_categories=4)
    p = _params(head, n=2000, spread=2.0)
    y = _draw(head, p)
    r = metrics.reliability(head, p, y, n_bins=8)
    conf, label = head.probs(p).max(-1)
    count, _, h_sum, ece = _explicit_reliability(
        conf.numpy(), (label == y).double().numpy(), r["edges"].numpy()
    )
    np.testing.assert_array_equal(r["count"].numpy(), count)
    np.testing.assert_allclose(r["ece"].item(), ece, rtol=1e-12)
    assert torch.isnan(r["confidence"][0])  # top-label confidence of 4 classes is >= 1/4


def test_ece_reference_separates_calibrated_from_overconfident() -> None:
    head = L.IndependentBernoulli()
    p = _params(head, n=2000, spread=2.0)
    y = _draw(head, p)
    g = torch.Generator().manual_seed(7)
    calibrated = metrics.reliability(head, p, y, generator=g)
    over = metrics.reliability(head, {"logits": 3 * p["logits"]}, y, generator=g)
    # A calibrated head is within the reference's spread; 0.02 at 2,000 rows (M3).
    assert 0.01 < calibrated["ece_reference"].item() < 0.04
    assert calibrated["ece"] < 2 * calibrated["ece_reference"]
    assert over["ece"] > 3 * over["ece_reference"]


def test_reliability_of_last_layer_and_ensemble_classifiers() -> None:
    member = L.IndependentBernoulli()
    ens = L.EnsembleAverageDistribution(member=member, ensemble_size=3).double()
    raw = torch.randn(50, 3, ens.input_size, dtype=torch.float64)
    with torch.no_grad():
        p = ens(raw)
    y = (torch.rand(50, dtype=torch.float64) < ens.mean(p)).double()
    assert metrics.reliability(ens, p, y, n_bins=5)["count"].sum() == 50
    vll = L.VariationalDiscriminativeClassificationCategorical(in_features=4, num_categories=3)
    with torch.no_grad():
        q = vll.double()(torch.randn(30, 4, dtype=torch.float64))
    assert metrics.reliability(vll, q, torch.zeros(30, dtype=torch.float64))["count"].sum() == 30


def test_reliability_checks_its_arguments() -> None:
    head = L.IndependentBernoulli()
    p = _params(head, n=4)
    y = torch.zeros(4, dtype=torch.float64)
    with pytest.raises(ValueError, match='binning="uniform"'):
        metrics.reliability(head, p, y, binning="width")
    with pytest.raises(ValueError, match="n_bins >= 1"):
        metrics.reliability(head, p, y, n_bins=0)
    normal = L.IndependentNormal()
    with pytest.raises(ValueError, match="needs a classifier"):
        metrics.reliability(normal, _params(normal, n=4), y)


def test_namespace() -> None:
    assert kleros.metrics is metrics
    assert sorted(metrics.__all__) == [
        "coverage",
        "energy_score",
        "interval_score",
        "pit",
        "quantile_score",
        "reliability",
        "variogram_score",
    ]
