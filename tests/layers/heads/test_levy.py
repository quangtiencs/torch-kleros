"""IndependentLevy: the formulas specific to the head, against mpmath.

``test_contract.py`` compares the head with scipy's ``levy`` and torch's ``InverseGamma``
at ordinary values; this file checks extreme levels and targets, float32, the harmonic
mean of ``estimate_target_stats_`` and the tails without a mean.
"""

import math
import warnings

import mpmath
import numpy as np
import pytest
import torch

import kleros
from kleros.layers.heads import levy

L = kleros.layers
F32, F64 = torch.float32, torch.float64

# Levels from far in the lower tail to next to 1.
LEVELS = (1e-300, 1e-30, 1e-8, 1e-4, 0.05, 0.3, 0.5, 0.9, 0.999, 1 - 1e-12)


def _root(level: float) -> mpmath.mpf:
    """``a`` with ``erfc(a / sqrt(2)) = level``, at a precision that resolves 1e-300."""
    return mpmath.sqrt(2) * mpmath.erfinv(1 - mpmath.mpf(level))


def _rel(got: torch.Tensor, ref: list) -> float:
    g = got.double().numpy()
    r = np.asarray([float(v) for v in ref])
    return float(np.max(np.abs(g - r) / np.abs(r)))


@pytest.mark.parametrize(("dtype", "tol"), [(F64, 4e-15), (F32, 1.2e-7)])
def test_quantiles_and_lower_cvar_at_extreme_levels(dtype: torch.dtype, tol: float) -> None:
    head = L.IndependentLevy()
    p = {"scale": torch.full((1,), 3.0, dtype=dtype)}
    with mpmath.workdps(400):
        roots = [_root(level) for level in LEVELS]
        quantiles = [3 / a**2 for a in roots]
        # E[Y; Y <= Q] / level = 2 c (phi(a) / a - Q(a)) / level, with Q(a) = level / 2.
        lower = [
            2 * 3 * (mpmath.npdf(a) / a - mpmath.mpf(lv) / 2) / lv
            for a, lv in zip(roots, LEVELS, strict=True)
        ]
    got_q = head.quantiles(p, LEVELS)[0]
    got_lower = torch.stack([head.lower_cvar(p, lv)[0] for lv in LEVELS])
    assert _rel(got_q, quantiles) < tol
    assert _rel(got_lower, lower) < tol
    assert torch.all(got_lower < got_q)


def test_t1_on_both_sides_of_its_switch() -> None:
    """The bounds of the comment on _T1_SWITCH: the difference below, the fraction above."""
    mpmath.mp.dps = 50

    def t1(a: float) -> float:
        x = mpmath.mpf(a)
        return float(mpmath.npdf(x) / mpmath.ncdf(-x) - x)

    below = np.linspace(1e-8, levy._T1_SWITCH, 400, endpoint=False)
    above = np.linspace(levy._T1_SWITCH, 40.0, 400)
    assert max(abs(levy._t1_float(a) / t1(a) - 1) for a in below) < 1.2e-15
    assert max(abs(levy._t1_float(a) / t1(a) - 1) for a in above) < 3e-16


def test_the_least_subnormal_level() -> None:
    """level / 2 underflows there; the result is still the quantile of a level so small."""
    head = L.IndependentLevy()
    p = {"scale": torch.ones(1, dtype=F64)}
    q, lower = head.quantile(p, 5e-324), head.lower_cvar(p, 5e-324)
    assert 0 < float(lower) < float(q) < 1e-3
    assert 1 / float(q) == pytest.approx(-2 * math.log(5e-324), rel=0.01)  # a^2 ~ 2 log(1/q)


def test_lower_cvar_matches_the_integral_of_the_density() -> None:
    """The closed form against the definition, E[Y | Y <= Q(level)]."""
    head = L.IndependentLevy()
    p = {"scale": torch.ones(1, dtype=F64)}
    mpmath.mp.dps = 40
    for level in (1e-6, 0.05, 0.5, 0.9):
        q = float(head.quantile(p, level))

        def moment(y: mpmath.mpf) -> mpmath.mpf:
            return y * mpmath.exp(-1 / (2 * y)) / (mpmath.sqrt(2 * mpmath.pi) * y**1.5)

        ref = mpmath.quad(moment, [0, q / 8, q / 2, q]) / level
        assert _rel(head.lower_cvar(p, level), [ref]) < 1e-13


@pytest.mark.parametrize(("dtype", "tol"), [(F64, 1e-14), (F32, 4e-7)])
def test_log_prob_far_in_both_tails(dtype: torch.dtype, tol: float) -> None:
    """Relative to max(1, |log p|), wherever the true value is a float of the dtype."""
    head = L.IndependentLevy()
    info = torch.finfo(dtype)
    y = torch.tensor([1e-30, 1e-6, 0.01, 0.5, 2.0, 1e4, 1e30, float(info.max)], dtype=dtype)
    scale = torch.full_like(y, 2.0)
    mpmath.mp.dps = 40
    ref = []
    for v in y.double().tolist():
        r = mpmath.mpf(2) / mpmath.mpf(v)
        ref.append(0.5 * mpmath.log(r) - r / 2 - mpmath.log(v) - mpmath.log(2 * mpmath.pi) / 2)
    got = head.log_prob({"scale": scale}, y).double().numpy()
    want = np.asarray([float(v) for v in ref])
    assert np.all(np.abs(got - want) / np.maximum(1.0, np.abs(want)) < tol)
    # Below the float range of the density, -inf, never nan.
    tiny = torch.tensor([float(info.tiny)], dtype=dtype)
    out = head.log_prob({"scale": torch.full_like(tiny, 1e6)}, tiny)
    assert out.item() == -float("inf")


@pytest.mark.parametrize(("dtype", "eps"), [(F64, 2.0**-53), (F32, 2.0**-24)])
def test_cdf_keeps_relative_accuracy_in_the_lower_tail(dtype: torch.dtype, eps: float) -> None:
    """Within a few roundings of r = scale / y, times the condition number 1 + a^2 / 2.

    ``F = 2 Phi(-a)`` with ``a = sqrt(r)``: a relative error ``e`` of ``r`` moves ``F`` by
    about ``(a^2 / 2) e``, 62 times at ``y = 0.008``.
    """
    head = L.IndependentLevy()
    y = torch.tensor([0.008, 0.01, 0.05, 0.3, 1.0, 30.0], dtype=dtype)
    mpmath.mp.dps = 40
    ref = [mpmath.erfc(mpmath.sqrt(mpmath.mpf(1) / (2 * mpmath.mpf(v)))) for v in y.tolist()]
    got = head.cdf({"scale": torch.ones_like(y)}, y).double().numpy()
    assert float(ref[0]) < 1e-25  # far below eps: an absolute error would hide it
    rel = np.abs(got / np.asarray([float(v) for v in ref]) - 1)
    condition = 1 + 0.5 / y.double().numpy()
    # erfc in float32 adds 6e-7 (CATALOG.md, "Special functions"), about 10 eps.
    assert np.all(rel <= 12 * eps * condition)


def test_kl_is_centred_in_float32() -> None:
    head = L.IndependentLevy()
    p = {"scale": torch.tensor([1.0, 1e-3, 1e3])}
    q = {"scale": p["scale"] * (1 + 2**-12)}
    mpmath.mp.dps = 40
    ref = []
    for a, b in zip(p["scale"].tolist(), q["scale"].tolist(), strict=True):
        r = mpmath.mpf(b) / mpmath.mpf(a)
        ref.append((r - 1 - mpmath.log(r)) / 2)
    assert _rel(head.kl_divergence(p, q), ref) < 1e-5


def test_harmonic_mean_is_the_maximum_likelihood_scale() -> None:
    """estimate_target_stats_ leaves a standardised scale of 1 at the optimum of the NLL."""
    g = torch.Generator().manual_seed(0)
    y = 3.0 / torch.randn(5000, 1, generator=g, dtype=F64) ** 2
    head = L.IndependentLevy(event_shape=1).estimate_target_stats_(y)
    hm = 1 / (1 / y).mean()
    torch.testing.assert_close(head.target_scale, hm.float().reshape(1))
    scales = hm * torch.tensor([0.99, 1.0, 1.01], dtype=F64)
    nll = [float(head.nll({"scale": s.expand(5000, 1)}, y).sum()) for s in scales]
    assert nll[1] < nll[0] and nll[1] < nll[2]
    # The mean of y would be dominated by the largest draw, far from the scale.
    assert float(y.mean()) > 100 * float(hm)
    # NLLLoss judges the targets with the same statistic: no warning.
    params = head(torch.zeros(5000, head.input_size))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        kleros.losses.NLLLoss(head)(params, y.float())


def test_estimate_target_stats_errors_name_the_harmonic_mean() -> None:
    head = L.IndependentLevy()
    with pytest.raises(TypeError, match="harmonic mean of y"):
        head.estimate_target_stats_(torch.ones(4), robust=True)
    with pytest.raises(ValueError, match="harmonic mean of y"):
        head.estimate_target_stats_(torch.ones(4), mask=torch.zeros(4, dtype=torch.bool))


def test_no_mean_only_the_lower_tail() -> None:
    head = L.IndependentLevy()
    p = {"scale": torch.ones(2)}
    for call in (
        lambda: head.expected_excess(p, torch.ones(2)),
        lambda: head.upper_cvar(p, 0.9),
    ):
        with pytest.raises(ValueError, match="no mean.*lower_cvar is finite"):
            call()
    for summary in ("mean", "stddev"):
        with pytest.raises(ValueError, match=f"does not support the summary '{summary}'"):
            getattr(head, summary)(p)
    assert torch.isfinite(head.lower_cvar(p, 0.5)).all()
    # The score is infinite: 1 - F decays as x^(-1/2).
    assert not head.has_crps
    with pytest.raises(NotImplementedError):
        head.crps(p, torch.ones(2))


def test_samples_round_inside_the_support() -> None:
    """c / Z^2 overflows where Z rounds to 0; the sample stays the largest float."""
    head = L.IndependentLevy()
    p = {"scale": torch.ones(3)}
    out = head.transform_noise(p, torch.tensor([0.0, 1e-30, 2.0]))
    assert out.tolist()[:2] == [torch.finfo(F32).max] * 2
    assert out[2] == 0.25
    assert torch.isfinite(head.log_prob(p, out)).all()


def test_the_mean_of_n_draws_is_n_times_one_draw() -> None:
    """The user guide's reason for the harmonic mean: sums are stable with index 1/2."""
    head = L.IndependentLevy()
    p = {"scale": torch.ones(1, dtype=F64)}
    n, m = 50, 100_000
    g = torch.Generator().manual_seed(0)
    draws = head.sample(p, (m, n), generator=g)[..., 0]
    scaled = draws.mean(1) / n
    one = head.sample(p, (m,), generator=g)[:, 0]
    for level in (0.25, 0.5, 0.75):
        q = float(head.quantile(p, level))
        # The fraction below the quantile of one draw, six standard errors.
        for x in (scaled, one):
            frac = float((x <= q).double().mean())
            assert abs(frac - level) < 6 * math.sqrt(level * (1 - level) / m)
