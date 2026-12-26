"""Formulas specific to the spline quantile head (design 0010)."""

import json
import math

import numpy as np
import pytest
import torch
import torch.nn as nn
from cases.spline_quantile import _SplineReference
from scipy import integrate

import kleros

Spline = kleros.layers.IndependentSplineQuantile
UNEVEN = (0.02, 0.1, 0.4, 0.7, 0.97)


def _params(head, batch: int = 6, spread: float = 1.0, dtype=torch.float64, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    return head(torch.randn(batch, head.input_size, generator=g, dtype=dtype) * spread)


def _targets(head, p, seed: int = 1) -> torch.Tensor:
    """Targets inside the knots and in both tails: quantiles at levels spread over (0, 1)."""
    g = torch.Generator().manual_seed(seed)
    u = torch.rand(p["loc"].shape, generator=g, dtype=torch.float64) * 0.998 + 0.001
    return head.transform_noise(p, u.to(p["loc"].dtype))


def _rows(p: dict[str, torch.Tensor]):
    """Yield one reference per row of params of a scalar head."""
    for i in range(p["loc"].shape[0]):
        yield i, {k: v[i] for k, v in p.items()}


# ---------------------------------------------------------------- construction


def test_default_levels_are_even_in_probability() -> None:
    head = Spline()
    assert head.num_knots == 19 and head.input_size == 21
    assert head.levels == tuple(i / 20 for i in range(1, 20))
    assert head.loc_level == 0.5
    assert Spline(num_knots=3).levels == (0.25, 0.5, 0.75)
    assert Spline.params_size(event_shape=(2, 3), num_knots=5) == 7 * 6


def test_custom_levels() -> None:
    head = Spline(event_shape=2, levels=UNEVEN)
    assert head.num_knots == 5 and head.levels == UNEVEN and head.loc_level == 0.4
    assert Spline(levels=[0.25, 0.75]).loc_level == 0.25  # a tie: the lower level
    assert Spline(levels=UNEVEN, num_knots=5).levels == UNEVEN
    assert "levels=(0.02, 0.1, 0.4, 0.7, 0.97)" in repr(head)
    assert "num_knots=19" in repr(Spline())
    # Export metadata is JSON; the default levels are implied by the class.
    assert json.loads(json.dumps(head._constructor_kwargs()))["levels"] == list(UNEVEN)
    assert "levels" not in Spline()._constructor_kwargs()


@pytest.mark.parametrize(
    ("kwargs", "error", "match"),
    [
        ({"num_knots": 4}, ValueError, "odd int num_knots >= 3"),
        ({"num_knots": 1}, ValueError, "odd int num_knots >= 3"),
        ({"num_knots": 5.0}, ValueError, "odd int num_knots >= 3"),
        ({"levels": (0.5, 0.2)}, ValueError, "strictly increasing and inside"),
        ({"levels": (0.0, 0.5)}, ValueError, "strictly increasing and inside"),
        ({"levels": (0.5, 1.0)}, ValueError, "strictly increasing and inside"),
        ({"levels": (0.5,)}, ValueError, "at least 2 levels"),
        ({"levels": (0.1, 0.9), "num_knots": 3}, ValueError, "pass one of them"),
        ({"levels": "0.1"}, TypeError, "sequence of floats"),
        ({"levels": torch.tensor([0.1, 0.9])}, TypeError, "sequence of floats"),
    ],
)
def test_constructor_errors(kwargs, error, match) -> None:
    with pytest.raises(error, match=match):
        Spline(**kwargs)


# ---------------------------------------------------------------- the quantile function


@pytest.mark.parametrize("levels", [None, UNEVEN, (0.3, 0.6)])
def test_knots_are_the_quantiles_at_the_levels(levels) -> None:
    head = Spline(event_shape=2, levels=levels)
    p = _params(head)
    knots = head.quantiles(p, head.levels)
    torch.testing.assert_close(knots.diff(dim=-1), p["gaps"], rtol=1e-9, atol=1e-12)
    anchor = head.levels.index(head.loc_level)
    assert torch.equal(knots[..., anchor], p["loc"])  # exactly, not to rounding
    assert torch.equal(head.quantile(p, head.loc_level), p["loc"])


@pytest.mark.parametrize("levels", [None, UNEVEN])
def test_quantiles_match_the_branches_at_any_level(levels) -> None:
    head = Spline(levels=levels)
    p = _params(head, batch=16)
    ref = _SplineReference(p, head.levels)
    inside = [0.5 * (a + b) for a, b in zip(head.levels[:-1], head.levels[1:], strict=True)]
    qs = (1e-6, 1e-3, *head.levels, *inside, 1 - 1e-3, 1 - 1e-6)
    expected = np.stack([ref.ppf(q) for q in qs], -1)
    np.testing.assert_allclose(head.quantiles(p, qs).numpy(), expected, rtol=1e-9)


def test_quantiles_never_cross() -> None:
    head = Spline(event_shape=3)
    for dtype, spread in ((torch.float64, 30.0), (torch.float32, 30.0)):
        p = _params(head, batch=256, spread=spread, dtype=dtype)
        qs = head.quantiles(p, torch.linspace(1e-4, 1 - 1e-4, 201, dtype=torch.float64).tolist())
        assert torch.all(qs.diff(dim=-1) >= 0)


def test_cdf_inverts_the_quantile_function() -> None:
    head = Spline(levels=UNEVEN)
    p = _params(head, batch=64)
    for q in (1e-4, 0.01, 0.06, 0.4, 0.55, 0.9, 0.99, 1 - 1e-4):
        back = head.cdf(p, head.quantile(p, q))
        np.testing.assert_allclose(back.numpy(), q, rtol=1e-10)


def test_transform_noise_is_the_quantile_function() -> None:
    head = Spline(event_shape=2, levels=UNEVEN)
    p = _params(head, batch=5)
    for q in (0.001, 0.02, 0.3, 0.4, 0.8, 0.97, 0.999):
        u = torch.full((5, 2), q, dtype=torch.float64)
        got, want = head.transform_noise(p, u), head.quantile(p, q)
        np.testing.assert_allclose(got.numpy(), want.numpy(), rtol=1e-12, atol=1e-13)
    # Leading sample dims broadcast against the batch.
    u = torch.rand(7, 5, 2, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    assert head.transform_noise(p, u).shape == (7, 5, 2)


# ---------------------------------------------------------------- density and moments


def test_density_is_the_derivative_of_the_cdf() -> None:
    head = Spline(levels=UNEVEN)
    p = _params(head, batch=64)
    y = _targets(head, p)
    h = 1e-6
    slope = (head.cdf(p, y + h) - head.cdf(p, y - h)) / (2 * h)
    # Away from the knots, where the density jumps.
    knots = head.quantiles(p, head.levels)
    away = ((y[..., None] - knots).abs() > 10 * h).all(-1)
    assert away.double().mean() > 0.9
    np.testing.assert_allclose(head.pdf(p, y)[away].numpy(), slope[away].numpy(), rtol=1e-6)


def test_density_at_a_knot_is_the_piece_to_its_right() -> None:
    head = Spline(num_knots=3)
    raw = torch.randn(4, head.input_size, dtype=torch.float64)
    raw[:, 0] = 0  # loc = 0: a knot is then exactly a sum of gaps, with no rounding
    p = head(raw)
    knots = head.quantiles(p, head.levels)
    for i in range(2):
        expected = math.log(0.25) - torch.log(p["gaps"][..., i])
        torch.testing.assert_close(head.log_prob(p, knots[..., i].contiguous()), expected)
    tail = math.log(0.25) - torch.log(p["right_scale"])
    torch.testing.assert_close(head.log_prob(p, knots[..., 2].contiguous()), tail)


def _integrate_over_levels(ref: _SplineReference, f, kink: float | None = None) -> float:
    """Integrate ``f(level, Q(level))`` over (0, 1) for one scalar distribution.

    The pieces are integrated in the level. A tail is integrated in ``v``, minus the log of
    its share of the tail mass, where the quantile function is linear, so that no
    integrand has a singularity. ``kink`` is a level where ``f`` has a kink.
    """
    a, k = ref.a, ref.k
    a1, bk = float(a[0]), 1 - float(a[-1])

    def quad(g, lo: float, hi: float) -> float:
        return integrate.quad(g, lo, hi, epsabs=1e-14, epsrel=1e-12, limit=200)[0]

    def split(lo: float, hi: float, at: float | None) -> list[tuple[float, float]]:
        return [(lo, at), (at, hi)] if at is not None and lo < at < hi else [(lo, hi)]

    total = 0.0
    for lo, hi in zip(a[:-1].tolist(), a[1:].tolist(), strict=True):
        for x0, x1 in split(lo, hi, kink):
            total += quad(lambda u: f(u, float(ref.ppf(u))), x0, x1)
    left_kink = -math.log(kink / a1) if kink is not None and kink < a1 else None
    right_kink = -math.log((1 - kink) / bk) if kink is not None and 1 - kink < bk else None
    for x0, x1 in split(0.0, math.inf, left_kink):
        total += quad(
            lambda v: a1 * math.exp(-v) * f(a1 * math.exp(-v), float(k[0] - ref.s_l * v)), x0, x1
        )
    for x0, x1 in split(0.0, math.inf, right_kink):
        total += quad(
            lambda v: bk * math.exp(-v) * f(1 - bk * math.exp(-v), float(k[-1] + ref.s_r * v)),
            x0,
            x1,
        )
    return total


@pytest.mark.parametrize(("levels", "spread"), [(None, 1.0), (UNEVEN, 1.0), (UNEVEN, 3.0)])
def test_mean_variance_and_crps_match_quadrature(levels, spread) -> None:
    """The closed forms against scipy.integrate.quad of the quantile function."""
    head = Spline(levels=levels)
    p = _params(head, batch=6, spread=spread)
    y = _targets(head, p)
    mean, std, crps = head.mean(p), head.stddev(p), head.crps(p, y)
    for i, row in _rows(p):
        ref = _SplineReference(row, head.levels)
        m = _integrate_over_levels(ref, lambda a, x: x)
        var = _integrate_over_levels(ref, lambda a, x, m=m: (x - m) ** 2)
        np.testing.assert_allclose(float(mean[i]), m, rtol=1e-6, atol=1e-9)
        np.testing.assert_allclose(float(std[i]) ** 2, var, rtol=1e-6)
        # CRPS = 2 * the integral of the pinball loss over the level; its kink is at F(y).
        target = float(y[i])

        def pinball(a: float, x: float, target: float = target) -> float:
            return 2 * (target - x) * (a - (target < x))

        total = _integrate_over_levels(ref, pinball, kink=float(ref.cdf(target)))
        np.testing.assert_allclose(float(crps[i]), total, rtol=1e-6)


def test_crps_matches_the_integral_over_the_target_axis() -> None:
    """CRPS = the integral of (F(x) - 1{x >= y})^2 dx, the definition, by quadrature."""
    head = Spline(num_knots=5)
    p = _params(head, batch=4)
    y = _targets(head, p)
    crps = head.crps(p, y)
    for i, row in _rows(p):
        ref = _SplineReference(row, head.levels)
        target = float(y[i])
        points = sorted([*ref.k.tolist(), target])
        lo, hi = points[0] - 60 * float(ref.s_l), points[-1] + 60 * float(ref.s_r)

        def squared(x: float, target: float = target, ref=ref) -> float:
            return (float(ref.cdf(x)) - (x >= target)) ** 2

        edges = [lo, *points, hi]
        total = sum(
            integrate.quad(squared, a, b, epsabs=0, epsrel=1e-12)[0]
            for a, b in zip(edges[:-1], edges[1:], strict=True)
            if b > a
        )
        np.testing.assert_allclose(float(crps[i]), total, rtol=1e-6)


def test_crps_is_the_absolute_error_of_a_point_mass() -> None:
    """With every gap and tail scale near 0 the distribution is a point at loc."""
    head = Spline(num_knots=3, min_positive=1e-12)
    raw = torch.full((3, head.input_size), -1e4, dtype=torch.float64)
    raw[:, 0] = torch.tensor([0.0, 1.0, -2.0])
    y = torch.tensor([0.5, -1.0, 3.0], dtype=torch.float64)
    p = head(raw)
    np.testing.assert_allclose(head.crps(p, y).numpy(), (y - p["loc"]).abs().numpy(), rtol=1e-9)


def test_crps_estimate_from_samples() -> None:
    """The estimate that the error of a head without a closed form names."""
    head = Spline(event_shape=2, num_knots=5)
    p = _params(head, batch=3)
    y = _targets(head, p)
    n = 200_000
    z = head.sample(p, (2, n), generator=torch.Generator().manual_seed(0))
    first = (z[0] - y).abs()
    estimate = first.mean(0) - (z[0] - z[1]).abs().mean(0) / 2
    # Six standard errors of the two means, from their sample variances.
    error = 6 * torch.sqrt((first.var(0) + (z[0] - z[1]).abs().var(0) / 4) / n)
    assert torch.all((estimate - head.crps(p, y)).abs() <= error)


def test_crps_is_non_negative_and_its_gradient_in_y_is_bounded() -> None:
    head = Spline(event_shape=2)
    for dtype in (torch.float32, torch.float64):
        p = _params(head, batch=512, spread=3.0, dtype=dtype)
        y = _targets(head, p).requires_grad_()
        crps = head.crps(p, y)
        (grad,) = torch.autograd.grad(crps.sum(), y)
        assert torch.all(crps >= 0)
        assert torch.all(grad.abs() <= 1 + 1e-5)  # |F(y) - 1 + F(y)| <= 1


def test_crps_of_an_infinite_target_is_infinite_not_nan() -> None:
    head = Spline()
    p = _params(head, batch=2)
    for value in (math.inf, -math.inf):
        assert torch.all(head.crps(p, torch.full((2,), value, dtype=torch.float64)) == math.inf)


def test_heads_without_a_closed_form_have_no_crps() -> None:
    # A real-valued head whose CRPS has no closed form in kleros (SPEC §9.5).
    head = kleros.layers.IndependentJohnsonSU()
    assert not head.has_crps and Spline.has_crps
    p = head(torch.zeros(2, head.input_size))
    with pytest.raises(NotImplementedError, match=r"no closed-form CRPS.*sample\(p, \(2, n\)\)"):
        head.crps(p, torch.zeros(2))
    with pytest.raises(NotImplementedError, match="no closed-form CRPS"):
        head.bind(p).crps(torch.zeros(2))
    # The estimate it names diverges without a mean, which this head allows (df <= 1).
    heavy = kleros.layers.IndependentMixtureStudentT(df=0.8, num_components=2)
    q = heavy(torch.zeros(2, heavy.input_size))
    with pytest.raises(NotImplementedError, match="needs a finite mean.*df <= 1"):
        heavy.crps(q, torch.zeros(2))
    # The skew Student's t has a closed form for df > 1 only (design 0026, Q2).
    skew = kleros.layers.IndependentSkewStudentT(df=0.8)
    assert skew.has_crps
    with pytest.raises(ValueError, match="needs df > 1, where the mean exists"):
        skew.crps(skew(torch.zeros(2, skew.input_size)), torch.zeros(2))
    spline = Spline()
    q = _params(spline, batch=2)
    y = torch.zeros(2, dtype=torch.float64)
    assert torch.equal(spline.bind(q).crps(y), spline.crps(q, y))
    with pytest.raises(ValueError, match="crps expects y of shape"):
        spline.crps(q, torch.zeros(2, 1))


def test_no_torch_equivalent_and_no_kl() -> None:
    head = Spline()
    p = _params(head, batch=2)
    with pytest.raises(NotImplementedError, match="no torch.distributions equivalent"):
        head.to_torch(p)
    with pytest.raises(NotImplementedError, match="no closed-form KL"):
        head.kl_divergence(p, p)


# ---------------------------------------------------------------- accuracy (appendix A)


@pytest.mark.parametrize("levels", [None, UNEVEN])
def test_float32_matches_float64(levels) -> None:
    head = Spline(event_shape=2, levels=levels)
    p32 = _params(head, batch=4096, dtype=torch.float32)
    p64 = {k: v.double() for k, v in p32.items()}
    y = _targets(head, p32)
    std = head.stddev(p64)
    for name in ("crps", "cdf"):
        got, want = getattr(head, name)(p32, y), getattr(head, name)(p64, y.double())
        np.testing.assert_allclose(got.numpy(), want.numpy(), rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(head.stddev(p32).numpy(), std.numpy(), rtol=1e-4)
    # The mean is a difference of the two halves: accurate relative to the spread.
    assert torch.all((head.mean(p32).double() - head.mean(p64)).abs() <= 1e-5 * std)
    qs = (0.001, 0.07, 0.5, 0.93, 0.999)
    q_error = (head.quantiles(p32, qs).double() - head.quantiles(p64, qs)).abs()
    assert torch.all(q_error <= 1e-5 * std[..., None])


def test_gaps_at_their_floor_stay_finite() -> None:
    """Raw values of scale 30 put gaps at min_positive, where knots coincide in float32."""
    head = Spline(event_shape=2, num_knots=9)
    g = torch.Generator().manual_seed(0)
    raw = (torch.randn(4096, head.input_size, generator=g) * 30).requires_grad_()
    p = head(raw)
    assert float((p["gaps"] < 1e-5).float().mean()) > 0.2  # the regime is reached
    y = _targets(head, {k: v.detach() for k, v in p.items()})
    crps = head.crps(p, y)
    (grad,) = torch.autograd.grad(crps.sum(), raw)
    assert torch.isfinite(crps).all() and torch.isfinite(grad).all()
    assert torch.all(grad.abs() <= 1 + 1e-5)  # bounded at any raw value
    p64 = {k: v.detach().double() for k, v in p.items()}
    want = head.crps(p64, y.double())
    scale = head.stddev(p64)
    assert torch.all((crps.detach().double() - want).abs() <= 1e-4 * want + 1e-5 * scale)
    for name in ("mean", "stddev"):
        assert torch.isfinite(getattr(head, name)(p)).all()
    assert torch.isfinite(head.log_prob(p, y)).all() and torch.isfinite(head.cdf(p, y)).all()


def test_large_location_keeps_its_accuracy_in_float32() -> None:
    """The formulas work on y - loc and sums of gaps, so a large location costs nothing."""
    head = Spline(event_shape=2, num_knots=9, target_loc=250_000.0, target_scale=3.0)
    p32 = _params(head, batch=2048, dtype=torch.float32)
    p64 = {k: v.double() for k, v in p32.items()}
    y = _targets(head, p32)
    std = head.stddev(p64)
    np.testing.assert_allclose(head.stddev(p32).numpy(), std.numpy(), rtol=1e-5)
    crps32, crps64 = head.crps(p32, y), head.crps(p64, y.double())
    np.testing.assert_allclose(crps32.numpy(), crps64.numpy(), rtol=1e-4, atol=1e-5 * 3.0)
    # The mean cannot be more accurate than one unit in the last place of loc.
    ulp = torch.finfo(torch.float32).eps * 250_000.0
    assert torch.all((head.mean(p32).double() - head.mean(p64)).abs() <= 2 * ulp)


def test_standardisation_scales_every_positive_parameter() -> None:
    plain = Spline(num_knots=5)
    scaled = Spline(num_knots=5, target_loc=10.0, target_scale=4.0)
    raw = torch.randn(8, plain.input_size, dtype=torch.float64)
    p, q = plain(raw), scaled(raw)
    torch.testing.assert_close(q["loc"], 10 + 4 * p["loc"])
    for name in ("gaps", "left_scale", "right_scale"):
        torch.testing.assert_close(q[name], 4 * p[name])
    y = torch.randn(8, dtype=torch.float64)
    # The score has the units of y; the loss undoes them.
    torch.testing.assert_close(scaled.crps(q, 10 + 4 * y), 4 * plain.crps(p, y))
    loss_p = kleros.losses.CRPSLoss(plain)(p, y)
    loss_q = kleros.losses.CRPSLoss(scaled, validate=False)(q, 10 + 4 * y)
    torch.testing.assert_close(loss_p, loss_q)


# ---------------------------------------------------------------- training and sampling


def test_likelihood_losses_refuse_the_head() -> None:
    head = Spline()
    with pytest.raises(TypeError, match=r"piecewise-constant density.*CRPSLoss\(head\)"):
        kleros.losses.NLLLoss(head)
    model = nn.Sequential(kleros.layers.BayesianLinear(in_features=3, out_features=21), head)
    with pytest.raises(TypeError, match=r"CRPSLoss\(head\)"):
        kleros.losses.ELBOLoss(head, model, num_train=10)
    # The density itself stays, for evaluation.
    p = _params(head, batch=4)
    assert head.nll(p, torch.zeros(4, dtype=torch.float64)).shape == (4,)


def test_rsample_has_gradients_in_every_parameter() -> None:
    head = Spline(event_shape=2, num_knots=5)
    raw = torch.randn(8, head.input_size, dtype=torch.float64, requires_grad=True)
    z = head.rsample(head(raw), (4096,), generator=torch.Generator().manual_seed(0))
    (grad,) = torch.autograd.grad(z.sum(), raw)
    assert torch.all(grad.abs().sum(0) > 0)  # every raw value moves some sample


def test_crps_loss_recovers_the_quantiles_of_a_skewed_target() -> None:
    """Training with the CRPS puts the knots on the quantiles of the data."""
    torch.manual_seed(0)
    n = 20_000
    y = 3 + torch.exp(0.75 * torch.randn(n))  # log-normal: skewed to the right
    head = Spline().estimate_target_stats_(y)
    raw = nn.Parameter(torch.zeros(head.input_size))
    loss_fn = kleros.losses.CRPSLoss(head)
    optimizer = torch.optim.Adam([raw], lr=0.05)
    for _ in range(600):
        idx = torch.randint(0, n, (1024,))
        optimizer.zero_grad()
        loss_fn(head(raw.expand(1024, -1)), y[idx]).backward()
        optimizer.step()
    levels = (0.01, 0.05, 0.2, 0.35, 0.5, 0.65, 0.8, 0.95, 0.99)
    with torch.no_grad():
        params = head(raw[None])
        fitted = head.quantiles(params, levels)[0]
        mean, std = head.mean(params), head.stddev(params)
    # Coverage of each fitted quantile on the data: binomial error of n draws, six sigma,
    # plus the bias of 600 noisy steps.
    coverage = (y[:, None] <= fitted).float().mean(0)
    tolerance = torch.tensor([6 * math.sqrt(q * (1 - q) / n) + 0.01 for q in levels])
    assert torch.all((coverage - torch.tensor(levels)).abs() <= tolerance), coverage
    # Six standard errors of the sample mean; the standard deviation of a log-normal has
    # a heavy-tailed estimator, and the exponential tail a bias: 10 %.
    assert abs(float(mean) - float(y.mean())) <= 6 * float(y.std()) / math.sqrt(n) + 0.02
    assert abs(float(std) / float(y.std()) - 1) <= 0.1


# ---------------------------------------------------------------- export


def _model(head) -> nn.Sequential:
    torch.manual_seed(0)
    proj = nn.Linear(4, head.input_size)
    return nn.Sequential(proj, head).eval()


SERVED = (0.001, 0.03, 0.5, 0.62, 0.99, 0.999)  # both tails, a knot and inside pieces


@pytest.mark.onnx
@pytest.mark.parametrize("levels", [None, UNEVEN])
def test_onnx_round_trip_in_the_pieces_and_both_tails(levels, tmp_path) -> None:
    import onnxruntime as ort

    head = Spline(event_shape=2, levels=levels, target_loc=50.0, target_scale=20.0)
    model = _model(head)
    path = tmp_path / "spline.onnx"
    kleros.serving.export_onnx(
        model,
        torch.randn(8, 4),
        path,
        summaries=("mean", "stddev"),
        quantiles=SERVED,
        noise_input=True,
        include_params=True,
    )
    session = ort.InferenceSession(str(path))
    x = torch.cat([torch.randn(11, 4), torch.full((2, 4), 40.0), torch.full((2, 4), -40.0)])
    # Noise in both tails, on a knot and inside the pieces.
    noise = torch.rand(3, 15, 2, generator=torch.Generator().manual_seed(0))
    noise[0, :, 0], noise[1, :, 0], noise[2, :, 0] = 1e-5, 1 - 1e-5, head.levels[1]
    names = [o.name for o in session.get_outputs()]
    out = dict(zip(names, session.run(None, {"x": x.numpy(), "noise": noise.numpy()}), strict=True))
    p = {k: torch.from_numpy(out[f"params.{k}"]) for k in head.param_specs()}
    with torch.no_grad():
        qs = head.quantiles(p, SERVED)
        expected = {"mean": head.mean(p), "stddev": head.stddev(p)}
        expected["sample"] = head.transform_noise(p, noise)
    quantile_names = [n for n in names if n.startswith("p") and not n.startswith("params.")]
    assert len(quantile_names) == len(SERVED)
    for i, name in enumerate(quantile_names):
        expected[name] = qs[..., i]
    for name, want in expected.items():
        np.testing.assert_allclose(out[name], want.numpy(), rtol=1e-4, atol=1e-5 * 20, err_msg=name)


@pytest.mark.pt2
def test_pt2_round_trip_in_the_pieces_and_both_tails(tmp_path) -> None:
    head = Spline(event_shape=2, levels=UNEVEN, target_loc=50.0, target_scale=20.0)
    model = _model(head)
    path = tmp_path / "spline.pt2"
    kleros.serving.export_pt2(
        model, torch.randn(8, 4), path, summaries=("mean", "stddev"), quantiles=SERVED
    )
    program = kleros.serving.load_pt2(path)
    x = torch.cat([torch.randn(11, 4), torch.full((2, 4), 40.0), torch.full((2, 4), -40.0)])
    out = program(x)
    with torch.no_grad():
        p = model(x)
        qs = head.quantiles(p, SERVED)
    np.testing.assert_allclose(out["mean"].numpy(), head.mean(p).numpy(), rtol=1e-4, atol=2e-4)
    served = [v for k, v in out.items() if k.startswith("p") and not k.startswith("params.")]
    assert len(served) == len(SERVED)
    for i, value in enumerate(served):
        np.testing.assert_allclose(value.numpy(), qs[..., i].numpy(), rtol=1e-4, atol=2e-4)
