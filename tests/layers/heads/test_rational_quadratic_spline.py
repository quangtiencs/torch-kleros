"""Formulas specific to the rational-quadratic spline head (design 0035)."""

import math

import numpy as np
import pytest
import torch
import torch.nn as nn
from cases.rational_quadratic_spline import _RationalSplineReference
from scipy import integrate
from torch import Tensor

import kleros
from kleros.layers.heads import rational_quadratic_spline as rqs

Spline = kleros.layers.IndependentRationalQuadraticSpline
UNEVEN = (0.02, 0.1, 0.4, 0.7, 0.97)


def _params(head, batch: int = 6, spread: float = 1.0, dtype=torch.float64, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    return head(torch.randn(batch, head.input_size, generator=g, dtype=dtype) * spread)


def _targets(head, p, seed: int = 1) -> torch.Tensor:
    """Targets inside the pieces and in both tails: quantiles at levels spread over (0, 1)."""
    g = torch.Generator().manual_seed(seed)
    u = torch.rand(p["loc"].shape, generator=g, dtype=torch.float64) * 0.998 + 0.001
    return head.transform_noise(p, u.to(p["loc"].dtype))


def _quad(f, edges) -> float:
    return sum(
        integrate.quad(f, lo, hi, limit=400, epsabs=1e-15, epsrel=1e-13)[0]
        for lo, hi in zip(edges[:-1], edges[1:], strict=True)
    )


# ---------------------------------------------------------------- construction


def test_default_levels_and_sizes() -> None:
    head = Spline()
    assert head.num_knots == 19 and head.input_size == 38
    assert head.levels == tuple(i / 20 for i in range(1, 20))
    assert head.loc_level == 0.5
    assert Spline.params_size(event_shape=(2, 3), num_knots=5) == 10 * 6
    assert "num_knots=19" in repr(head)
    head = Spline(levels=UNEVEN)
    assert head.loc_level == 0.4 and head._constructor_kwargs()["levels"] == list(UNEVEN)


@pytest.mark.parametrize(
    ("kwargs", "error", "match"),
    [
        ({"num_knots": 4}, ValueError, "odd int num_knots >= 3"),
        ({"levels": (0.2, 0.8)}, ValueError, "at least 3 levels"),
        ({"levels": (0.5, 0.2, 0.9)}, ValueError, "strictly increasing and inside"),
        ({"levels": "0.1"}, TypeError, "sequence of floats"),
    ],
)
def test_constructor_errors(kwargs, error, match) -> None:
    with pytest.raises(error, match=match) as info:
        Spline(**kwargs)
    if error is ValueError:
        assert "IndependentRationalQuadraticSpline" in str(info.value)


# ---------------------------------------------------------------- the spline


def test_at_zero_raw_it_is_the_linear_spline_quantile_head() -> None:
    """Equal gaps, ratios of 1 and tails that match the slopes give straight pieces."""
    head, linear = (
        Spline(event_shape=2, num_knots=7),
        kleros.layers.IndependentSplineQuantile(event_shape=2, num_knots=7),
    )
    raw = torch.zeros(3, head.input_size, dtype=torch.float64)
    p = head(raw)
    q = linear(raw[:, : linear.input_size])
    y = torch.tensor([[-3.0, -0.4], [0.1, 0.7], [1.9, 4.0]], dtype=torch.float64)
    # derivative_ratios are 1 + min_positive: the pieces bend by about 1e-6.
    close = {"rtol": 1e-5, "atol": 1e-6}
    for name in ("log_prob", "cdf", "crps", "expected_excess"):
        torch.testing.assert_close(getattr(head, name)(p, y), getattr(linear, name)(q, y), **close)
    for name in ("mean", "stddev", "entropy"):
        torch.testing.assert_close(getattr(head, name)(p), getattr(linear, name)(q), **close)
    levels = (0.01, 0.2, 0.5, 0.77, 0.99)
    torch.testing.assert_close(head.quantiles(p, levels), linear.quantiles(q, levels), **close)


@pytest.mark.parametrize("levels", [None, UNEVEN])
def test_knots_are_the_quantiles_at_the_levels(levels) -> None:
    head = Spline(event_shape=2, levels=levels)
    p = _params(head)
    knots = head.quantiles(p, head.levels)
    torch.testing.assert_close(knots.diff(dim=-1), p["gaps"], rtol=1e-9, atol=1e-12)
    assert torch.equal(head.quantile(p, head.loc_level), p["loc"])


@pytest.mark.parametrize("levels", [None, UNEVEN])
def test_quantiles_and_noise_match_the_reference(levels) -> None:
    head = Spline(levels=levels)
    p = _params(head, batch=16, spread=2.0)
    ref = _RationalSplineReference(p, head.levels)
    inside = [0.3 * a + 0.7 * b for a, b in zip(head.levels[:-1], head.levels[1:], strict=True)]
    qs = (1e-6, 1e-3, *head.levels, *inside, 1 - 1e-3, 1 - 1e-6)
    expected = np.stack([ref.ppf(q) for q in qs], -1)
    np.testing.assert_allclose(head.quantiles(p, qs).numpy(), expected, rtol=1e-10, atol=1e-12)
    for i, q in enumerate(qs):
        got = head.transform_noise(p, torch.full((16,), q, dtype=torch.float64))
        np.testing.assert_allclose(got.numpy(), expected[:, i], rtol=1e-10, atol=1e-12)


def test_quantiles_never_cross_and_the_cdf_inverts_them() -> None:
    head = Spline(event_shape=3, num_knots=9)
    levels = torch.linspace(1e-4, 1 - 1e-4, 201, dtype=torch.float64).tolist()
    for dtype in (torch.float64, torch.float32):
        p = _params(head, batch=256, spread=5.0, dtype=dtype)
        assert torch.all(head.quantiles(p, levels).diff(dim=-1) >= 0)
    p = _params(head, batch=64, spread=3.0)
    for q in (1e-4, 0.01, 0.13, 0.5, 0.61, 0.95, 1 - 1e-4):
        y = head.quantile(p, q)
        # A rounding of y by eps |y| moves the cdf by the density times that.
        tolerance = 1e-14 * head.pdf(p, y) * (y.abs() + head.stddev(p)) + 1e-13
        assert torch.all((head.cdf(p, y) - q).abs() <= tolerance)


def test_density_is_continuous_and_the_derivative_of_the_cdf() -> None:
    head = Spline(levels=UNEVEN)
    p = _params(head, batch=32, spread=2.0)
    knots = head.quantiles(p, head.levels)
    wide = _per_knot(p, len(head.levels))

    def jump(h: float) -> Tensor:
        step = h * head.stddev(p)[:, None]
        return (head.log_prob(wide, knots + step) - head.log_prob(wide, knots - step)).abs()

    # Steep pieces make the log density move fast, but the step shrinks with h: no jump.
    assert torch.all(jump(1e-11) <= 0.02 * jump(1e-9) + 1e-7)
    y = _targets(head, p).requires_grad_()
    (slope,) = torch.autograd.grad(head.cdf(p, y).sum(), y)
    np.testing.assert_allclose(slope.numpy(), head.pdf(p, y.detach()).numpy(), rtol=1e-10)


def _per_knot(p, n: int):
    """The params of a scalar head repeated ``n`` times on a new batch axis."""
    pieces = ("gaps", "derivative_ratios")
    return {
        k: v[:, None, :].expand(-1, n, -1) if k in pieces else v[:, None].expand(-1, n)
        for k, v in p.items()
    }


# ---------------------------------------------------------------- closed forms against quadrature


def _branches(p) -> dict[str, float]:
    """Return the share of the pieces in each branch of the bin integrals."""
    head = Spline(num_knots=p["gaps"].shape[-1] + 1)
    d0, d1 = head._derivatives(p)
    a, r, _, delta = rqs._shape(d0, d1)
    b = -delta / a
    complex_ = b * b < 4 * r
    return {
        "r<0": float((r < 0).double().mean()),
        "0<=r<=1/2": float(((r >= 0) & (r <= 0.5)).double().mean()),
        "r>1/2": float((r > 0.5).double().mean()),
        "complex, r>1/2": float((complex_ & (r > 0.5)).double().mean()),
        "complex, r<=1/2": float((complex_ & (r <= 0.5)).double().mean()),
    }


@pytest.mark.parametrize(("spread", "rtol"), [(0.5, 1e-9), (2.0, 1e-9), (5.0, 1e-7)])
def test_moments_entropy_tails_and_crps_match_quadrature(spread: float, rtol: float) -> None:
    """The closed forms against scipy quadrature of the reference spline.

    At a raw spread of 5 the derivatives reach 1e3 and beyond, where scipy's quadrature
    of the steep pieces is the error; :func:`test_bin_integrals_match_mpmath` checks the
    pieces themselves there.
    """
    head = Spline(num_knots=7)
    p = _params(head, batch=24, spread=spread, seed=3)
    if spread == 2.0:
        assert all(v > 0 for v in _branches(p).values()), _branches(p)
    ref = _RationalSplineReference(p, head.levels)
    edges = [0.0, *head.levels, 1.0]
    mean, std, ent = head.mean(p), head.stddev(p), head.entropy(p)
    y = _targets(head, p, seed=4)
    crps = head.crps(p, y)
    k = head.quantile(p, 0.37) + 0.1 * std
    excess, deficit = head.expected_excess(p, k), head._expected_deficit(p, k)
    upper, lower = head.upper_cvar(p, 0.9), head.lower_cvar(p, 0.2)
    for i in range(24):
        one = ref.element((i,))

        def q(u, one=one) -> float:
            return float(one.ppf(u))

        m = _quad(q, edges)
        s = math.sqrt(_quad(lambda u, m=m: (q(u) - m) ** 2, edges))
        h = _quad(lambda u, one=one: float(one.log_slope(u)), edges)
        f_k = float(one.cdf(float(k[i])))
        e = _quad(lambda u, i=i: q(u) - float(k[i]), [f_k, *[x for x in edges if x > f_k]])
        d = _quad(lambda u, i=i: float(k[i]) - q(u), [*[x for x in edges if x < f_k], f_k])
        f_y = float(one.cdf(float(y[i])))
        above = [f_y, *[x for x in edges if x > f_y]]
        below = [*[x for x in edges if x < f_y], f_y]
        gini = _quad(lambda u, m=m: (2 * u - 1) * (q(u) - m), edges)
        spread = _quad(lambda u, i=i: q(u) - float(y[i]), above)
        spread += _quad(lambda u, i=i: float(y[i]) - q(u), below)
        score = spread - gini
        up = _quad(q, [0.9, *[x for x in edges if x > 0.9]]) / 0.1
        lo = _quad(q, [*[x for x in edges if x < 0.2], 0.2]) / 0.2
        scale = s  # absolute floors relative to the spread
        np.testing.assert_allclose(float(mean[i]), m, rtol=rtol, atol=1e-10 * scale)
        np.testing.assert_allclose(float(std[i]), s, rtol=rtol)
        np.testing.assert_allclose(float(ent[i]), h, rtol=rtol, atol=rtol)
        np.testing.assert_allclose(float(excess[i]), e, rtol=10 * rtol, atol=1e-10 * scale)
        np.testing.assert_allclose(float(deficit[i]), d, rtol=10 * rtol, atol=1e-10 * scale)
        np.testing.assert_allclose(float(crps[i]), score, rtol=10 * rtol, atol=1e-10 * scale)
        np.testing.assert_allclose(float(upper[i]), up, rtol=rtol, atol=1e-10 * scale)
        np.testing.assert_allclose(float(lower[i]), lo, rtol=rtol, atol=1e-10 * scale)


def test_bin_integrals_match_mpmath() -> None:
    """Mean, second moment, first moment, log slope and partial integral of one piece.

    Derivatives from 1e-8 to 1e8 cover every branch: ``r < 0``, ``|r| <= 1/2`` (series),
    ``r > 1/2`` (closed form) and the real and complex roots of the log slope.
    """
    import mpmath

    mpmath.mp.dps = 40
    g = torch.Generator().manual_seed(0)
    d0 = torch.exp(torch.empty(40, dtype=torch.float64).uniform_(-18, 18, generator=g))
    d1 = torch.exp(torch.empty(40, dtype=torch.float64).uniform_(-18, 18, generator=g))
    near = torch.tensor([1.0, 0.5, 2.0, 0.9, 3.0, 1e-8, 1e8, 0.2], dtype=torch.float64)
    d0 = torch.cat([d0, near, near.flip(0)])
    d1 = torch.cat([d1, near.flip(0), near])
    xi = torch.rand(d0.shape, generator=g, dtype=torch.float64)
    a, r, delta, f = rqs._bin_integrals(d0, d1)
    log_a = torch.log(a)
    b = -delta / a
    got = {
        "mean": 0.5 + delta * f["P"] / (4 * a),
        "second": (4 * f["M12"] + delta**2 * f["T"]) / (16 * a**2),
        "first": 0.25 + f["M11"] / (4 * a) + delta * f["P"] / (8 * a),
        "log slope": -log_a
        + rqs._half_log_quadratic(b, r, torch.log(d0) - log_a, torch.log(d1) - log_a)
        - 2 * f["L"],
        "partial": rqs._upper_partial(d0, d1, xi),
    }
    for i in range(len(d0)):
        x0, x1, t0 = (mpmath.mpf(float(v[i])) for v in (d0, d1, xi))

        def rq(t, x0=x0, x1=x1):
            return t * (t + x0 * (1 - t)) / (t * t + (1 - t) ** 2 + (x0 + x1) * t * (1 - t))

        def slope(t, x0=x0, x1=x1):
            den = t * t + (1 - t) ** 2 + (x0 + x1) * t * (1 - t)
            num = x1 * t * t + 2 * t * (1 - t) + x0 * (1 - t) ** 2
            return mpmath.log(num) - 2 * mpmath.log(den)

        grid = mpmath.linspace(0, 1, 41)
        want = {
            "mean": mpmath.quad(rq, grid),
            "second": mpmath.quad(lambda t: (rq(t) - 0.5) ** 2, grid),
            "first": mpmath.quad(lambda t: t * rq(t), grid),
            "log slope": mpmath.quad(slope, grid),
            "partial": mpmath.quad(rq, mpmath.linspace(t0, 1, 41)),
        }
        for name, value in want.items():
            pair = (float(d0[i]), float(d1[i]), float(xi[i]))
            # The log slope sums terms of the size of log d0 and log d1.
            size = 1 + abs(math.log(pair[0])) + abs(math.log(pair[1])) if name == "log slope" else 1
            error = abs(float(got[name][i]) - float(value))
            assert error <= 5e-12 * size, (name, pair, error)


def test_half_log_quadratic_in_every_branch() -> None:
    """``1/2 int log(1 + b u + c u^2)`` for real and complex roots, both sides of 1/2."""
    import mpmath

    cases = [(0.0, 0.0), (0.3, 0.1), (-1.2, 0.3), (1.9, 0.95), (0.1, 0.4), (0.4, 0.8)]
    cases += [(0.0, 0.99), (-0.3, -0.6), (0.0, -0.99), (0.6, -0.3), (-1.99, 0.995)]
    b = torch.tensor([c[0] for c in cases], dtype=torch.float64)
    c = torch.tensor([c[1] for c in cases], dtype=torch.float64)
    got = rqs._half_log_quadratic(b, c, torch.log(1 - b + c), torch.log(1 + b + c))
    for i, (bb, cc) in enumerate(cases):
        want = mpmath.quad(lambda u, b=bb, c=cc: mpmath.log(1 + b * u + c * u * u), [-1, 0, 1]) / 2
        np.testing.assert_allclose(float(got[i]), float(want), rtol=1e-12, atol=1e-14)


# ---------------------------------------------------------------- accuracy and limits


@pytest.mark.parametrize("levels", [None, UNEVEN])
def test_float32_matches_float64(levels) -> None:
    """float32 errors stay within the rounding of the inputs times their conditioning.

    A rounding of ``y`` by ``eps |y - loc|`` moves the cdf by the density times that and the
    log density by its slope times that; both are large where a piece is steep.
    """
    head = Spline(event_shape=2, levels=levels)
    p32 = _params(head, batch=2048, spread=2.0, dtype=torch.float32)
    p64 = {k: v.double() for k, v in p32.items()}
    y = _targets(head, p32)
    y64 = y.double().requires_grad_()
    eps = torch.finfo(torch.float32).eps
    std = head.stddev(p64)
    size = (y64.detach() - p64["loc"]).abs() + std
    log_prob = head.log_prob(p64, y64)
    (slope,) = torch.autograd.grad(log_prob.sum(), y64)
    y64 = y64.detach()
    conditioning = {
        "cdf": head.pdf(p64, y64) * size,
        "log_prob": slope.abs() * size,
        "crps": size,
        "expected_excess": size,
    }
    for name, cond in conditioning.items():
        got, want = getattr(head, name)(p32, y).double(), getattr(head, name)(p64, y64)
        tolerance = 4 * eps * cond + 1e-4 * want.abs() + 1e-5 * (std if cond is size else 1)
        assert torch.all((got - want).abs() <= tolerance), name
    np.testing.assert_allclose(head.stddev(p32).numpy(), std.numpy(), rtol=1e-4)
    assert torch.all((head.mean(p32).double() - head.mean(p64)).abs() <= 1e-5 * std)
    ent = head.entropy(p64)
    assert torch.all((head.entropy(p32).double() - ent).abs() <= 1e-5 * ent.abs().clamp(min=1))
    qs = (0.001, 0.07, 0.5, 0.93, 0.999)
    q_error = (head.quantiles(p32, qs).double() - head.quantiles(p64, qs)).abs()
    assert torch.all(q_error <= 1e-5 * std[..., None])


def test_large_raw_values_stay_finite_with_finite_gradients() -> None:
    """Raw values of scale 10 reach the clamp of log delta and gaps at their floor."""
    head = Spline(event_shape=2, num_knots=9)
    g = torch.Generator().manual_seed(0)
    raw = (torch.randn(4096, head.input_size, generator=g) * 10).requires_grad_()
    p = head(raw)
    y = _targets(head, {k: v.detach() for k, v in p.items()})
    values = {
        "log_prob": head.log_prob(p, y),
        "cdf": head.cdf(p, y),
        "crps": head.crps(p, y),
        "mean": head.mean(p),
        "stddev": head.stddev(p),
        "entropy": head.entropy(p),
        "upper_cvar": head.upper_cvar(p, 0.95),
        "lower_cvar": head.lower_cvar(p, 0.05),
    }
    for name, value in values.items():
        (grad,) = torch.autograd.grad(value.sum(), raw, retain_graph=True)
        assert torch.isfinite(value).all(), name
        assert torch.isfinite(grad).all(), name


def test_score_has_a_finite_gradient_at_the_safe_value() -> None:
    """A masked target is replaced by ``safe_value``; its gradient must not be NaN."""
    head = Spline(event_shape=2, num_knots=5)
    raw = torch.randn(64, head.input_size, generator=torch.Generator().manual_seed(0))
    raw.requires_grad_()
    p = head(raw)
    y = head.safe_value(p)
    for value in (head.crps(p, y), head.log_prob(p, y), head.expected_excess(p, y)):
        (grad,) = torch.autograd.grad(value.sum(), raw, retain_graph=True)
        assert torch.isfinite(value).all() and torch.isfinite(grad).all()


def test_standardisation_scales_every_positive_parameter() -> None:
    plain = Spline(num_knots=5)
    scaled = Spline(num_knots=5, target_loc=10.0, target_scale=4.0)
    raw = torch.randn(8, plain.input_size, dtype=torch.float64)
    p, q = plain(raw), scaled(raw)
    torch.testing.assert_close(q["loc"], 10 + 4 * p["loc"])
    for name in ("gaps", "left_scale", "right_scale"):
        torch.testing.assert_close(q[name], 4 * p[name])
    torch.testing.assert_close(q["derivative_ratios"], p["derivative_ratios"])
    y = torch.randn(8, dtype=torch.float64)
    torch.testing.assert_close(scaled.log_prob(q, 10 + 4 * y), plain.log_prob(p, y) - math.log(4))
    torch.testing.assert_close(scaled.entropy(q), plain.entropy(p) + math.log(4))
    torch.testing.assert_close(scaled.crps(q, 10 + 4 * y), 4 * plain.crps(p, y))


# ---------------------------------------------------------------- training


def test_maximum_likelihood_fits_a_bimodal_target() -> None:
    """NLL training finds two modes and a valley, which a normal head cannot."""
    from scipy import stats

    torch.manual_seed(0)
    n = 20_000
    side = torch.rand(n) < 0.3
    y = torch.where(side, -2 + 0.3 * torch.randn(n), 1 + 0.5 * torch.randn(n))
    head = Spline(num_knots=9).estimate_target_stats_(y)
    raw = nn.Parameter(torch.zeros(head.input_size))
    loss_fn = kleros.losses.NLLLoss(head)
    optimizer = torch.optim.Adam([raw], lr=0.05)
    for _ in range(500):
        idx = torch.randint(0, n, (1024,))
        optimizer.zero_grad()
        loss_fn(head(raw.expand(1024, -1)), y[idx]).backward()
        optimizer.step()

    def density(x: float) -> float:
        return 0.3 * stats.norm.pdf(x, -2, 0.3) + 0.7 * stats.norm.pdf(x, 1, 0.5)

    entropy = -integrate.quad(lambda x: density(x) * math.log(density(x)), -6, 5, limit=200)[0]
    normal = 0.5 * math.log(2 * math.pi * math.e * float(y.var()))
    with torch.no_grad():
        params = {k: v.expand(n, *v.shape[1:]) for k, v in head(raw[None]).items()}
        nll = float(head.nll(params, y).mean())
        at = torch.tensor([-2.0, -0.7, 1.0])
        pdf = head.pdf({k: v[:3] for k, v in params.items()}, at)
    assert entropy < nll < entropy + 0.05 and nll < normal - 0.5
    assert pdf[1] < pdf[0] / 10 and pdf[1] < pdf[2] / 10, pdf


def test_rsample_has_gradients_in_every_parameter() -> None:
    head = Spline(event_shape=2, num_knots=5)
    raw = torch.randn(8, head.input_size, dtype=torch.float64, requires_grad=True)
    z = head.rsample(head(raw), (4096,), generator=torch.Generator().manual_seed(0))
    (grad,) = torch.autograd.grad(z.sum(), raw)
    assert torch.all(grad.abs().sum(0) > 0)  # every raw value moves some sample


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
        summaries=("mean", "stddev", "entropy"),
        quantiles=SERVED,
        upper_cvar=(0.9,),
        lower_cvar=(0.1,),
        noise_input=True,
        include_params=True,
    )
    session = ort.InferenceSession(str(path))
    x = torch.cat([torch.randn(11, 4), torch.full((2, 4), 40.0), torch.full((2, 4), -40.0)])
    noise = torch.rand(3, 15, 2, generator=torch.Generator().manual_seed(0))
    noise[0, :, 0], noise[1, :, 0], noise[2, :, 0] = 1e-5, 1 - 1e-5, head.levels[1]
    names = [o.name for o in session.get_outputs()]
    out = dict(zip(names, session.run(None, {"x": x.numpy(), "noise": noise.numpy()}), strict=True))
    p = {k: torch.from_numpy(out[f"params.{k}"]) for k in head.param_specs()}
    with torch.no_grad():
        qs = head.quantiles(p, SERVED)
        expected = {"mean": head.mean(p), "stddev": head.stddev(p), "entropy": head.entropy(p)}
        expected["sample"] = head.transform_noise(p, noise)
        expected["upper_cvar90"] = head.upper_cvar(p, 0.9)
        expected["lower_cvar10"] = head.lower_cvar(p, 0.1)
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
