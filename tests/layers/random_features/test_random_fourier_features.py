"""Random Fourier features: the map against explicit references, its kernel, errors."""

import math
import warnings

import pytest
import torch
import torch.nn as nn

import kleros

RFF = kleros.layers.RandomFourierFeatures


KERNELS = ["rbf", "matern32", "matern52"]


def _layer(
    D: int = 3, R: int = 8, ell: float | None = 1.5, seed: int = 0, kernel: str = "rbf"
) -> RFF:
    torch.manual_seed(seed)
    return RFF(in_features=D, out_features=R, kernel=kernel, lengthscale=ell).double()


def _correlation(r: torch.Tensor, kernel: str) -> torch.Tensor:
    """The kernel at distance ``r`` in lengthscales: the general Matérn formula, with
    the modified Bessel function of scipy, and its limit for the RBF."""
    if kernel == "rbf":
        return torch.exp(-0.5 * r * r)
    from scipy.special import gamma, kv

    nu = {"matern32": 1.5, "matern52": 2.5}[kernel]
    a = (math.sqrt(2 * nu) * r.clamp(min=1e-12)).numpy()  # 0 * inf at 0
    out = torch.as_tensor(2 ** (1 - nu) / gamma(nu) * a**nu * kv(nu, a), dtype=r.dtype)
    return torch.where(r == 0, torch.ones_like(r), out)


def _kernel(a: torch.Tensor, b: torch.Tensor, ell: float, kernel: str = "rbf") -> torch.Tensor:
    return _correlation(torch.cdist(a, b) / ell, kernel)


# ---------------------------------------------------------------- the map


def test_formula_matches_an_explicit_reference() -> None:
    layer = _layer(D=3, R=8, ell=1.5)
    with torch.no_grad():
        layer.input_loc.copy_(torch.tensor([0.5, -2.0, 30.0]))
    x = torch.randn(4, 2, 3, dtype=torch.float64) * 3
    ell = layer.lengthscale.detach()
    assert ell.item() == pytest.approx(1.5, rel=1e-6)  # the parameter was built in float32
    z = ((x - layer.input_loc) / ell) @ layer.frequencies.T
    want = math.sqrt(2 / 8) * torch.cat([torch.cos(z), torch.sin(z)], -1)
    with torch.no_grad():
        got = layer(x)
    assert got.shape == (4, 2, 8)
    torch.testing.assert_close(got, want, rtol=1e-6, atol=1e-12)


def test_rows_have_norm_one_so_the_kernel_is_exact_on_the_diagonal() -> None:
    layer = _layer(D=5, R=64, ell=0.7)
    phi = layer(10 * torch.randn(50, 5, dtype=torch.float64))
    torch.testing.assert_close(
        (phi * phi).sum(-1), torch.ones(50, dtype=torch.float64), rtol=1e-12, atol=0
    )


def _estimate_errors(D: int, kernel: str, distance: float, draws: int = 400) -> tuple:
    """Errors of 400 estimates at one distance, and the standard deviation of one
    estimate with independent frequencies, (1 + k(2 delta) - 2 k(delta)²) / R
    (Sutherland and Schneider, 2015)."""
    R, ell = 64, 1.3
    layer = _layer(D=D, R=R, ell=ell, kernel=kernel)
    x = torch.zeros(1, D, dtype=torch.float64)
    y = torch.zeros(1, D, dtype=torch.float64)
    y[0, 0] = distance
    k = float(_correlation(torch.tensor(distance / ell, dtype=torch.float64), kernel))
    k2 = float(_correlation(torch.tensor(2 * distance / ell, dtype=torch.float64), kernel))
    sd = math.sqrt((1 + k2 - 2 * k * k) / R)
    errors = []
    with torch.no_grad():
        for _ in range(draws):
            layer.reset_parameters()
            errors.append(float(layer(x) @ layer(y).T) - k)
    return torch.tensor(errors), sd


@pytest.mark.parametrize("kernel", KERNELS)
@pytest.mark.parametrize("distance", [0.5, 1.0, 2.0])
def test_kernel_estimate_is_unbiased_with_the_independent_variance_in_one_dim(
    kernel: str, distance: float
) -> None:
    # One input dim: blocks of one frequency, so the draw is that of Rahimi and Recht.
    errors, sd = _estimate_errors(1, kernel, distance)
    assert abs(float(errors.mean())) < 4 * sd / math.sqrt(len(errors))  # 4 standard errors
    # the standard error of a standard deviation from 400 draws is about 4 %
    assert abs(float(errors.pow(2).mean().sqrt()) / sd - 1) < 0.15


@pytest.mark.parametrize("kernel", KERNELS)
@pytest.mark.parametrize("distance", [0.5, 1.0, 2.0])
def test_orthogonal_frequencies_keep_the_estimate_unbiased_and_lower_its_error(
    kernel: str, distance: float
) -> None:
    errors, sd = _estimate_errors(8, kernel, distance)
    assert abs(float(errors.mean())) < 4 * sd / math.sqrt(len(errors))
    rms = float(errors.pow(2).mean().sqrt())
    assert rms < 1.15 * sd
    if kernel == "rbf" and distance < 2:
        # design 0014, A1: a mean squared error 4 to 5 times lower at D = 8
        assert rms < 0.7 * sd


@pytest.mark.parametrize("kernel", KERNELS)
def test_gram_matrix_approaches_the_kernel(kernel: str) -> None:
    layer = _layer(D=6, R=8192, ell=2.0, kernel=kernel)
    x = torch.randn(40, 6, dtype=torch.float64)
    with torch.no_grad():
        phi = layer(x)
    # entries err by at most sqrt(1 / R) = 0.011 standard deviations each: 6 of them
    assert float((phi @ phi.T - _kernel(x, x, 2.0, kernel)).abs().max()) < 6 / math.sqrt(8192)


def test_bayesian_linear_regression_on_the_features_approaches_the_gp() -> None:
    # Weights N(0, I) on the features are a draw of the GP, so the posterior means agree.
    # The mean phi*' (Phi' Phi + s² I)^-1 Phi' y is computed in its equal kernel form,
    # phi*' Phi' (Phi Phi' + s² I)^-1 y, which needs no R x R solve.
    torch.manual_seed(0)
    n, noise, ell, R = 30, 0.3, 0.8, 32768
    x = torch.rand(n, 1, dtype=torch.float64) * 6 - 3
    y = torch.sin(2 * x[:, 0]) + noise * torch.randn(n, dtype=torch.float64)
    grid = torch.linspace(-3, 3, 50, dtype=torch.float64)[:, None]
    eye = noise**2 * torch.eye(n, dtype=torch.float64)
    want = _kernel(grid, x, ell) @ torch.linalg.solve(_kernel(x, x, ell) + eye, y)
    layer = _layer(D=1, R=R, ell=ell)
    with torch.no_grad():
        phi, phi_grid = layer(x), layer(grid)
    got = phi_grid @ phi.T @ torch.linalg.solve(phi @ phi.T + eye, y)
    # kernel entries err by about 1 / sqrt(R) = 0.006; the target spans [-1, 1]
    assert float((got - want).abs().max()) < 0.05


def test_kernel_does_not_depend_on_input_loc() -> None:
    layer = _layer(D=3, R=16, ell=1.1)
    x = torch.randn(7, 3, dtype=torch.float64)
    with torch.no_grad():
        before = layer(x)
        layer.input_loc.copy_(torch.tensor([4.0, -1.0, 0.3]))
        moved = layer(x)
    assert float((moved - before).abs().max()) > 0.1  # the features move, their kernel not
    torch.testing.assert_close(moved @ moved.T, before @ before.T, rtol=1e-10, atol=1e-12)


def test_centring_keeps_float32_accuracy_far_from_zero() -> None:
    torch.manual_seed(0)
    x = torch.randn(512, 64, dtype=torch.float64) + 250.0  # 250 spreads from 0
    layer = RFF(in_features=64, out_features=256)
    layer.estimate_lengthscale_(x)
    plain = RFF(in_features=64, out_features=256, lengthscale=layer.lengthscale.item())
    plain.load_state_dict({**layer.state_dict(), "input_loc": torch.zeros(64)})
    errors = []
    for f in (layer, plain):
        with torch.no_grad():
            got = f(x.float())
            want = f.double()(x)
        assert got.dtype == torch.float32
        errors.append(float((got.double() - want).abs().max()))
        f.float()
    # measured 1.2e-6 centred and 1.8e-5 not, for outputs of size sqrt(2 / 256) = 0.09
    assert errors[0] < 5e-6
    assert errors[0] < errors[1] / 3


# ---------------------------------------------------------------- the lengthscale


def test_estimate_lengthscale_sets_the_mean_distance_and_the_mean() -> None:
    torch.manual_seed(0)
    x = torch.randn(300, 4, dtype=torch.float64) * 3 + 7
    layer = _layer(D=4, R=8, ell=None)
    assert not bool(layer.lengthscale_initialised)
    assert layer.estimate_lengthscale_(x) is layer
    assert bool(layer.lengthscale_initialised)
    torch.testing.assert_close(layer.lengthscale.detach(), torch.pdist(x).mean(), rtol=1e-6, atol=0)
    torch.testing.assert_close(layer.input_loc, x.mean(0), rtol=1e-6, atol=0)
    assert layer(x[:5]).shape == (5, 8)


def test_estimate_lengthscale_subsamples_many_rows_reproducibly() -> None:
    torch.manual_seed(0)
    x = torch.randn(5000, 3, dtype=torch.float64)
    first, second = _layer(D=3, ell=None), _layer(D=3, ell=None)
    first.estimate_lengthscale_(x, generator=torch.Generator().manual_seed(3))
    second.estimate_lengthscale_(x, generator=torch.Generator().manual_seed(3))
    assert first.lengthscale.item() == second.lengthscale.item()
    # 1000 of the rows: the mean distance of all rows within a few percent
    exact = float(torch.pdist(x[:2000]).mean())
    assert abs(first.lengthscale.item() / exact - 1) < 0.05
    torch.testing.assert_close(first.input_loc, x.mean(0), rtol=1e-6, atol=1e-12)


def test_estimate_lengthscale_replaces_a_passed_value() -> None:
    layer = _layer(D=1, R=4, ell=9.0)
    layer.estimate_lengthscale_(torch.tensor([[0.0], [3.0], [6.0]], dtype=torch.float64))
    assert layer.lengthscale.item() == pytest.approx(4.0, rel=1e-6)


@pytest.mark.parametrize(
    ("features", "match"),
    [
        (torch.zeros(5), r"expects features of shape \[N, in_features\] = \[N, 3\], got \[5\]"),
        (torch.zeros(5, 2), r"got \[5, 2\]"),
        (torch.zeros(2, 5, 3), r"got \[2, 5, 3\]"),
        ([[0.0, 1.0, 2.0]], "got list"),
        (torch.zeros(1, 3), "needs at least 2 rows to measure a distance, got 1"),
        (torch.tensor([[0.0, 1.0, float("nan")], [0.0, 0.0, 0.0]]), "not finite"),
        (torch.ones(4, 3), "all equal"),
    ],
)
def test_estimate_lengthscale_errors(features: object, match: str) -> None:
    layer = _layer(D=3, ell=None)
    with pytest.raises(ValueError, match=match):
        layer.estimate_lengthscale_(features)
    assert not bool(layer.lengthscale_initialised)


def test_forward_needs_a_lengthscale() -> None:
    layer = RFF(in_features=3, out_features=8)
    with pytest.raises(ValueError, match=r"has no lengthscale yet; call estimate_lengthscale_"):
        layer(torch.zeros(2, 3))
    assert RFF(in_features=3, out_features=8, lengthscale=2).lengthscale.item() == pytest.approx(2)


def test_state_dict_loads_into_a_fresh_layer() -> None:
    torch.manual_seed(0)
    x = torch.randn(50, 3) + 4
    layer = RFF(in_features=3, out_features=8).estimate_lengthscale_(x)
    assert sorted(layer.state_dict()) == [
        "frequencies",
        "input_loc",
        "lengthscale_initialised",
        "lengthscale_rho",
    ]
    fresh = RFF(in_features=3, out_features=8)
    fresh.load_state_dict(layer.state_dict())
    torch.testing.assert_close(fresh(x), layer(x), rtol=0, atol=0)
    # a state without a lengthscale leaves the layer without one
    fresh.load_state_dict(RFF(in_features=3, out_features=8).state_dict())
    with pytest.raises(ValueError, match="has no lengthscale yet"):
        fresh(x)


def test_only_the_lengthscale_is_trained() -> None:
    layer = _layer(D=3, R=8, ell=1.5)
    assert [name for name, _ in layer.named_parameters()] == ["lengthscale_rho"]
    x = torch.randn(6, 3, dtype=torch.float64, requires_grad=True)
    layer(x).pow(3).sum().backward()
    assert layer.lengthscale_rho.grad is not None and layer.lengthscale_rho.grad.abs() > 0
    assert x.grad is not None and bool((x.grad.abs() > 0).all())
    layer.lengthscale_rho.requires_grad_(False)
    assert not layer(x.detach()).requires_grad


def test_gradient_of_the_lengthscale_matches_finite_differences() -> None:
    layer = _layer(D=2, R=6, ell=0.9)
    x = torch.randn(5, 2, dtype=torch.float64)
    weights = torch.randn(6, dtype=torch.float64)

    def value(rho: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            layer.lengthscale_rho.copy_(rho)
        return (layer(x) @ weights).sum()

    rho = layer.lengthscale_rho.detach().clone()
    value(rho).backward()
    step = 1e-6
    numeric = (value(rho + step) - value(rho - step)) / (2 * step)
    torch.testing.assert_close(layer.lengthscale_rho.grad, numeric.detach(), rtol=1e-6, atol=0)


def test_reset_parameters_redraws_the_frequencies_only() -> None:
    torch.manual_seed(0)
    layer = RFF(in_features=20, out_features=1000, lengthscale=0.3)
    old = layer.frequencies.clone()
    layer.reset_parameters()
    assert not torch.equal(layer.frequencies, old)
    assert layer.lengthscale.item() == pytest.approx(0.3, rel=1e-6)
    # 10000 standard normal draws: the standard error of the mean is 0.01, of the std 0.7 %
    assert abs(float(layer.frequencies.mean())) < 0.04
    assert abs(float(layer.frequencies.std()) - 1) < 0.03


@pytest.mark.parametrize("kernel", KERNELS)
@pytest.mark.parametrize(("D", "R"), [(5, 22), (5, 6), (1, 8)])
def test_frequencies_are_orthogonal_within_each_block(kernel: str, D: int, R: int) -> None:
    layer = _layer(D=D, R=R, kernel=kernel)
    w = layer.frequencies
    assert w.shape == (R // 2, D)
    assert bool(torch.isfinite(w).all()) and bool((w.norm(dim=1) > 0).all())
    for start in range(0, R // 2, D):
        block = torch.nn.functional.normalize(w[start : start + D], dim=1)
        eye = torch.eye(len(block), dtype=torch.float64)
        torch.testing.assert_close(block @ block.T, eye, rtol=0, atol=1e-6)  # float32 buffer


def test_matern_frequency_lengths_follow_their_student_t() -> None:
    # |w|² / D is F(D, 2 nu)-distributed; its mean is 2 nu / (2 nu - 2) = 5/3 for nu = 5/2.
    # 10000 rows: its standard deviation is 1.9, so the mean errs by 0.02.
    layer = _layer(D=4, R=20000, kernel="matern52")
    mean = float(layer.frequencies.pow(2).sum(1).mean() / 4)
    assert abs(mean - 5 / 3) < 0.1
    # the RBF draw has |w|² / D of mean 1
    assert abs(float(_layer(D=4, R=20000).frequencies.pow(2).sum(1).mean() / 4) - 1) < 0.05


# ---------------------------------------------------------------- dtypes and modes


def test_output_dtype_is_at_least_float32() -> None:
    layer = RFF(in_features=3, out_features=8, lengthscale=1.0)
    assert layer(torch.zeros(2, 3)).dtype == torch.float32
    assert layer(torch.zeros(2, 3, dtype=torch.float16)).dtype == torch.float32
    assert layer(torch.zeros(2, 3, dtype=torch.float64)).dtype == torch.float64
    assert layer.double()(torch.zeros(2, 3)).dtype == torch.float64


def test_phase_stays_float32_under_autocast() -> None:
    torch.manual_seed(0)
    layer = RFF(in_features=2, out_features=8, lengthscale=0.01)  # phases near 100
    x = torch.randn(16, 2)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        got = layer(x)
    assert got.dtype == torch.float32
    torch.testing.assert_close(got, layer(x))


def test_training_mode_does_not_change_the_output() -> None:
    layer = RFF(in_features=3, out_features=8, lengthscale=1.0)
    x = torch.randn(4, 3)
    torch.testing.assert_close(layer.train()(x), layer.eval()(x), rtol=0, atol=0)


def test_compiles_with_fullgraph() -> None:
    torch._dynamo.reset()
    torch.manual_seed(0)
    layer = RFF(in_features=4, out_features=16, lengthscale=1.0)
    x = torch.randn(8, 4)
    compiled = torch.compile(layer, fullgraph=True, backend="eager")
    torch.testing.assert_close(compiled(x), layer(x))


def test_repr_shows_the_sizes_and_the_lengthscale() -> None:
    assert repr(RFF(in_features=3, out_features=8, lengthscale=0.5)) == (
        "RandomFourierFeatures(in_features=3, out_features=8, lengthscale=0.5)"
    )
    assert "lengthscale=None" in repr(RFF(in_features=3, out_features=8))
    assert repr(RFF(in_features=3, out_features=8, kernel="matern32", lengthscale=0.5)) == (
        "RandomFourierFeatures(in_features=3, out_features=8, kernel='matern32', lengthscale=0.5)"
    )


# ---------------------------------------------------------------- errors


def test_constructor_is_keyword_only() -> None:
    with pytest.raises(TypeError):
        RFF(3, 8)  # type: ignore[misc]


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"in_features": 0, "out_features": 8}, "needs an int in_features >= 1, got 0"),
        ({"in_features": 2.0, "out_features": 8}, "needs an int in_features >= 1, got 2.0"),
        ({"in_features": True, "out_features": 8}, "needs an int in_features >= 1, got True"),
        (
            {"in_features": 3, "out_features": 7},
            "needs an even int out_features >= 2, a cosine and a sine per frequency, got 7; "
            "pass out_features=8",
        ),
        ({"in_features": 3, "out_features": 0}, "needs an even int out_features >= 2"),
        ({"in_features": 3, "out_features": 8.0}, "got 8.0"),
        ({"in_features": 3, "out_features": 8, "lengthscale": 0.0}, "finite lengthscale > 0"),
        ({"in_features": 3, "out_features": 8, "lengthscale": -1.0}, "got -1.0"),
        ({"in_features": 3, "out_features": 8, "lengthscale": math.inf}, "got inf"),
        ({"in_features": 3, "out_features": 8, "lengthscale": math.nan}, "got nan"),
        ({"in_features": 3, "out_features": 8, "lengthscale": True}, "got True"),
        ({"in_features": 3, "out_features": 8, "lengthscale": "auto"}, "got 'auto'"),
        (
            {"in_features": 3, "out_features": 8, "kernel": "matern"},
            'takes kernel="rbf" \\(smooth functions\\), "matern52" \\(twice differentiable\\) '
            "or \"matern32\" \\(once differentiable, kinks\\), got 'matern'",
        ),
        ({"in_features": 3, "out_features": 8, "kernel": None}, "got None"),
    ],
)
def test_constructor_errors(kwargs: dict[str, object], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        RFF(**kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("x", "match"),
    [
        (
            torch.zeros(4, 2),
            r"expects x of shape \[B..., in_features\] = \[B..., 3\], got \[4, 2\]; build the "
            "layer with in_features=2",
        ),
        (torch.tensor(1.0), r"got \[\]; pass a tensor whose last dim is the features"),
        ([1.0, 2.0, 3.0], "got list"),
    ],
)
def test_forward_errors(x: object, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        RFF(in_features=3, out_features=8, lengthscale=1.0)(x)


# ---------------------------------------------------------------- with a last-layer head


def _first_loss_warnings(prior_scale: float | None) -> list[str]:
    torch.manual_seed(0)
    x, y = torch.randn(64, 3), torch.randn(64, 1)
    features = RFF(in_features=3, out_features=256).estimate_lengthscale_(x)
    head = kleros.layers.VariationalRegressionNormal(
        in_features=256, event_shape=1, prior_scale=prior_scale
    )
    model = nn.Sequential(features, head)
    loss_fn = kleros.losses.ELBOLoss(head, model, num_train=64)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        loss = loss_fn(model(x), y)
    assert bool(torch.isfinite(loss))
    loss.backward()
    assert features.lengthscale_rho.grad is not None
    return [str(w.message) for w in caught]


def test_a_last_layer_head_needs_prior_scale_one() -> None:
    assert _first_loss_warnings(1.0) == []
    (message,) = _first_loss_warnings(None)
    assert "gives a prior predictive spread of 0.0625" in message  # 1 / sqrt(256)
    assert "Pass prior_scale≈1" in message


def test_prior_of_the_head_is_the_kernel_amplitude() -> None:
    # At the prior (L~ = I, no bias) the epistemic variance is prior_scale² ||phi||² = 1.
    torch.manual_seed(0)
    features = RFF(in_features=3, out_features=64, lengthscale=1.0)
    head = kleros.layers.VariationalRegressionNormal(
        in_features=64, event_shape=1, prior_scale=1.0, bias=False, init_scale=1.0
    )
    with torch.no_grad():
        params = head(features(5 * torch.randn(10, 3)))
    torch.testing.assert_close(
        head.epistemic_stddev(params), torch.ones(10, 1), rtol=1e-4, atol=1e-5
    )
