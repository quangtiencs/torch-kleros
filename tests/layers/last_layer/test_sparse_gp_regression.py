"""SparseGPRegressionNormal against the unwhitened SVGP, the exact GP and its own contract.

test_contract.py runs the SPEC rules on it through cases.py; this file checks the formulas
of design 0006: the predictive, the bound, the KL, the score, the initialisation, the
numerics, the export constants and the warnings.
"""

import copy
import math
import warnings

import numpy as np
import pytest
import torch
import torch.nn as nn

import kleros
from kleros import constraints

GP = kleros.layers.SparseGPRegressionNormal
F64 = torch.float64
KERNELS = ["rbf", "matern32", "matern52"]


def _kernel(
    a: torch.Tensor, b: torch.Tensor, ell: float, s0: float, kernel: str = "rbf"
) -> torch.Tensor:
    """The kernel: the RBF, or the general Matérn formula with scipy's Bessel function."""
    r = torch.cdist(a, b) / ell
    if kernel == "rbf":
        return s0 * torch.exp(-0.5 * r**2)
    from scipy.special import gamma, kv

    nu = {"matern32": 1.5, "matern52": 2.5}[kernel]
    t = (math.sqrt(2 * nu) * r.clamp(min=1e-12)).numpy()  # the formula is 0 * inf at 0
    value = torch.as_tensor(2 ** (1 - nu) / gamma(nu) * t**nu * kv(nu, t), dtype=r.dtype)
    return s0 * torch.where(r == 0, torch.ones_like(r), value)


def _set(head, *, z=None, ell=None, s0=None, loc=None, tril=None, noise=None, constant=None):
    """Write a state into a float64 head; every argument is optional."""
    c = constraints.get("lower_cholesky")
    with torch.no_grad():
        if z is not None:
            head.inducing_points.copy_(z)
        if ell is not None:
            head.lengthscale_rho.fill_(math.log(math.expm1(ell - 1e-6)))
        if s0 is not None:
            head.outputscale_rho.fill_(math.log(math.expm1(s0 - 1e-6)))
        if loc is not None:
            head.inducing_loc.copy_(loc)
        if tril is not None:
            n = tril.shape[-1]
            head.scale_tril_raw.copy_(c.flatten(c.inverse(tril, 1e-6), (n, n))[None])
        if noise is not None:
            head.noise_rho.copy_(torch.log(torch.expm1(noise - head.min_positive)))
        if constant is not None:
            head.constant.copy_(constant)


def _random_head(D=3, M=6, E=2, seed=0, kernel="rbf"):
    torch.manual_seed(seed)
    head = GP(in_features=D, event_shape=E, num_inducing=M, kernel=kernel).double()
    tril = torch.tril(0.3 * torch.randn(M, M, dtype=F64), -1) + torch.diag(
        0.5 + torch.rand(M, dtype=F64)
    )
    _set(
        head,
        z=torch.randn(M, D, dtype=F64),
        ell=1.3,
        s0=0.8,
        loc=torch.randn(E, M, dtype=F64),
        tril=tril,
        noise=torch.tensor([0.4, 1.5], dtype=F64)[:E],
        constant=torch.tensor([0.2, -0.7], dtype=F64)[:E],
    )
    return head, tril


@pytest.mark.parametrize("kernel", KERNELS)
def test_predictive_matches_the_unwhitened_svgp(kernel: str) -> None:
    head, tril = _random_head(kernel=kernel)
    x = torch.randn(20, 3, dtype=F64)
    z = head.inducing_points.detach()
    kzz = _kernel(z, z, 1.3, 0.8, kernel) + 1e-6 * 0.8 * torch.eye(6, dtype=F64)
    chol = torch.linalg.cholesky(kzz)
    kxz = _kernel(x, z, 1.3, 0.8, kernel)
    # u = L v, q(u) = N(L m, L S L^T): the textbook SVGP predictive.
    u_mean = chol @ head.inducing_loc.detach().T  # [M, E]
    u_cov = chol @ tril @ tril.T @ chol.T
    solve = torch.linalg.solve(kzz, kxz.T)  # K_ZZ^-1 k(Z, x), [M, N]
    mean = torch.tensor([0.2, -0.7], dtype=F64) + solve.T @ u_mean
    var = 0.8 - (kxz * solve.T).sum(-1) + (solve * (u_cov @ solve)).sum(0)
    with torch.no_grad():
        p = head(x)
    torch.testing.assert_close(p["loc"], mean, rtol=1e-6, atol=1e-9)
    torch.testing.assert_close(p["epistemic_scale"], var.sqrt()[:, None].expand(-1, 2))
    torch.testing.assert_close(p["ood_score"], (var / 0.8).clamp(0, 1), rtol=1e-6, atol=1e-9)
    torch.testing.assert_close(p["noise_scale"][0], torch.tensor([0.4, 1.5], dtype=F64))


def test_kl_matches_torch() -> None:
    head, tril = _random_head()
    q = torch.distributions.MultivariateNormal(head.inducing_loc.detach(), scale_tril=tril)
    prior = torch.distributions.MultivariateNormal(
        torch.zeros(6, dtype=F64), torch.eye(6, dtype=F64)
    )
    expected = torch.distributions.kl_divergence(q, prior).sum()
    torch.testing.assert_close(head.kl().detach(), expected, rtol=1e-6, atol=0)
    fresh = GP(in_features=3, num_inducing=6)
    assert float(fresh.kl().detach()) == pytest.approx(0.0, abs=1e-5)  # starts at the prior


def test_bound_equals_the_evidence_when_the_inducing_points_are_the_inputs() -> None:
    """With Z = X the variational family holds the exact GP posterior (Titsias, 2009)."""
    torch.manual_seed(1)
    N, D, ell, s0, sigma, c = 12, 2, 0.9, 1.4, 0.3, 0.5
    head = GP(in_features=D, num_inducing=N, event_shape=1).double()
    x = torch.randn(N, D, dtype=F64)
    y = torch.randn(N, 1, dtype=F64)
    kxx = _kernel(x, x, ell, s0)
    chol = torch.linalg.cholesky(kxx + 1e-6 * s0 * torch.eye(N, dtype=F64))
    # Whitened: y = c + L^-1 K L^-T ... = c + A v + noise, with A = K L^-T.
    design = kxx @ torch.linalg.inv(chol).T
    precision = design.T @ design / sigma**2 + torch.eye(N, dtype=F64)
    cov = torch.linalg.inv(precision)
    m = cov @ design.T @ (y[:, 0] - c) / sigma**2
    _set(head, z=x, ell=ell, s0=s0, loc=m[None], tril=torch.linalg.cholesky(cov))
    _set(head, noise=torch.tensor([sigma], dtype=F64), constant=torch.tensor([c], dtype=F64))
    bound = -(head.train_nll(head(x), y).sum() + head.kl())
    evidence = torch.distributions.MultivariateNormal(
        torch.full((N,), c, dtype=F64), kxx + sigma**2 * torch.eye(N, dtype=F64)
    ).log_prob(y[:, 0])
    np.testing.assert_allclose(float(bound.detach()), float(evidence), rtol=1e-5)


def test_ood_score_is_low_at_the_data_and_one_far_away() -> None:
    torch.manual_seed(2)
    head = GP(in_features=2, num_inducing=20, event_shape=1)
    x = torch.randn(400, 2)
    y = torch.sin(2 * x[:, :1]) + 0.1 * torch.randn(400, 1)
    head.estimate_target_stats_(y).init_inducing_(x)
    loss_fn = kleros.losses.ELBOLoss(head, head, num_train=400)
    optimizer = torch.optim.Adam(head.parameters(), lr=0.03)
    for _ in range(300):
        optimizer.zero_grad()
        loss_fn(head(x), y).backward()
        optimizer.step()
    with torch.no_grad():
        near = head.ood_score(head(x[:100]))
        far = head.ood_score(head(10 + torch.randn(100, 2)))
    assert float(near.median()) < 0.05
    torch.testing.assert_close(far, torch.ones(100))


def test_training_and_eval_mode_agree() -> None:
    head, _ = _random_head()
    x = torch.randn(5, 3, dtype=F64)
    p_train = head.train()(x)
    p_eval = head.eval()(x)
    with kleros.infer.mc_sample(head):
        p_mc = head(x)
    for name in p_train:  # ood_rank is NaN without a reference
        torch.testing.assert_close(p_train[name], p_eval[name], rtol=0, atol=0, equal_nan=True)
        torch.testing.assert_close(p_mc[name], p_eval[name], rtol=0, atol=0, equal_nan=True)
    assert not head.sampling


def test_init_inducing_draws_rows_and_sets_the_lengthscale() -> None:
    head = GP(in_features=3, num_inducing=5)
    features = torch.randn(40, 3)
    with torch.no_grad():
        head.inducing_loc.fill_(1.0)
    assert head.init_inducing_(features, generator=torch.Generator().manual_seed(0)) is head
    rows = {tuple(r.tolist()) for r in features}
    assert all(tuple(z.tolist()) in rows for z in head.inducing_points.detach())
    assert len({tuple(z.tolist()) for z in head.inducing_points.detach()}) == 5
    expected = torch.pdist(features.double()).mean()
    assert float(head._lengthscale()) == pytest.approx(float(expected), rel=1e-5)
    assert float(head.inducing_loc.abs().max()) == 0.0  # the posterior restarts at the prior
    assert float(head.kl()) == pytest.approx(0.0, abs=1e-5)
    again = GP(in_features=3, num_inducing=5)
    again.init_inducing_(features, generator=torch.Generator().manual_seed(0))
    assert torch.equal(again.inducing_points, head.inducing_points)


@pytest.mark.parametrize(
    ("features", "match"),
    [
        (torch.randn(3, 3), r"num_inducing=5 rows without replacement, got 3 rows"),
        (torch.randn(10, 4), r"\[N, 3\], got \(10, 4\)"),
        (torch.ones(10, 3), "all equal"),
        (torch.full((10, 3), float("nan")), "not finite"),
    ],
)
def test_init_inducing_errors(features: torch.Tensor, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        GP(in_features=3, num_inducing=5).init_inducing_(features)


def test_constructor_errors() -> None:
    with pytest.raises(TypeError):
        GP(4)  # type: ignore[misc]
    for value in (0, 2.0, True):
        with pytest.raises(ValueError, match="num_inducing >= 1"):
            GP(in_features=4, num_inducing=value)  # type: ignore[arg-type]
    assert "num_inducing=7" in repr(GP(in_features=4, num_inducing=7))
    assert "num_inducing" not in repr(GP(in_features=4))
    for value in ("matern", "Matern32", None, 1.5):
        with pytest.raises(ValueError, match=f'takes kernel="rbf".*got {value!r}'):
            GP(in_features=4, kernel=value)  # type: ignore[arg-type]
    assert "kernel='matern52'" in repr(GP(in_features=4, kernel="matern52"))
    assert "kernel" not in repr(GP(in_features=4))
    assert GP(in_features=4, kernel="matern32")._constructor_kwargs()["kernel"] == "matern32"


@pytest.mark.parametrize("kernel", KERNELS)
def test_correlation_matches_the_bessel_formula_with_a_finite_slope_at_zero(kernel: str) -> None:
    from kleros.layers.last_layer._gp import correlation

    r = torch.tensor([0.0, 1e-8, 0.3, 1.0, 2.5, 7.0], dtype=F64)
    zero = torch.zeros(1, 1, dtype=F64)
    want = _kernel(r[:, None], zero, 1.0, 1.0, kernel)[:, 0]
    torch.testing.assert_close(correlation(r**2, kernel), want, rtol=1e-6, atol=0)
    # d2 from direct differences, not through the clamp of the expanded form: the slope
    # in x is 0 at x = z, not 0 * inf
    x = torch.zeros(2, 3, dtype=F64, requires_grad=True)
    correlation((x - zero).pow(2).sum(-1), kernel).sum().backward()
    assert x.grad is not None and bool((x.grad == 0).all())


@pytest.mark.parametrize("kernel", KERNELS)
def test_gradients_are_exact_where_a_feature_is_an_inducing_point(kernel: str) -> None:
    """D2: the Matérn kernels need sqrt(d2), whose slope is infinite at d2 = 0.

    init_inducing_ puts the inducing points on training rows, and the diagonal of K_ZZ
    has d2 = 0: the gradients there must be finite and exact.
    """
    head, _ = _random_head(kernel=kernel)
    # Integer points with an integer mean: the expanded distances are exact, so d2 is
    # exactly 0 where a feature is an inducing point (random points may round to 1e-16).
    z = torch.tensor([[0, 0, 0], [2, 0, 0], [0, 2, 0], [0, 0, 2], [2, 2, 2], [-4, -4, -4]])
    _set(head, z=z.to(F64))
    x = torch.cat([z[:2].to(F64), torch.randn(3, 3, dtype=F64)])
    x.requires_grad_(True)
    assert torch.autograd.gradcheck(lambda v: head(v)["loc"], (x,))
    assert torch.autograd.gradcheck(lambda v: head(v)["epistemic_scale"], (x,))
    # the weights, through K_ZZ and its zero diagonal distances
    p = head(x.detach())
    (p["loc"].sum() + p["epistemic_scale"].sum()).backward()
    for name, value in head.named_parameters():
        assert value.grad is None or bool(torch.isfinite(value.grad).all()), name


@pytest.mark.parametrize("kernel", KERNELS)
def test_float32_with_a_common_offset_matches_float64(kernel: str) -> None:
    """D4: the expanded distances are centred on the inducing points.

    Both precisions get the same float32-rounded inputs and weights, so that only the
    computation differs (rounding 1000 + x to float32 alone moves it by 6e-5).
    """
    head, _ = _random_head(kernel=kernel)
    with torch.no_grad():
        head.inducing_points.add_(1000.0)
    head32 = head.float()
    head64 = copy.deepcopy(head32).double()
    x = (1000.0 + torch.randn(50, 3)).float()
    with torch.no_grad():
        p32, p64 = head32(x), head64(x.double())
    for name in ("loc", "epistemic_scale", "ood_score"):
        torch.testing.assert_close(p32[name].double(), p64[name], rtol=1e-4, atol=1e-5)


def test_export_constants_are_scoped() -> None:
    head, _ = _random_head()
    x = torch.randn(4, 3, dtype=F64)
    with torch.no_grad():
        before = head(x)
        with head._export_constants():
            assert head._frozen_inverse is not None
            inside = head(x)
            head.inducing_points.add_(1.0)  # ignored by the frozen inverse
        assert head._frozen_inverse is None
        after = head(x)
    torch.testing.assert_close(inside["loc"], before["loc"])
    assert not torch.allclose(after["loc"], before["loc"])


def test_warnings_without_initialisation(tmp_path) -> None:
    head = GP(in_features=3, num_inducing=4, event_shape=1)
    loss_fn = kleros.losses.ELBOLoss(head, head, num_train=10)
    with pytest.warns(UserWarning, match=r"call head.init_inducing_\(features\)"):
        loss_fn(head(torch.randn(6, 3)), torch.randn(6, 1))
    head.init_inducing_(torch.randn(20, 3))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        kleros.losses.ELBOLoss(head, head, num_train=10)(head(torch.randn(6, 3)), torch.randn(6, 1))
    pytest.importorskip("onnxscript")
    with torch.no_grad():
        head.lengthscale_rho.fill_(100.0)
    with pytest.warns(UserWarning, match="exceeds the largest distance between inducing"):
        kleros.serving.export_pt2(nn.Sequential(head), torch.randn(4, 3), tmp_path / "m.pt2")


def _mid_rank(score: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    above = (score[:, None] > ref).double().mean(-1)
    return 0.5 * (above + (score[:, None] >= ref).double().mean(-1))


def test_ood_rank_is_the_mid_rank_among_validation_scores() -> None:
    head, _ = _random_head()
    _set(head, tril=0.3 * torch.eye(6, dtype=F64))  # S < I: validation scores below 1
    val = torch.randn(4000, 3, dtype=F64)
    with pytest.raises(ValueError, match=r"estimate_ood_reference_\(backbone\(x_val\)\)"):
        head.ood_rank(head(val[:2]))
    assert "ood_rank" not in head.supported_summaries()
    assert bool(head(val[:2])["ood_rank"].isnan().all())
    assert head.estimate_ood_reference_([val[:1000], val[1000:]]) is head
    with torch.no_grad():
        scores = head.ood_score(head(val))
    expected = torch.quantile(scores, torch.linspace(0, 1, 1001, dtype=F64))
    torch.testing.assert_close(head.ood_reference.double(), expected, rtol=1e-6, atol=1e-7)
    x = torch.cat([torch.randn(50, 3, dtype=F64), 30 + torch.randn(5, 3, dtype=F64)])
    with torch.no_grad():
        p = head(x)
    rank = head.ood_rank(p)
    torch.testing.assert_close(rank, _mid_rank(p["ood_score"], head.ood_reference.double()))
    torch.testing.assert_close(rank[50:], torch.ones(5, dtype=F64))  # above every one
    order = torch.argsort(p["ood_score"][:50])
    assert bool((rank[:50][order].diff() >= 0).all())  # monotone in ood_score
    median = head.ood_reference[500].double()
    assert float(_mid_rank(median[None], head.ood_reference.double())) == pytest.approx(0.5)
    assert "ood_rank" in head.supported_summaries()
    fresh = GP(in_features=3, num_inducing=6, event_shape=2).double()
    fresh.load_state_dict(head.state_dict())
    assert torch.equal(fresh.ood_reference, head.ood_reference)


@pytest.mark.parametrize(
    ("batches", "match"),
    [
        (torch.randn(10, 4), r"\[B\.\.\., 3\], got \(10, 4\)"),
        ([], "got no features"),
        (torch.full((4, 3), float("nan")), "not finite"),
    ],
)
def test_estimate_ood_reference_errors(batches, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        GP(in_features=3, num_inducing=4).estimate_ood_reference_(batches)


@pytest.mark.onnx
@pytest.mark.parametrize("kernel", KERNELS)
def test_onnx_round_trip_of_a_trained_model(tmp_path, kernel: str) -> None:
    ort = pytest.importorskip("onnxruntime")
    torch.manual_seed(3)
    x = torch.randn(300, 3)
    y = x[:, :1].sin() + 0.1 * torch.randn(300, 1)
    backbone = nn.Sequential(
        kleros.layers.SpectralLinear(in_features=3, out_features=16, coeff=0.95), nn.ReLU()
    )
    head = GP(in_features=16, event_shape=1, num_inducing=20, kernel=kernel)
    head = head.estimate_target_stats_(y)
    with torch.no_grad():
        head.init_inducing_(backbone(x))
    model = nn.Sequential(backbone, head)
    loss_fn = kleros.losses.ELBOLoss(head, model, num_train=300)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    for _ in range(100):
        optimizer.zero_grad()
        loss_fn(model(x), y).backward()
        optimizer.step()
    with torch.no_grad():
        head.estimate_ood_reference_(backbone(torch.randn(300, 3)))
    path = tmp_path / "m.onnx"
    summaries = ("mean", "stddev", "epistemic_stddev", "ood_score", "ood_rank")
    kleros.serving.export_onnx(model.eval(), x[:4], path, summaries=summaries)
    x_new = torch.cat([torch.randn(5, 3), 1e3 * torch.randn(2, 3)])
    got = ort.InferenceSession(str(path)).run(None, {"x": x_new.numpy()})
    with torch.no_grad():
        p = model(x_new)
    for name, value in zip(summaries, got, strict=False):
        want = getattr(head, name)(p).numpy()
        # A score within rounding of a reference quantile may flip one comparison: a step
        # of 1/1001 in the rank.
        atol = 1.5 / 1001 if name == "ood_rank" else 1e-5 * float(head.target_scale)
        np.testing.assert_allclose(value, want, rtol=1e-4, atol=atol)
