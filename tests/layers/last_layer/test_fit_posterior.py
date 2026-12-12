"""``fit_posterior_`` of the regression last layers (designs 0016, 0020): the optimum."""

import math

import numpy as np
import pytest
import torch

import kleros

Normal = kleros.layers.VariationalRegressionNormal
StudentT = kleros.layers.VariationalRegressionStudentT
GP = kleros.layers.SparseGPRegressionNormal
F64 = torch.float64
VLL_POSTERIOR = ("weight_loc", "bias_loc", "scale_tril_raw", "cov_log_scale")
GP_POSTERIOR = ("inducing_loc", "constant", "scale_tril_raw")


def _set_noise(head, sigma) -> None:
    sigma = torch.as_tensor(sigma, dtype=F64)
    with torch.no_grad():
        head.noise_rho.copy_(torch.log(torch.expm1(sigma - head.min_positive)))


def _bound_grads(head, x, y, kl_weight=1.0, mask=None):
    """Gradients of the bound summed over the rows, ``num_train = len(x)``."""
    loss_fn = kleros.losses.ELBOLoss(head, head, num_train=len(x), kl_weight=kl_weight)
    head.zero_grad()
    (loss_fn(head(x), y, mask=mask) * len(x)).backward()
    return {k: float(p.grad.abs().max()) for k, p in head.named_parameters() if p.grad is not None}


def _regression_data(N=300, D=5, E=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    phi = torch.randn(N, D, generator=g, dtype=F64)
    w = torch.randn(D, E, generator=g, dtype=F64)
    noise = torch.tensor([0.2, 1.0, 3.0][:E], dtype=F64)
    return phi, phi @ w + noise * torch.randn(N, E, generator=g, dtype=F64)


def _gp_head(J, kernel, x):
    head = GP(in_features=x.shape[1], event_shape=J, num_inducing=15, kernel=kernel)
    head.init_inducing_(x.float(), generator=torch.Generator().manual_seed(0))
    return head.double()


# ---------------------------------------------------------------- the optimum


@pytest.mark.parametrize("covariance", ["dense", "diagonal"])
@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("kl_weight", [1.0, 0.1])
def test_regression_bound_is_stationary(covariance, shared, bias, kl_weight) -> None:
    """Distinct noise levels: the shared covariance is the optimum within its family."""
    phi, y = _regression_data()
    head = Normal(
        in_features=5,
        event_shape=3,
        covariance=covariance,
        shared_covariance=shared,
        bias=bias,
        target_loc=0.5,
        target_scale=2.0,
    ).double()
    _set_noise(head, [0.1, 0.5, 1.5])
    head.fit_posterior_([(phi[:100], y[:100]), (phi[100:], y[100:])], kl_weight=kl_weight)
    grads = _bound_grads(head, phi, y, kl_weight)
    for name in VLL_POSTERIOR:
        if name in grads:
            assert grads[name] < 1e-6, (name, grads)  # the gradients reach ~1e3 elsewhere


def test_regression_matches_the_exact_posterior() -> None:
    phi, y = _regression_data(E=1)
    y = y[:, 0]
    head = Normal(in_features=5, target_loc=1.0, target_scale=3.0).double()
    sigma = 0.4
    _set_noise(head, [sigma])
    head.fit_posterior_([(phi, y)])
    s = head._prior_scales(F64, phi.device)
    feats = torch.cat([phi, torch.ones(len(phi), 1, dtype=F64)], -1)
    ys = (y - 1.0) / 3.0
    precision = feats.T @ feats / sigma**2 + torch.diag(1 / s**2)
    cov = torch.linalg.inv(precision)
    mean = cov @ feats.T @ ys / sigma**2
    np.testing.assert_allclose(head.weight_loc.detach()[0], mean[:5], rtol=1e-8)
    np.testing.assert_allclose(head.bias_loc.detach(), mean[5:], rtol=1e-8)
    with torch.no_grad():
        epi = head(phi[:20])["epistemic_scale"] / 3.0
    exact = ((feats[:20] @ cov) * feats[:20]).sum(-1).sqrt()
    np.testing.assert_allclose(epi, exact, rtol=1e-6)


def test_sparse_gp_bound_is_stationary() -> None:
    g = torch.Generator().manual_seed(1)
    x = torch.rand(300, 2, generator=g, dtype=F64) * 4 - 2
    y = torch.stack([torch.sin(2 * x[:, 0]), x[:, 1] ** 2], -1)
    y = y + 0.1 * torch.randn(300, 2, generator=g, dtype=F64)
    for kernel in ("rbf", "matern52"):
        for J in (1, 2):
            head = _gp_head(J, kernel, x)
            _set_noise(head, [0.1, 0.3][:J])
            target = y[:, :J]
            head.fit_posterior_([(x, target)], kl_weight=0.5)
            grads = _bound_grads(head, x, target, kl_weight=0.5)
            for name in GP_POSTERIOR:
                assert grads[name] < 1e-6, (kernel, J, name, grads)


def test_noise_refit_is_a_stationary_point_of_the_noise_too() -> None:
    phi, y = _regression_data()
    head = Normal(in_features=5, event_shape=3, shared_covariance=False).double()
    head.fit_posterior_([(phi, y)], fit_noise=True)
    grads = _bound_grads(head, phi, y)
    assert grads["noise_rho"] < 1e-5
    np.testing.assert_allclose(head._noise().detach(), [0.2, 1.0, 3.0], rtol=0.15)
    x = torch.rand(400, 1, dtype=F64) * 4 - 2
    t = torch.sin(2 * x[:, 0]) + 0.1 * torch.randn(400, dtype=F64)
    gp = GP(in_features=1, num_inducing=20)
    gp.init_inducing_(x.float())
    gp = gp.double().fit_posterior_([(x, t)], fit_noise=True)
    grads = _bound_grads(gp, x, t)
    assert max(grads[k] for k in (*GP_POSTERIOR, "noise_rho")) < 1e-5


@pytest.mark.parametrize("covariance", ["dense", "diagonal"])
@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("kl_weight", [1.0, 0.1])
def test_student_t_bound_is_stationary_in_the_weights_and_the_noise(
    covariance, shared, kl_weight
) -> None:
    """Design 0020: variational EM, the Gamma prior of the noise precision included."""
    phi, y = _regression_data(E=2)
    head = StudentT(
        in_features=5,
        num_train=len(phi),
        kl_weight=kl_weight,
        event_shape=2,
        covariance=covariance,
        shared_covariance=shared,
        target_loc=0.5,
        target_scale=2.0,
    ).double()
    head.fit_posterior_([(phi[:100], y[:100]), (phi[100:], y[100:])], fit_noise=True)
    grads = _bound_grads(head, phi, y, kl_weight)
    for name in (*VLL_POSTERIOR, "noise_rho"):
        if name in grads:
            assert grads[name] < 1e-5, (name, grads)


def test_student_t_weights_are_those_of_the_normal_head() -> None:
    """For a fixed noise, the two bounds differ by a constant in the weights."""
    phi, y = _regression_data(E=2)
    t = StudentT(in_features=5, num_train=len(phi), kl_weight=0.5, event_shape=2).double()
    n = Normal(in_features=5, event_shape=2).double()
    _set_noise(t, [0.3, 2.0])
    _set_noise(n, [0.3, 2.0])
    t.fit_posterior_([(phi, y)])
    n.fit_posterior_([(phi, y)], num_train=len(phi), kl_weight=0.5)
    for name in VLL_POSTERIOR:
        np.testing.assert_allclose(
            getattr(t, name).detach(), getattr(n, name).detach(), rtol=1e-10, atol=1e-12
        )


def test_student_t_noise_with_few_rows_follows_the_prior() -> None:
    """sigma^2 = (R + 2 beta b0) / (n + 2 beta a0): the prior counts as 2 a0 rows."""
    phi, y = _regression_data(N=12, E=1)
    y = y[:, 0]
    rate = 50.0
    head = StudentT(
        in_features=5, num_train=12, noise_prior_concentration=6.0, noise_prior_rate=rate
    ).double()
    head.fit_posterior_([(phi, y)], fit_noise=True)
    sigma2 = float(head._noise().detach()[0]) ** 2
    assert sigma2 > rate / (6.0 + 6.0)  # at least the prior's part, 2 b0 / (n + 2 a0)
    assert _bound_grads(head, phi, y)["noise_rho"] < 1e-5


# ---------------------------------------------------------------- batches


def test_masks_per_element_and_per_sample() -> None:
    phi, y = _regression_data()
    observed = torch.rand(y.shape, generator=torch.Generator().manual_seed(2)) > 0.3
    y_nan = torch.where(observed, y, torch.full_like(y, math.nan))
    head = Normal(in_features=5, event_shape=3).double()
    head.fit_posterior_([(phi, y_nan, observed)])
    grads = _bound_grads(head, phi, y_nan, mask=observed)
    assert max(grads[k] for k in VLL_POSTERIOR) < 1e-6
    rows = observed[:, 0]
    a = Normal(in_features=5, event_shape=3).double().fit_posterior_([(phi, y, rows)])
    b = Normal(in_features=5, event_shape=3).double().fit_posterior_([(phi[rows], y[rows])])
    for p, q in zip(a.parameters(), b.parameters(), strict=True):
        np.testing.assert_allclose(p.detach(), q.detach(), rtol=1e-9, atol=1e-12)


def test_batch_dims_chunks_and_num_train() -> None:
    phi, y = _regression_data(N=240, E=1)
    y = y[:, 0]
    one = Normal(in_features=5).double().fit_posterior_([(phi, y)])
    gen = (pair for pair in [(phi[:100], y[:100]), (phi[100:], y[100:])])
    chunks = Normal(in_features=5).double().fit_posterior_(gen)
    grid = (
        Normal(in_features=5).double().fit_posterior_([(phi.reshape(4, 60, 5), y.reshape(4, 60))])
    )
    twice = Normal(in_features=5).double().fit_posterior_([(phi.repeat(2, 1), y.repeat(2))])
    scaled = Normal(in_features=5).double().fit_posterior_([(phi, y)], num_train=480)
    for other in (chunks, grid):
        for p, q in zip(one.parameters(), other.parameters(), strict=True):
            np.testing.assert_allclose(p.detach(), q.detach(), rtol=1e-9, atol=1e-12)
    for p, q in zip(twice.parameters(), scaled.parameters(), strict=True):
        np.testing.assert_allclose(p.detach(), q.detach(), rtol=1e-9, atol=1e-12)


def test_changes_only_the_posterior_and_keeps_the_state_dict_layout() -> None:
    phi, y = _regression_data(E=2)
    head = Normal(in_features=5, event_shape=2)
    _set_noise(head, [0.3, 2.0])  # distinct noise levels, so that the c_j differ
    before = {k: v.clone() for k, v in head.state_dict().items()}
    assert head.fit_posterior_([(phi.float(), y.float())]) is head
    after = head.state_dict()
    assert {k: (v.shape, v.dtype) for k, v in before.items()} == {
        k: (v.shape, v.dtype) for k, v in after.items()
    }
    unchanged = [k for k in before if torch.equal(before[k], after[k])]
    assert set(before) - set(unchanged) == set(VLL_POSTERIOR)
    x = torch.randn(200, 3)
    gp = GP(in_features=3, num_inducing=10)
    gp.init_inducing_(x)
    before = {k: v.clone() for k, v in gp.state_dict().items()}
    gp.fit_posterior_([(x, x.sum(-1))])
    changed = {k for k, v in gp.state_dict().items() if not torch.equal(before[k], v)}
    assert changed == set(GP_POSTERIOR)


def test_float32_head_matches_float64() -> None:
    phi, y = _regression_data(E=2)
    h64 = Normal(in_features=5, event_shape=2).double().fit_posterior_([(phi, y)])
    h32 = Normal(in_features=5, event_shape=2).fit_posterior_([(phi.float(), y.float())])
    with torch.no_grad():
        p64, p32 = h64(phi), h32(phi.float())
    for name in ("loc", "epistemic_scale"):
        np.testing.assert_allclose(p32[name], p64[name].float(), rtol=1e-4, atol=1e-5)


def test_nearly_collinear_features() -> None:
    """D4: an inverse of the precision is not positive definite here; the factor is."""
    g = torch.Generator().manual_seed(3)
    phi = torch.relu(torch.randn(20_000, 16, generator=g, dtype=F64) + 3)
    phi[:, :4] = 0.0
    phi[:, 4:8] = phi[:, 8:12] * (1 + 1e-7)
    y = phi[:, 8:12].sum(-1) * 0.1 + 0.3 * torch.randn(20_000, generator=g, dtype=F64)
    head = Normal(in_features=16).double()
    _set_noise(head, [0.3 / float(y.std())])
    head.fit_posterior_([(phi, y)], kl_weight=1e-3)
    with torch.no_grad():
        p = head(phi[:100])
    assert bool(torch.isfinite(p["epistemic_scale"]).all())
    np.testing.assert_allclose(p["loc"], (phi[:100, 8:12].sum(-1) * 0.1), atol=0.05)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs MPS")
def test_mps_head() -> None:
    phi, y = _regression_data(E=1)
    head = Normal(in_features=5).to("mps")
    head.fit_posterior_([(phi.float().to("mps"), y[:, 0].float().to("mps"))])
    ref = Normal(in_features=5).double().fit_posterior_([(phi, y[:, 0])])
    np.testing.assert_allclose(
        head.weight_loc.detach().cpu(), ref.weight_loc.detach().float(), rtol=1e-4, atol=1e-5
    )


# ---------------------------------------------------------------- errors


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"kl_weight": 0.0}, "finite kl_weight > 0"),
        ({"kl_weight": math.inf}, "finite kl_weight > 0"),
        ({"kl_weight": True}, "finite kl_weight > 0"),
        ({"num_train": 0}, "num_train=None"),
        ({"num_train": 10.0}, "num_train=None"),
        ({"num_train": True}, "num_train=None"),
        ({"fit_noise": 1}, "fit_noise=True or False"),
    ],
)
def test_argument_errors(kwargs, match) -> None:
    head = Normal(in_features=2)
    with pytest.raises(ValueError, match=match):
        head.fit_posterior_([(torch.randn(4, 2), torch.randn(4))], **kwargs)


def test_student_t_argument_errors() -> None:
    head = StudentT(in_features=2, num_train=4)
    with pytest.raises(ValueError, match="fit_noise=True or False"):
        head.fit_posterior_([(torch.randn(4, 2), torch.randn(4))], fit_noise=1)
    with pytest.raises(TypeError, match="num_train"):
        head.fit_posterior_([(torch.randn(4, 2), torch.randn(4))], num_train=4)


def test_batch_errors() -> None:
    head = Normal(in_features=2)
    x, y = torch.randn(4, 2), torch.randn(4)
    with pytest.raises(ValueError, match=r"batches of \(features, y\) or \(features, y, mask\)"):
        head.fit_posterior_((x, y))  # a single pair, not a list of pairs
    with pytest.raises(ValueError, match="per-row statistics and weights are not supported"):
        head.fit_posterior_([(x, y, torch.ones(4, dtype=torch.bool), torch.ones(4))])
    with pytest.raises(ValueError, match=r"features of shape \[B\.\.\., 2\]"):
        head.fit_posterior_([(torch.randn(4, 3), y)])
    with pytest.raises(ValueError, match=r"y of shape \[B\.\.\., \*event_shape\]"):
        head.fit_posterior_([(x, torch.randn(4, 1))])
    with pytest.raises(ValueError, match="observed targets that are NaN"):
        head.fit_posterior_([(x, torch.tensor([0.0, math.nan, 1.0, 2.0]))])
    with pytest.raises(TypeError, match="mask must be a bool tensor"):
        head.fit_posterior_([(x, y, torch.ones(4))])
    with pytest.raises(ValueError, match="got no rows"):
        head.fit_posterior_([])
    gp = GP(in_features=2, event_shape=2, num_inducing=3)
    gp.init_inducing_(torch.randn(10, 2))
    mask = torch.tensor([[True, False]] * 4)
    with pytest.raises(ValueError, match=r"no observed target for outputs \[1\]"):
        gp.fit_posterior_([(x, torch.randn(4, 2), mask)])


def test_posterior_narrower_than_the_head_can_store() -> None:
    g = torch.Generator().manual_seed(4)
    phi = 1e4 * torch.randn(2000, 2, generator=g, dtype=F64)
    head = Normal(in_features=2).double()
    _set_noise(head, [1e-4])
    with pytest.raises(ValueError, match="narrower than the head can store"):
        head.fit_posterior_([(phi, phi.sum(-1))])
