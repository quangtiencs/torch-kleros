"""Formulas of the last-layer heads against closed forms and references (design 0002, §6).

test_contract.py runs the SPEC rules on them through cases.py; this file checks what is
specific to a Bayesian last layer: the bound, the KL, the posterior optimum, the predictive
approximations, the feature density, the warnings and the errors.
"""

import math
import warnings

import numpy as np
import pytest
import torch
import torch.nn as nn
from scipy import stats
from torch.utils._python_dispatch import TorchDispatchMode

import kleros
from kleros import constraints

Normal = kleros.layers.VariationalRegressionNormal
StudentT = kleros.layers.VariationalRegressionStudentT
Disc = kleros.layers.VariationalDiscriminativeClassificationCategorical
Gen = kleros.layers.VariationalGenerativeClassificationCategorical

F64 = torch.float64


def _set_factor(head, factors: torch.Tensor) -> None:
    """Write whitened factors L~ ([count, n, n], lower triangular) into a dense head."""
    c = constraints.get("lower_cholesky")
    n = factors.shape[-1]
    raw = torch.stack([c.flatten(c.inverse(f, 1e-6), (n, n)) for f in factors])
    with torch.no_grad():
        head.scale_tril_raw.copy_(raw)


def _set_noise(head, sigma: torch.Tensor) -> None:
    with torch.no_grad():
        head.noise_rho.copy_(torch.log(torch.expm1(sigma - head.min_positive)))


def _evidence(phi: torch.Tensor, y: torch.Tensor, sigma: float, s: torch.Tensor) -> torch.Tensor:
    n = len(phi)
    cov = sigma**2 * torch.eye(n, dtype=F64) + (phi * s) @ (phi * s).T
    return torch.distributions.MultivariateNormal(torch.zeros(n, dtype=F64), cov).log_prob(y)


def _exact_posterior(phi, y, sigma, s):
    precision = phi.T @ phi / sigma**2 + torch.diag(1 / s**2)
    cov = torch.linalg.inv(precision)
    return cov @ phi.T @ y / sigma**2, cov


# ---------------------------------------------------------------- regression: the bound


@pytest.mark.parametrize("bias", [False, True])
def test_bound_equals_the_evidence_at_the_exact_posterior(bias: bool) -> None:
    """Per-output covariances, distinct noise levels: the A1/A2 bugs of vbll fail this."""
    torch.manual_seed(0)
    D, N, E = 5, 40, 2
    head = Normal(in_features=D, event_shape=E, shared_covariance=False, bias=bias).double()
    phi = torch.randn(N, D, dtype=F64)
    y = torch.randn(N, E, dtype=F64)
    sigma = torch.tensor([0.3, 1.7], dtype=F64)
    s = head._prior_scales(F64, phi.device)
    feats = torch.cat([phi, torch.ones(N, 1, dtype=F64)], -1) if bias else phi
    _set_noise(head, sigma)
    factors, evidence = [], 0.0
    with torch.no_grad():
        for j in range(E):
            m, cov = _exact_posterior(feats, y[:, j], sigma[j], s)
            head.weight_loc[j] = m[:D]
            if bias:
                head.bias_loc[j] = m[D]
            factors.append(torch.linalg.cholesky(cov) / s[:, None])  # whitened: D_s^-1 L
            evidence = evidence + _evidence(feats, y[:, j], float(sigma[j]), s)
    _set_factor(head, torch.stack(factors))
    bound = -(head.train_nll(head(phi), y).sum() + head.kl())
    np.testing.assert_allclose(float(bound.detach()), float(evidence), rtol=1e-8)
    bound.backward()
    for name, param in head.named_parameters():
        if name != "noise_rho":  # the noise is a point estimate, not at its optimum here
            assert float(param.grad.abs().max()) < 1e-6, name  # gradients reach ~1e3


def test_shared_covariance_is_exact_for_equal_noise() -> None:
    torch.manual_seed(1)
    D, N, E = 4, 30, 3
    head = Normal(in_features=D, event_shape=E, bias=False).double()
    phi, y = torch.randn(N, D, dtype=F64), torch.randn(N, E, dtype=F64)
    sigma = 0.6
    s = head._prior_scales(F64, phi.device)
    _set_noise(head, torch.full((E,), sigma, dtype=F64))
    evidence = 0.0
    with torch.no_grad():
        for j in range(E):
            m, cov = _exact_posterior(phi, y[:, j], sigma, s)
            head.weight_loc[j] = m
            evidence = evidence + _evidence(phi, y[:, j], sigma, s)
    _set_factor(head, (torch.linalg.cholesky(cov) / s[:, None])[None])  # c_j = 1
    bound = -(head.train_nll(head(phi), y).sum() + head.kl())
    np.testing.assert_allclose(float(bound.detach()), float(evidence), rtol=1e-8)


def test_train_nll_is_the_expected_log_likelihood() -> None:
    """Closed form against Monte Carlo over q(w), with a tolerance from the sample size."""
    torch.manual_seed(2)
    head = Normal(in_features=3, event_shape=2, target_loc=1.0, target_scale=3.0).double()
    with torch.no_grad():
        head.scale_tril_raw.normal_()
        head.cov_log_scale.normal_()
    phi, y = torch.randn(4, 3, dtype=F64), torch.randn(4, 2, dtype=F64) * 3 + 1
    p = head(phi)
    s = head._prior_scales(F64, phi.device)
    L = head._factor().double()[0]
    c = head._scales().double()
    n = 200_000
    feats = torch.cat([phi, torch.ones(4, 1, dtype=F64)], -1)
    draws = []
    for j in range(2):
        mean = torch.cat([head.weight_loc[j], head.bias_loc[j : j + 1]]).double().detach()
        w = mean + (torch.randn(n, 4, dtype=F64) @ (c[j].sqrt() * s[:, None] * L).T.detach())
        loc = 1.0 + 3.0 * (w @ feats.T)  # [n, 4] in original units
        noise = p["noise_scale"][0, j].detach()
        draws.append(-torch.distributions.Normal(loc, noise).log_prob(y[:, j]))
    mc = torch.stack(draws, -1)  # [n, 4, 2]
    tol = 6 * mc.std(0) / math.sqrt(n)
    assert torch.all((mc.mean(0) - head.train_nll(p, y).detach()).abs() <= tol)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"shared_covariance": False},
        {},
        {"covariance": "diagonal"},
        {"bias": False, "prior_scale": 0.7, "bias_prior_scale": 2.0},
    ],
)
def test_weight_kl_matches_torch(kwargs) -> None:
    torch.manual_seed(3)
    head = Normal(in_features=3, event_shape=2, **kwargs).double()
    with torch.no_grad():
        head.scale_tril_raw.normal_()
        if head.cov_log_scale is not None:
            head.cov_log_scale.normal_()
    s = head._prior_scales(F64, torch.device("cpu"))
    factor = head._factor().double()
    c = head._scales().double()
    total = 0.0
    for j in range(2):
        mean = head.weight_loc[j].double()
        if head.bias_loc is not None:
            mean = torch.cat([mean, head.bias_loc[j : j + 1].double()])
        f = factor[0 if head._layer_shared else j]
        L = torch.diag(f) if f.ndim == 1 else f
        scale = (c[j] if head._layer_shared else 1.0).sqrt() if head._layer_shared else 1.0
        q = torch.distributions.MultivariateNormal(mean, scale_tril=scale * s[:, None] * L)
        prior = torch.distributions.MultivariateNormal(
            torch.zeros_like(mean), scale_tril=torch.diag(s)
        )
        total = total + torch.distributions.kl_divergence(q, prior)
    np.testing.assert_allclose(float(head.kl()), float(total), rtol=1e-6)
    np.testing.assert_allclose(float(head._scales().log().sum()), 0.0, atol=1e-12)


def test_kl_is_accurate_in_float32_near_the_prior() -> None:
    torch.manual_seed(4)
    head = Normal(in_features=2047, init_scale=1.0)
    with torch.no_grad():
        head.weight_loc.mul_(1e-3)
        head.scale_tril_raw.add_(1e-4 * torch.randn_like(head.scale_tril_raw))
    ref = head.double().kl()
    got = head.float().kl()
    np.testing.assert_allclose(float(got), float(ref), rtol=1e-6)


def test_no_intermediate_as_large_as_a_broadcast_covariance() -> None:
    """Design D3: one matmul against the side-by-side factors, never [B, C, D', D']."""

    class Largest(TorchDispatchMode):
        def __init__(self) -> None:
            super().__init__()
            self.numel = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            for t in out if isinstance(out, tuple | list) else (out,):
                if isinstance(t, torch.Tensor):
                    self.numel = max(self.numel, t.numel())
            return out

    B, E, D = 64, 8, 32
    head = Normal(in_features=D, event_shape=E, shared_covariance=False)
    phi, y = torch.randn(B, D), torch.randn(B, E)
    with Largest() as mode:
        loss = head.train_nll(head(phi), y).sum() + head.kl()
        loss.backward()
    expected = max(E * (D + 1) ** 2, B * E * (D + 1))  # the factors, or u @ factors
    assert mode.numel <= expected < B * E * (D + 1) ** 2 // 16, mode.numel


def test_minibatch_training_reaches_the_exact_posterior() -> None:
    """P5: Adam on the bound with fixed features gives the exact epistemic std within 2 %."""
    torch.manual_seed(5)
    D, N = 6, 2000
    phi = torch.randn(N, D)
    y = phi @ torch.randn(D) + 0.3 * torch.randn(N)
    head = Normal(in_features=D, target_loc=float(y.mean()), target_scale=float(y.std()))
    loss_fn = kleros.losses.ELBOLoss(head, head, num_train=N)
    opt = torch.optim.Adam(head.parameters(), lr=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 3000)
    g = torch.Generator().manual_seed(0)
    for _ in range(3000):
        idx = torch.randint(0, N, (256,), generator=g)
        loss = loss_fn(head(phi[idx]), y[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    with torch.no_grad():
        sigma = float(head._noise())
        ys = (y.double() - float(y.mean())) / float(y.std())
        feats = torch.cat([phi.double(), torch.ones(N, 1, dtype=F64)], -1)
        _, cov = _exact_posterior(feats, ys, sigma, head._prior_scales(F64, phi.device))
        test = torch.cat([torch.randn(500, D, dtype=F64), torch.ones(500, 1, dtype=F64)], -1)
        exact = ((test @ cov) * test).sum(-1).sqrt() * float(y.std())
        got = head(test[:, :D].float())["epistemic_scale"].double()
    assert float(((got - exact).abs() / exact).median()) < 0.02


# ---------------------------------------------------------------- regression: Student-t


def test_student_t_shape_bound_and_kl() -> None:
    torch.manual_seed(6)
    kwargs = {"in_features": 3, "event_shape": 2, "noise_prior_concentration": 2.0}
    head = StudentT(num_train=50, kl_weight=2.0, noise_prior_rate=0.5, **kwargs).double()
    alpha = 2.0 + 50 / (2 * 2.0)
    assert head.df == 2 * alpha
    torch.manual_seed(6)
    normal = Normal(
        **{k: v for k, v in kwargs.items() if k != "noise_prior_concentration"}
    ).double()
    normal.load_state_dict(head.state_dict())
    phi, y = torch.randn(5, 3, dtype=F64), torch.randn(5, 2, dtype=F64)
    const = -0.5 * (float(torch.digamma(torch.tensor(alpha, dtype=F64))) - math.log(alpha))
    np.testing.assert_allclose(
        head.train_nll(head(phi), y).detach(),
        normal.train_nll(normal(phi), y).detach() + const,
        rtol=1e-12,
    )
    sigma = head._noise().double()
    gamma = torch.distributions.Gamma(torch.tensor(alpha, dtype=F64), alpha * sigma**2)
    prior = torch.distributions.Gamma(torch.tensor(2.0, dtype=F64), torch.tensor(0.5, dtype=F64))
    expected = normal.kl() + torch.distributions.kl_divergence(gamma, prior).sum()
    np.testing.assert_allclose(float(head.kl()), float(expected), rtol=1e-6)


def test_student_t_predictive_is_close_to_the_exact_mixture() -> None:
    """E3: the Student-t approximation of the scale mixture, within 0.01 nats near the data."""
    torch.manual_seed(7)
    head = StudentT(in_features=4, num_train=20).double()
    with torch.no_grad():
        head.scale_tril_raw.add_(1.0)  # epistemic and noise scales of the same order
    phi = torch.randn(200, 4, dtype=F64)
    p = head(phi)
    y = p["loc"] + torch.randn(200, dtype=F64)
    alpha, sigma, e = head.df / 2, p["noise_scale"].detach(), p["epistemic_scale"].detach()
    u = (np.arange(4000) + 0.5) / 4000
    tau = stats.gamma.ppf(u, alpha, scale=1 / (alpha * sigma.numpy()[:, None] ** 2))
    var = e.numpy()[:, None] ** 2 + 1 / tau
    logp = stats.norm.logpdf(
        y.detach().numpy()[:, None], p["loc"].detach().numpy()[:, None], np.sqrt(var)
    )
    exact = np.logaddexp.reduce(logp, axis=1) - math.log(4000)
    assert np.abs(head.log_prob(p, y).detach().numpy() - exact).mean() < 0.01


def test_student_t_checks_the_elbo_setting() -> None:
    head = StudentT(in_features=3, num_train=10)
    kleros.losses.ELBOLoss(head, head, num_train=10)
    with pytest.raises(ValueError, match="num_train=10 and kl_weight=1.*pass the same values"):
        kleros.losses.ELBOLoss(head, head, num_train=11)
    with pytest.raises(ValueError, match="pass the same values"):
        kleros.losses.ELBOLoss(head, head, num_train=10, kl_weight=0.5)


# ---------------------------------------------------------------- discriminative classification


def test_discriminative_optimum_depends_on_the_features_only() -> None:
    """The bound is stationary in L~ at (I + D_s Phi^T Phi D_s / K)^-1 (design 0002, §3)."""
    torch.manual_seed(8)
    D, N, K = 4, 30, 3
    head = Disc(in_features=D, num_categories=K).double()
    phi = torch.randn(N, D, dtype=F64)
    y = torch.randint(0, K, (N,))
    s = torch.cat([torch.full((D,), head._layer_prior_scale, dtype=F64), torch.ones(1, dtype=F64)])
    feats = torch.cat([phi, torch.ones(N, 1, dtype=F64)], -1) * s
    target = torch.linalg.inv(torch.eye(D + 1, dtype=F64) + feats.T @ feats / K)
    _set_factor(head, torch.linalg.cholesky(target)[None])
    loss = head.train_nll(head(phi), y).sum() + head.kl()
    (grad,) = torch.autograd.grad(loss, head.scale_tril_raw)
    assert float(grad.abs().max()) < 1e-8


def test_mean_field_probs() -> None:
    torch.manual_seed(9)
    head = Disc(in_features=3, num_categories=2)
    logits = torch.randn(50, 2, dtype=F64) * 3
    scale = torch.rand(50, dtype=F64) * 2
    p = {"logits": logits, "epistemic_scale": scale}
    # K = 2: the probit approximation of the logit difference, whose variance is 2 v.
    probit = torch.sigmoid(
        (logits[:, 1] - logits[:, 0]) / torch.sqrt(1 + math.pi / 8 * 2 * scale**2)
    )
    np.testing.assert_allclose(head.probs(p)[:, 1], probit, rtol=1e-12)
    head = Disc(in_features=3, num_categories=10)
    p = {
        "logits": torch.randn(20, 10, dtype=F64) * 3,
        "epistemic_scale": torch.full((20,), 0.3, dtype=F64),
    }
    z = p["logits"] + 0.3 * torch.randn(200_000, 20, 10, dtype=F64)
    mc = torch.softmax(z, -1).mean(0)
    kl = (mc * (mc.log() - torch.log(head.probs(p)))).sum(-1)
    assert float(kl.mean()) < 1e-3  # P4: 2e-4 at v = 0.1


def test_discriminative_noise_draws_the_exact_predictive() -> None:
    """Served draws sample the logits first, so their frequencies match E[softmax(z)]."""
    torch.manual_seed(10)
    head = Disc(in_features=3, num_categories=3)
    p = {
        "logits": torch.tensor([[2.0, 0.0, -1.0]], dtype=F64),
        "epistemic_scale": torch.tensor([3.0], dtype=F64),
    }
    n = 100_000
    draws = head.transform_noise(
        p, head.base_noise(p, (n,), generator=torch.Generator().manual_seed(0))
    )
    freq = torch.stack([(draws == k).double().mean(0) for k in range(3)], -1)
    exact = torch.softmax(p["logits"] + 3.0 * torch.randn(400_000, 1, 3, dtype=F64), -1).mean(0)
    assert torch.all((freq - exact).abs() <= 6 * torch.sqrt(exact * (1 - exact) / n) + 2e-3)
    assert float((head.probs(p) - exact).abs().max()) > 0.01  # the mean field differs here


# ---------------------------------------------------------------- generative classification


def test_generative_logits_are_gaussian_marginals() -> None:
    torch.manual_seed(11)
    head = Gen(in_features=3, num_categories=4, class_probs=[0.1, 0.2, 0.3, 0.4]).double()
    with torch.no_grad():
        head.class_scale_raw.normal_()
        head.noise_rho.normal_()
    phi = torch.randn(6, 3, dtype=F64)
    p = head(phi)
    sig2 = (torch.nn.functional.softplus(head.noise_rho) + 1e-6) ** 2
    S = (torch.nn.functional.softplus(head.class_scale_raw) + 1e-6) ** 2
    ref = (
        torch.distributions.Normal(head.class_loc, (sig2 + S).sqrt()).log_prob(phi[:, None]).sum(-1)
    )
    ref = ref + torch.log(torch.tensor([0.1, 0.2, 0.3, 0.4], dtype=F64))
    np.testing.assert_allclose(p["logits"].detach(), ref.detach(), rtol=1e-6)


def test_generative_bound() -> None:
    torch.manual_seed(12)
    head = Gen(in_features=3, num_categories=3).double()
    phi, y = torch.randn(5, 3, dtype=F64), torch.tensor([0, 1, 2, 0, 1])
    with torch.no_grad():
        head.class_scale_raw.fill_(-30.0)  # S -> 0: the bound is exact
    p = head(phi)
    sig = torch.nn.functional.softplus(head.noise_rho) + 1e-6
    plug_in = torch.distributions.Normal(head.class_loc, sig).log_prob(phi[:, None]).sum(
        -1
    ) - math.log(3)
    ce = -torch.log_softmax(plug_in, -1).gather(1, y[:, None])[:, 0]
    np.testing.assert_allclose(head.train_nll(p, y).detach(), ce.detach(), rtol=1e-8)
    with torch.no_grad():
        head.class_scale_raw.fill_(0.5)
    p = head(phi)
    S = torch.nn.functional.softplus(head.class_scale_raw) ** 2
    mu = head.class_loc + S.sqrt() * torch.randn(100_000, 3, 3, dtype=F64)  # q(mu) draws
    logits = torch.distributions.Normal(mu[:, None], sig).log_prob(phi[None, :, None]).sum(-1)
    mc = -torch.log_softmax(logits, -1).gather(2, y[None, :, None].expand(100_000, 5, 1))[..., 0]
    tol = 6 * mc.std(0) / math.sqrt(100_000)
    assert torch.all(head.train_nll(p, y).detach() >= mc.mean(0).detach() - tol)  # a bound


def test_generative_logits_ignore_a_common_feature_offset() -> None:
    """P6a: the direct form keeps float32 logits within 1e-3 nats under a shift of 100."""
    torch.manual_seed(13)
    head = Gen(in_features=64, num_categories=5)
    phi = torch.randn(32, 64)
    before = head(phi)["logits"]
    with torch.no_grad():
        head.class_loc.add_(100.0)
    after = head(phi + 100.0)["logits"]
    assert float((after - before).abs().max()) < 1e-3


def test_feature_density_is_the_maximum_likelihood_mixture() -> None:
    torch.manual_seed(14)
    K, D = 3, 4
    head = Gen(in_features=D, num_categories=K, class_probs=[0.2, 0.3, 0.5])
    phi = torch.randn(300, D) + torch.arange(300)[:, None] % K * 3.0
    y = torch.arange(300) % K
    head.estimate_feature_density_([(phi[:100], y[:100]), (phi[100:], y[100:])])
    single = Gen(in_features=D, num_categories=K, class_probs=[0.2, 0.3, 0.5])
    single.estimate_feature_density_([(phi, y)])
    np.testing.assert_allclose(head.density_inv_tril, single.density_inv_tril, rtol=1e-5, atol=1e-6)
    x = phi.double()
    covs = [torch.cov((x[y == k]).T, correction=0) for k in range(K)]
    jitter = 1e-4 * float(torch.stack([c.diagonal() for c in covs]).mean())
    test = torch.randn(10, D) * 3
    ref = np.logaddexp.reduce(
        [
            math.log(w)
            + stats.multivariate_normal(x[y == k].mean(0), covs[k] + jitter * torch.eye(D)).logpdf(
                test
            )
            for k, w in enumerate((0.2, 0.3, 0.5))
        ],
        axis=0,
    )
    head.eval()
    np.testing.assert_allclose(head.feature_log_density(head(test)), ref, rtol=1e-4)
    assert torch.isnan(head.train()(test)["feature_log_density"]).all()


def test_feature_density_state_and_errors() -> None:
    head = Gen(in_features=2, num_categories=2)
    assert head.supported_summaries() == ("probs", "mode", "entropy")
    with pytest.raises(ValueError, match="estimate_feature_density_"):
        head.feature_log_density(head(torch.zeros(1, 2)))
    with pytest.raises(ValueError, match="no sample of classes"):
        head.estimate_feature_density_([(torch.zeros(3, 2), torch.zeros(3))])
    with pytest.raises(ValueError, match="class indices"):
        head.estimate_feature_density_([(torch.zeros(3, 2), torch.tensor([0, 1, 2]))])
    with pytest.raises(ValueError, match="features of shape"):
        head.estimate_feature_density_([(torch.zeros(3, 5), torch.zeros(3))])
    phi = torch.tensor([[0.0, 0.0], [1.0, 0.5], [4.0, 4.0], [5.0, 3.0]])
    head.estimate_feature_density_([(phi, torch.tensor([0, 0, 1, 1]))])
    assert "feature_log_density" in head.supported_summaries()
    fresh = Gen(in_features=2, num_categories=2)
    fresh.load_state_dict(head.state_dict())
    torch.testing.assert_close(fresh.eval()(phi), head.eval()(phi))
    with pytest.raises(ValueError, match="class_probs"):
        Gen(in_features=2, num_categories=2, class_probs=[0.5, 0.6])


@pytest.mark.onnx
def test_feature_density_onnx_round_trip(tmp_path) -> None:
    import onnxruntime as ort

    torch.manual_seed(15)
    head = Gen(in_features=6, num_categories=3)
    backbone = nn.Sequential(nn.Linear(4, 6), nn.SiLU())
    x = torch.randn(60, 4)
    with torch.no_grad():
        head.estimate_feature_density_([(backbone(x), torch.arange(60) % 3)])
    model = nn.Sequential(backbone, head)
    path = tmp_path / "density.onnx"
    kleros.serving.export_onnx(model, x[:8], path, summaries=("probs", "feature_log_density"))
    sess = ort.InferenceSession(str(path))
    xt = torch.cat([torch.randn(11, 4), torch.full((2, 4), 30.0)])
    out = dict(
        zip([o.name for o in sess.get_outputs()], sess.run(None, {"x": xt.numpy()}), strict=True)
    )
    with torch.no_grad():
        p = model.eval()(xt)
    np.testing.assert_allclose(
        out["feature_log_density"], head.feature_log_density(p), rtol=1e-4, atol=1e-3
    )
    np.testing.assert_allclose(out["probs"], head.probs(p), rtol=1e-4, atol=1e-6)


# ---------------------------------------------------------------- training, sampling and errors


@pytest.mark.parametrize(
    "head",
    [
        Normal(in_features=3),
        StudentT(in_features=3, num_train=5),
        Disc(in_features=3, num_categories=2),
        Gen(in_features=3, num_categories=2),
    ],
    ids=lambda h: type(h).__name__,
)
def test_bayesian_module_integration(head) -> None:
    assert isinstance(head, kleros.layers.BayesianModule)
    with pytest.raises(TypeError, match="ELBOLoss"):
        kleros.losses.NLLLoss(head)
    model = nn.Sequential(nn.Linear(2, 3), head)
    x = torch.randn(4, 2)
    assert not head.train().sampling
    with kleros.infer.mc_sample(model):
        torch.testing.assert_close(model(x), model(x), equal_nan=True)
    with pytest.raises(ValueError, match="only last-layer heads"):
        kleros.infer.mc_predict(model, x, num_samples=2)
    bayesian = nn.Sequential(kleros.layers.BayesianLinear(in_features=2, out_features=3), head)
    out = kleros.infer.mc_predict(bayesian, x, num_samples=3)
    assert all(v.shape[0] == 3 for v in out.values())
    assert float(kleros.infer.kl_divergence(model)) == float(head.kl())


@pytest.mark.parametrize(
    ("make", "match"),
    [
        (lambda: Normal(in_features=0), "in_features >= 1"),
        (lambda: Normal(in_features=3, covariance="full"), "covariance='dense' or 'diagonal'"),
        (lambda: Normal(in_features=3, prior_scale=0.0), "prior_scale > 0"),
        (lambda: Normal(in_features=3, bias_prior_scale=-1.0), "bias_prior_scale > 0"),
        (lambda: Normal(in_features=3, init_scale=2.0), "0 < init_scale <= 1"),
        (lambda: StudentT(in_features=3, num_train=0), "num_train >= 1"),
        (lambda: StudentT(in_features=3, num_train=5, kl_weight=0.0), "kl_weight > 0"),
        (lambda: Disc(in_features=3, num_categories=1), "num_categories >= 2"),
        (lambda: Gen(in_features=3, num_categories=2, prior_scale=float("inf")), "prior_scale > 0"),
    ],
)
def test_constructor_errors(make, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        make()


# ---------------------------------------------------------------- warnings (design D10)


def _first_loss_warnings(head, features: torch.Tensor, y: torch.Tensor) -> list[str]:
    loss_fn = kleros.losses.ELBOLoss(head, head, num_train=1000)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        loss_fn(head(features), y)
    return [str(w.message) for w in caught]


def test_w1_prior_spread() -> None:
    torch.manual_seed(16)
    head = Normal(in_features=128)
    assert not _first_loss_warnings(head, torch.randn(64, 128), torch.randn(64))
    messages = _first_loss_warnings(
        Normal(in_features=128), 0.01 * torch.randn(64, 128), torch.randn(64)
    )
    assert any("prior_scale≈" in m for m in messages), messages
    messages = _first_loss_warnings(
        Disc(in_features=16, num_categories=3),
        100 * torch.randn(64, 16),
        torch.randint(0, 3, (64,)),
    )
    assert any("prior predictive spread" in m for m in messages), messages


def test_w4_class_imbalance() -> None:
    torch.manual_seed(17)
    head = Disc(in_features=8, num_categories=3)
    balanced = torch.arange(60) % 3
    assert not any(
        "rare classes" in m for m in _first_loss_warnings(head, torch.randn(60, 8), balanced)
    )
    skewed = torch.cat([torch.zeros(57), torch.ones(2), torch.full((1,), 2.0)]).long()
    head = Disc(in_features=8, num_categories=3)
    assert any("rare classes" in m for m in _first_loss_warnings(head, torch.randn(60, 8), skewed))


@pytest.mark.onnx
def test_w2_w3_export_warnings(tmp_path) -> None:
    head = Disc(in_features=8, num_categories=100)
    with torch.no_grad():
        head.scale_tril_raw.add_(5.0)  # logit variance well above 1
    model = nn.Sequential(nn.Linear(4, 8), head)
    with pytest.warns(UserWarning, match="mean-field probs are approximate"):
        kleros.serving.export_onnx(model, torch.randn(4, 4), tmp_path / "a.onnx")
    with pytest.warns(UserWarning, match="in_features=8 < 64"):
        kleros.serving.export_onnx(
            model, torch.randn(4, 4), tmp_path / "b.onnx", summaries=("epistemic_stddev",)
        )
