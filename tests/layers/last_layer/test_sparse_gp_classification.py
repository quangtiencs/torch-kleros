"""SparseGPClassificationCategorical: training objectives, predictive, scores, density, export.

test_contract.py runs the SPEC rules on it through cases.py, and
test_sparse_gp_regression.py checks the GP core it shares with the regression head; this
file checks the formulas specific to classification in design 0006: the Jensen and delta
objectives against Monte Carlo, the mean-field predictive and its entropy, the feature
density, the warnings and the export.
"""

import math
import warnings

import numpy as np
import pytest
import torch
import torch.nn as nn

import kleros
from kleros import constraints

GP = kleros.layers.SparseGPClassificationCategorical
F64 = torch.float64


def _random_head(D=3, M=6, K=4, seed=0, **kwargs):
    torch.manual_seed(seed)
    head = GP(in_features=D, num_categories=K, num_inducing=M, **kwargs).double()
    tril = torch.tril(0.3 * torch.randn(M, M, dtype=F64), -1) + torch.diag(
        0.5 + torch.rand(M, dtype=F64)
    )
    c = constraints.get("lower_cholesky")
    with torch.no_grad():
        head.inducing_points.copy_(torch.randn(M, D, dtype=F64))
        head.lengthscale_rho.fill_(math.log(math.expm1(1.3 - 1e-6)))
        head.outputscale_rho.fill_(math.log(math.expm1(0.8 - 1e-6)))
        head.inducing_loc.copy_(torch.randn(K, M, dtype=F64))
        head.constant.copy_(torch.randn(K, dtype=F64))
        head.scale_tril_raw.copy_(c.flatten(c.inverse(tril, 1e-6), (M, M))[None])
    head.inducing_initialised.fill_(True)
    return head, tril


def _kernel(a: torch.Tensor, b: torch.Tensor, ell: float, s0: float) -> torch.Tensor:
    return s0 * torch.exp(-0.5 * torch.cdist(a, b) ** 2 / ell**2)


def _mc_nll(p, y: torch.Tensor, draws: int = 400_000) -> torch.Tensor:
    """-E log softmax(f)_y with f ~ N(logits, epistemic_scale^2 I), by Monte Carlo."""
    g = torch.Generator().manual_seed(0)
    eps = torch.randn((draws,) + p["logits"].shape, generator=g, dtype=F64)
    f = p["logits"] + p["epistemic_scale"][..., None] * eps
    return -torch.log_softmax(f, -1).gather(-1, y.expand(draws, -1)[..., None])[..., 0].mean(0)


def test_logits_and_variance_match_the_unwhitened_svgp() -> None:
    head, tril = _random_head()
    x = torch.randn(10, 3, dtype=F64)
    z = head.inducing_points.detach()
    kzz = _kernel(z, z, 1.3, 0.8) + 1e-6 * 0.8 * torch.eye(6, dtype=F64)
    chol = torch.linalg.cholesky(kzz)
    kxz = _kernel(x, z, 1.3, 0.8)
    solve = torch.linalg.solve(kzz, kxz.T)  # [M, N]
    mean = head.constant.detach() + solve.T @ (chol @ head.inducing_loc.detach().T)
    u_cov = chol @ tril @ tril.T @ chol.T
    var = 0.8 - (kxz * solve.T).sum(-1) + (solve * (u_cov @ solve)).sum(0)
    with torch.no_grad():
        p = head(x)
    torch.testing.assert_close(p["logits"], mean, rtol=1e-6, atol=1e-9)
    torch.testing.assert_close(p["epistemic_scale"], var.sqrt(), rtol=1e-6, atol=1e-9)
    torch.testing.assert_close(p["ood_score"], (var / 0.8).clamp(0, 1), rtol=1e-6, atol=1e-9)
    assert bool(p["feature_log_density"].isnan().all())  # not estimated yet


def test_kl_matches_torch() -> None:
    head, tril = _random_head()
    q = torch.distributions.MultivariateNormal(head.inducing_loc.detach(), scale_tril=tril)
    prior = torch.distributions.MultivariateNormal(
        torch.zeros(6, dtype=F64), torch.eye(6, dtype=F64)
    )
    expected = torch.distributions.kl_divergence(q, prior).sum()
    torch.testing.assert_close(head.kl().detach(), expected, rtol=1e-6, atol=0)


def test_jensen_is_a_bound_on_the_monte_carlo_nll() -> None:
    head, _ = _random_head()
    x, y = torch.randn(6, 3, dtype=F64), torch.tensor([0, 1, 2, 3, 0, 1])
    with torch.no_grad():
        p = head(x)
        jensen = head.train_nll(p, y)
    mc = _mc_nll(p, y)
    assert bool((jensen >= mc - 3e-3).all()), (jensen, mc)
    ce = torch.nn.functional.cross_entropy(p["logits"], y, reduction="none")
    torch.testing.assert_close(jensen, ce + 0.5 * p["epistemic_scale"] ** 2)


def test_delta_matches_monte_carlo_for_a_small_variance() -> None:
    head, _ = _random_head(expected_nll="delta")
    with torch.no_grad():
        head.outputscale_rho.fill_(math.log(math.expm1(0.05)))  # sigma_f^2 about 0.05
    x, y = torch.randn(6, 3, dtype=F64), torch.tensor([0, 1, 2, 3, 0, 1])
    with torch.no_grad():
        p = head(x)
        delta = head.train_nll(p, y)
    var = p["epistemic_scale"] ** 2
    assert float(var.max()) <= 0.1  # S is not bounded by I, so it may exceed sigma0^2
    # The error is O(sigma_f^4); Monte Carlo adds about 1e-4.
    np.testing.assert_allclose(delta.numpy(), _mc_nll(p, y).numpy(), atol=2e-3)


def test_expected_nll_changes_training_only() -> None:
    jensen, _ = _random_head()
    delta, _ = _random_head(expected_nll="delta")
    x, y = torch.randn(5, 3, dtype=F64), torch.tensor([0, 1, 2, 3, 0])
    with torch.no_grad():
        pj, pd = jensen(x), delta(x)
        for name in pj:
            torch.testing.assert_close(pj[name], pd[name], equal_nan=True)
        torch.testing.assert_close(jensen.probs(pj), delta.probs(pd))
        assert not torch.allclose(jensen.train_nll(pj, y), delta.train_nll(pd, y))


def test_probs_entropy_and_mode() -> None:
    head, _ = _random_head()
    x = torch.randn(7, 3, dtype=F64)
    with torch.no_grad():
        p = head(x)
    lam = math.pi / 8 * 4 / 3
    expected = torch.softmax(
        p["logits"] / torch.sqrt(1 + lam * p["epistemic_scale"] ** 2)[:, None], -1
    )
    torch.testing.assert_close(head.probs(p), expected, rtol=1e-6, atol=0)
    torch.testing.assert_close(
        head.entropy(p),
        torch.distributions.Categorical(probs=expected).entropy(),
        rtol=1e-6,
        atol=1e-12,
    )
    assert torch.equal(head.mode(p), p["logits"].argmax(-1))
    torch.testing.assert_close(
        head.log_prob(p, torch.tensor([0, 1, 2, 3, 0, 1, 2])),
        torch.log(expected.gather(-1, torch.tensor([0, 1, 2, 3, 0, 1, 2])[:, None])[:, 0]),
    )


def test_scores_and_entropy_far_from_the_data() -> None:
    torch.manual_seed(2)
    x = torch.randn(300, 2)
    y = (x[:, 0] > 0).long() + (x[:, 1] > 0).long()  # three classes
    head = GP(in_features=2, num_categories=3, num_inducing=20).init_inducing_(x)
    loss_fn = kleros.losses.ELBOLoss(head, head, num_train=300)
    optimizer = torch.optim.Adam(head.parameters(), lr=0.03)
    for _ in range(300):
        optimizer.zero_grad()
        loss_fn(head(x), y).backward()
        optimizer.step()
    head.eval().estimate_feature_density_([(x, y)])
    with torch.no_grad():
        near, far = head(x[:100]), head(10 + torch.randn(100, 2))
    assert float(head.ood_score(near).median()) < 0.1
    torch.testing.assert_close(head.ood_score(far), torch.ones(100))
    # Far away only the prior remains: the logits are the constants c_k, with variance s0.
    prior = torch.softmax(
        head.constant / torch.sqrt(1 + math.pi / 8 * 1.5 * head._outputscale()), -1
    )
    torch.testing.assert_close(head.probs(far), prior.expand(100, 3).detach())
    assert float(head.entropy(far).min()) > float(head.entropy(near).median())
    assert float(head.feature_log_density(far).max()) < float(head.feature_log_density(near).min())


def test_feature_density_equals_the_generative_heads() -> None:
    torch.manual_seed(4)
    x = torch.randn(90, 3) + torch.arange(3).repeat_interleave(30)[:, None]
    y = torch.arange(3).repeat_interleave(30)
    y[:10] = 1  # class shares 0.22, 0.44, 0.33
    shares = torch.bincount(y).double() / len(y)
    head = GP(in_features=3, num_categories=3, num_inducing=6).eval()
    gen = kleros.layers.VariationalGenerativeClassificationCategorical(
        in_features=3, num_categories=3, class_probs=shares
    ).eval()
    head.estimate_feature_density_([(x[:40], y[:40]), (x[40:], y[40:])])
    gen.estimate_feature_density_([(x, y)])
    with torch.no_grad():
        torch.testing.assert_close(
            head.feature_log_density(head(x)), gen.feature_log_density(gen(x)), rtol=1e-4, atol=1e-5
        )
    fresh = GP(in_features=3, num_categories=3, num_inducing=6).eval()
    fresh.load_state_dict(head.state_dict())
    assert fresh.density_estimated
    assert "feature_log_density" in fresh.supported_summaries()


def test_feature_log_density_before_estimation_names_the_step() -> None:
    head = GP(in_features=2, num_categories=2, num_inducing=4)
    with pytest.raises(ValueError, match=r"estimate_feature_density_\(\[\(features, labels\)\]\)"):
        head.feature_log_density(head(torch.zeros(1, 2)))


def test_constructor_errors() -> None:
    with pytest.raises(ValueError, match='expected_nll="jensen"'):
        GP(in_features=2, num_categories=2, expected_nll="mc")
    with pytest.raises(ValueError, match="num_categories >= 2"):
        GP(in_features=2, num_categories=1)
    with pytest.raises(ValueError, match="num_inducing >= 1"):
        GP(in_features=2, num_categories=2, num_inducing=0)
    assert repr(GP(in_features=2, num_categories=3)) == (
        "SparseGPClassificationCategorical(in_features=2, num_categories=3)"
    )


def test_warnings(tmp_path) -> None:
    head = GP(in_features=3, num_categories=4, num_inducing=5)
    loss_fn = kleros.losses.ELBOLoss(head, head, num_train=10)
    with pytest.warns(UserWarning, match=r"call head.init_inducing_\(features\)"):
        loss_fn(head(torch.randn(6, 3)), torch.randint(0, 4, (6,)))
    head.init_inducing_(torch.randn(20, 3))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        kleros.losses.ELBOLoss(head, head, num_train=10)(
            head(torch.randn(6, 3)), torch.randint(0, 4, (6,))
        )
    with pytest.warns(UserWarning, match=r"num_inducing=5 < 2 \* num_categories = 8"):
        kleros.serving.export_pt2(nn.Sequential(head), torch.randn(4, 3), tmp_path / "m.pt2")


def test_ood_rank_ranks_the_negative_density() -> None:
    torch.manual_seed(5)
    x, y = torch.randn(300, 2), torch.arange(300) % 3
    head = GP(in_features=2, num_categories=3, num_inducing=6).eval()
    with pytest.raises(ValueError, match=r"call head.estimate_feature_density_"):
        head.estimate_ood_reference_(x)
    with pytest.raises(ValueError, match=r"estimate_feature_density_.*estimate_ood_reference_"):
        head.ood_rank(head(x[:2]))
    head.estimate_feature_density_([(x, y)])
    val = torch.randn(500, 2)
    head.estimate_ood_reference_(val)
    with torch.no_grad():
        p = head(torch.cat([val[:20], torch.full((3, 2), 40.0)]))
        ref = head.ood_reference
        s = -p["feature_log_density"]
        expected = 0.5 * (
            (s[:, None] > ref).float().mean(-1) + (s[:, None] >= ref).float().mean(-1)
        )
        torch.testing.assert_close(head.ood_rank(p), expected)
        torch.testing.assert_close(head.ood_rank(p)[20:], torch.ones(3))
        assert bool(head.train()(x[:2])["ood_rank"].isnan().all())  # eval mode only
    head.eval().estimate_feature_density_([(x, y)])
    assert head.ood_reference is None  # it ranked the old density
    assert "ood_rank" not in head.supported_summaries()


@pytest.mark.onnx
def test_onnx_round_trip_of_a_trained_model(tmp_path) -> None:
    ort = pytest.importorskip("onnxruntime")
    torch.manual_seed(3)
    x = torch.randn(300, 3)
    y = (x[:, 0] > 0).long() + (x[:, 1] > 0).long()
    backbone = nn.Sequential(
        kleros.layers.SpectralLinear(in_features=3, out_features=16, coeff=0.95), nn.ReLU()
    )
    head = GP(in_features=16, num_categories=3, num_inducing=12)
    with torch.no_grad():
        head.init_inducing_(backbone(x))
    model = nn.Sequential(backbone, head)
    loss_fn = kleros.losses.ELBOLoss(head, model, num_train=300)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    for _ in range(100):
        optimizer.zero_grad()
        loss_fn(model(x), y).backward()
        optimizer.step()
    model.eval()
    with torch.no_grad():
        head.estimate_feature_density_([(backbone(x), y)])
        head.estimate_ood_reference_(backbone(torch.randn(300, 3)))
    path = tmp_path / "m.onnx"
    summaries = ("probs", "entropy", "ood_score", "feature_log_density", "ood_rank")
    kleros.serving.export_onnx(model, x[:4], path, summaries=summaries)
    x_new = torch.cat([torch.randn(5, 3), 1e3 * torch.randn(2, 3)])
    got = ort.InferenceSession(str(path)).run(None, {"x": x_new.numpy()})
    with torch.no_grad():
        p = model(x_new)
    for name, value in zip(summaries, got, strict=False):
        want = getattr(head, name)(p).numpy()
        # A score within rounding of a reference quantile may flip one comparison.
        atol = 1.5 / 1001 if name == "ood_rank" else 1e-5
        np.testing.assert_allclose(value, want, rtol=1e-4, atol=atol)
