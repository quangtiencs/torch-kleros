"""Formulas specific to the Gaussian copula head (design 0004)."""

import math

import numpy as np
import pytest
import torch

import kleros

Copula = kleros.layers.GaussianCopulaLowRank


def _params(head: kleros.layers.DistributionHead, batch: int = 6) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(0)
    return head(torch.randn(batch, head.input_size, generator=g, dtype=torch.float64))


def _corr(p: dict[str, torch.Tensor]) -> torch.Tensor:
    w, d = p["cov_factor"], p["scale_diag"]
    norm = torch.sqrt((w * w).sum(-1) + d * d)
    w, d = w / norm[..., None], d / norm
    return w @ w.mT + torch.diag_embed(d * d)


def test_normal_marginals_give_the_multivariate_normal() -> None:
    """With normal marginals the copula is the normal with covariance S C S."""
    head = Copula(marginal=kleros.layers.IndependentNormal(event_shape=4), rank=2)
    p = _params(head)
    s = torch.diag_embed(p["scale"])
    mvn = torch.distributions.MultivariateNormal(p["loc"], covariance_matrix=s @ _corr(p) @ s)
    torch.manual_seed(1)
    y = mvn.sample()
    torch.testing.assert_close(head.log_prob(p, y), mvn.log_prob(y), rtol=1e-9, atol=1e-9)


def test_correlation_has_a_unit_diagonal() -> None:
    head = Copula(marginal=kleros.layers.IndependentGamma(event_shape=5), rank=3)
    corr = _corr(_params(head))
    torch.testing.assert_close(
        torch.diagonal(corr, dim1=-2, dim2=-1), torch.ones(6, 5, dtype=torch.float64)
    )


def test_masked_loss_is_the_copula_of_the_observed_elements() -> None:
    head = Copula(marginal=kleros.layers.IndependentNormal(event_shape=3), rank=2)
    p = _params(head)
    y = torch.randn(6, 3, dtype=torch.float64)
    y[:, 1] = float("nan")
    loss = kleros.losses.NLLLoss(head, reduction="none")(p, y, mask=~torch.isnan(y))
    keep = [0, 2]
    s = torch.diag_embed(p["scale"][:, keep])
    cov = s @ _corr(p)[:, keep][:, :, keep] @ s
    mvn = torch.distributions.MultivariateNormal(p["loc"][:, keep], covariance_matrix=cov)
    torch.testing.assert_close(loss, -mvn.log_prob(y[:, keep]), rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize(
    "marginal",
    [
        kleros.layers.IndependentGamma(event_shape=3),
        kleros.layers.IndependentStudentT(event_shape=3, df=3.0),
        kleros.layers.IndependentWeibull(event_shape=3),
    ],
    ids=repr,
)
def test_samples_have_the_copula_correlation(marginal: kleros.layers.DistributionHead) -> None:
    """The normal scores of the samples have correlation C: the dependence is joint."""
    head = Copula(marginal=marginal, rank=1)
    p = _params(head, batch=1)
    n = 20_000
    s = head.sample(p, (n,), generator=torch.Generator().manual_seed(0))
    mp = {k: v for k, v in p.items() if k not in ("cov_factor", "scale_diag")}
    z = head.marginal._normal_score(mp, s)[:, 0]
    got = torch.corrcoef(z.T)
    want = _corr(p)[0]
    # A sample correlation has standard deviation (1 - rho^2) / sqrt(n) at most.
    assert torch.all((got - want).abs() <= 6 / math.sqrt(n))


def test_far_tails_stay_accurate_in_float32() -> None:
    """Scores of 20 standard deviations: float32 follows float64 (design 0004, P1)."""
    head = Copula(marginal=kleros.layers.IndependentGamma(event_shape=3), rank=1)
    p = _params(head, batch=4)
    mp = {k: v for k, v in p.items() if k not in ("cov_factor", "scale_diag")}
    w = torch.tensor([[-20.0, 0.0, 20.0]] * 4, dtype=torch.float64)
    y = head.marginal._from_normal_score(mp, w)
    ref = head.log_prob(p, y)
    p32 = {k: v.float() for k, v in p.items()}
    got = head.log_prob(p32, y.float()).double()
    # Rows whose targets float32 holds as normal numbers (a lower tail can underflow).
    ok = (y.abs() > torch.finfo(torch.float32).tiny).all(-1)
    assert ok.sum() >= 2
    np.testing.assert_allclose(got[ok].numpy(), ref[ok].numpy(), rtol=1e-4)


def test_marginal_methods_are_unchanged() -> None:
    marginal = kleros.layers.IndependentGamma(event_shape=3)
    head = Copula(marginal=marginal, rank=1)
    p = _params(head)
    mp = {k: v for k, v in p.items() if k not in ("cov_factor", "scale_diag")}
    torch.testing.assert_close(head.mean(p), marginal.mean(mp))
    torch.testing.assert_close(head.quantiles(p, (0.1, 0.9)), marginal.quantiles(mp, (0.1, 0.9)))
    assert head.default_summaries() == marginal.default_summaries()


def test_invalid_marginals() -> None:
    with pytest.raises(TypeError, match="tail-accurate normal scores"):
        Copula(marginal=kleros.layers.IndependentBeta(event_shape=3), rank=1)
    with pytest.raises(ValueError, match="event_shape=E with E >= 2"):
        Copula(marginal=kleros.layers.IndependentNormal(), rank=1)
    with pytest.raises(ValueError, match="int rank >= 1"):
        Copula(marginal=kleros.layers.IndependentNormal(event_shape=2), rank=0)
    marginal = kleros.layers.IndependentNormal(event_shape=2, target_scale=3.0)
    with pytest.raises(ValueError, match="has its own target_scale"):
        Copula(marginal=marginal, rank=1)


def test_standardisation_follows_the_roles_of_the_marginal() -> None:
    unit = Copula(marginal=kleros.layers.IndependentGamma(event_shape=2), rank=1)
    head = Copula(marginal=kleros.layers.IndependentGamma(event_shape=2), rank=1, target_scale=10.0)
    raw = torch.randn(4, unit.input_size, dtype=torch.float64)
    torch.testing.assert_close(head(raw)["scale"], 10 * unit(raw)["scale"])
    torch.testing.assert_close(head(raw)["cov_factor"], unit(raw)["cov_factor"])
    with pytest.raises(TypeError, match="scale-only"):
        Copula(marginal=kleros.layers.IndependentGamma(event_shape=2), rank=1, target_loc=1.0)


@pytest.mark.parametrize(
    "make",
    [
        lambda m: kleros.layers.GaussianCopulaLowRank(marginal=m, rank=1),
        lambda m: kleros.layers.StudentTCopulaLowRank(marginal=m, rank=1, df=4.0),
    ],
)
def test_masked_target_outside_the_support_has_no_density(make) -> None:
    # The masked path swapped the target for safe_value and kept a finite loss.
    head = make(kleros.layers.IndependentGamma(event_shape=3))
    p = _params(head, batch=2)
    y = torch.tensor([[-1.0, 1.0, 1.0], [1.0, 1.0, -1.0]], dtype=torch.float64)
    mask = torch.tensor([[True, True, False], [True, True, False]])
    loss = kleros.losses.NLLLoss(head, reduction="none", validate=False)(p, y, mask=mask)
    assert loss[0] == math.inf  # observed and outside: no density
    assert torch.isfinite(loss[1])  # outside but masked: ignored
