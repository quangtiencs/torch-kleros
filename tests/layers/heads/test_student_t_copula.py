"""Formulas specific to StudentTCopulaLowRank."""

import math

import pytest
import torch

import kleros

Copula = kleros.layers.StudentTCopulaLowRank


def _params(head: kleros.layers.DistributionHead, batch: int = 6) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(0)
    return head(torch.randn(batch, head.input_size, generator=g, dtype=torch.float64))


def _corr(p: dict[str, torch.Tensor]) -> torch.Tensor:
    w, d = p["cov_factor"], p["scale_diag"]
    norm = torch.sqrt((w * w).sum(-1) + d * d)
    w, d = w / norm[..., None], d / norm
    return w @ w.mT + torch.diag_embed(d * d)


def test_student_t_marginals_with_same_df_match_multivariate_student_t() -> None:
    """With Student-t marginals of the same df, the copula is MultivariateStudentT(loc, S C S)."""
    df = 5.0
    head = Copula(marginal=kleros.layers.IndependentStudentT(event_shape=4, df=df), df=df, rank=2)
    mvt = kleros.layers.MultivariateStudentTTriL(event_shape=4, df=df)
    p = _params(head)
    s = torch.diag_embed(p["scale"])
    shape = s @ _corr(p) @ s
    p_mvt = {"loc": p["loc"], "scale_tril": torch.linalg.cholesky(shape)}
    y = mvt.sample(p_mvt, generator=torch.Generator().manual_seed(1))
    torch.testing.assert_close(head.log_prob(p, y), mvt.log_prob(p_mvt, y), rtol=1e-5, atol=1e-5)


def test_masked_loss_matches_observed_sub_copula() -> None:
    df = 5.0
    head = Copula(marginal=kleros.layers.IndependentStudentT(event_shape=3, df=df), df=df, rank=2)
    mvt = kleros.layers.MultivariateStudentTTriL(event_shape=2, df=df)
    p = _params(head)
    y = torch.randn(6, 3, dtype=torch.float64)
    y[:, 1] = float("nan")
    loss = kleros.losses.NLLLoss(head, reduction="none")(p, y, mask=~torch.isnan(y))
    keep = [0, 2]
    s = torch.diag_embed(p["scale"][:, keep])
    shape = s @ _corr(p)[:, keep][:, :, keep] @ s
    p_mvt = {"loc": p["loc"][:, keep], "scale_tril": torch.linalg.cholesky(shape)}
    torch.testing.assert_close(loss, -mvt.log_prob(p_mvt, y[:, keep]), rtol=1e-5, atol=1e-5)


def test_log_prob_gradients_match_finite_differences() -> None:
    head = Copula(marginal=kleros.layers.IndependentGamma(event_shape=3), df=5.0, rank=1)
    g = torch.Generator().manual_seed(0)
    raw0 = torch.randn(3, head.input_size, generator=g, dtype=torch.float64) * 0.5
    y = torch.rand(3, 3, generator=g, dtype=torch.float64) * 2.0 + 0.5
    raw = raw0.clone().requires_grad_(True)
    lp = head.log_prob(head(raw), y)
    (grad,) = torch.autograd.grad(lp.sum(), raw)
    eps = 1e-5
    fd = torch.zeros_like(raw0)
    with torch.no_grad():
        for j in range(head.input_size):
            d = torch.zeros_like(raw0)
            d[:, j] = eps
            fd[:, j] = (head.log_prob(head(raw0 + d), y) - head.log_prob(head(raw0 - d), y)) / (
                2 * eps
            )
    torch.testing.assert_close(grad, fd, rtol=1e-4, atol=1e-4)


def test_samples_have_the_copula_correlation() -> None:
    head = Copula(marginal=kleros.layers.IndependentNormal(event_shape=3), df=6.0, rank=1)
    p = _params(head, batch=1)
    n = 20_000
    s = head.sample(p, (n,), generator=torch.Generator().manual_seed(0))
    mp = {k: v for k, v in p.items() if k not in ("cov_factor", "scale_diag")}
    z = head.marginal._normal_score(mp, s)[:, 0]
    got = torch.corrcoef(z.T)
    # Normal-score correlation of a t-copula is very close to C (within ~0.03 at df=6).
    want = _corr(p)[0]
    assert torch.all((got - want).abs() <= 0.05 + 6 / math.sqrt(n))


def test_invalid_arguments() -> None:
    with pytest.raises(TypeError, match="tail-accurate normal scores"):
        Copula(marginal=kleros.layers.IndependentBeta(event_shape=3), df=5.0, rank=1)
    with pytest.raises(ValueError, match="event_shape=E with E >= 2"):
        Copula(marginal=kleros.layers.IndependentNormal(), df=5.0, rank=1)
    with pytest.raises(ValueError, match="df > 0"):
        Copula(marginal=kleros.layers.IndependentNormal(event_shape=2), df=0.0, rank=1)
    with pytest.raises(ValueError, match="int rank >= 1"):
        Copula(marginal=kleros.layers.IndependentNormal(event_shape=2), df=5.0, rank=0)
    marginal = kleros.layers.IndependentNormal(event_shape=2, target_scale=3.0)
    with pytest.raises(ValueError, match="has its own target_scale"):
        Copula(marginal=marginal, df=5.0, rank=1)


@pytest.mark.parametrize("df", [30.0, 1e3, 1e6])
def test_large_df_approaches_the_gaussian_copula(df) -> None:
    """The log densities differ by O(1 / df): the Student's t tail stays accurate."""
    head = Copula(marginal=kleros.layers.IndependentGamma(event_shape=3), df=df, rank=1)
    gauss = kleros.layers.GaussianCopulaLowRank(
        marginal=kleros.layers.IndependentGamma(event_shape=3), rank=1
    )
    raw = torch.randn(64, head.input_size, generator=torch.Generator().manual_seed(0))
    raw = raw.double()
    p_g = gauss(raw)
    y = gauss.sample(p_g, generator=torch.Generator().manual_seed(1))
    gap = (head.log_prob(head(raw), y) - gauss.log_prob(p_g, y)).abs().max()
    assert float(gap) <= 20 / df
