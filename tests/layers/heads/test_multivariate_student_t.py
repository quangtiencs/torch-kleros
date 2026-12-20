"""Formulas specific to the multivariate Student's t heads (design 0004)."""

import math

import numpy as np
import pytest
import torch
from scipy import stats

import kleros

TriL = kleros.layers.MultivariateStudentTTriL
LowRank = kleros.layers.MultivariateStudentTLowRank


def _params(head: kleros.layers.DistributionHead, batch: int = 6) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(0)
    return head(torch.randn(batch, head.input_size, generator=g, dtype=torch.float64))


def _shape_matrix(p: dict[str, torch.Tensor]) -> torch.Tensor:
    if "scale_tril" in p:
        return p["scale_tril"] @ p["scale_tril"].mT
    w, d = p["cov_factor"], p["scale_diag"]
    return w @ w.mT + torch.diag_embed(d * d)


_HEADS = [TriL(event_shape=3, df=3.0), LowRank(event_shape=3, df=3.0, rank=2)]


@pytest.mark.parametrize("head", _HEADS, ids=repr)
def test_masked_loss_is_the_marginal_of_the_observed_elements(
    head: kleros.layers.DistributionHead,
) -> None:
    """A sub-vector is a multivariate t with the same df and the sub-matrix."""
    p = _params(head)
    y = torch.randn(6, 3, dtype=torch.float64)
    y[:, 1] = float("nan")
    loss = kleros.losses.NLLLoss(head, reduction="none")(p, y, mask=~torch.isnan(y))
    keep = [0, 2]
    shape = _shape_matrix(p)[:, keep][:, :, keep].numpy()
    ref = [
        -stats.multivariate_t.logpdf(y[i, keep].numpy(), p["loc"][i, keep].numpy(), shape[i], 3.0)
        for i in range(6)
    ]
    torch.testing.assert_close(loss, torch.tensor(ref, dtype=torch.float64), rtol=1e-6, atol=0)


@pytest.mark.parametrize("head", _HEADS, ids=repr)
def test_samples_have_the_joint_covariance(head: kleros.layers.DistributionHead) -> None:
    """Joint, not only marginal: the sample covariance is df / (df - 2) times the matrix."""
    head = type(head)(**{**head._signature_kwargs(), "df": 8.0})
    p = _params(head, batch=1)
    n = 200_000
    s = head.sample(p, (n,), generator=torch.Generator().manual_seed(0))[:, 0]
    cov = torch.cov(s.T)
    want = _shape_matrix(p)[0] * 8.0 / 6.0
    # The variance of a sample covariance with df = 8 (kurtosis 3 + 6 / (df - 4)) stays
    # below 4 sigma_i^2 sigma_j^2 / n; 6 of those standard deviations bound the error.
    sigma = torch.sqrt(torch.diagonal(want))
    tol = 6 * 2 * sigma[:, None] * sigma[None, :] / math.sqrt(n)
    assert torch.all((cov - want).abs() <= tol)


def test_large_df_is_the_normal_head() -> None:
    t_head = TriL(event_shape=3, df=1e8)
    n_head = kleros.layers.MultivariateNormalTriL(event_shape=3)
    p = _params(t_head)
    # Typical vectors (Mahalanobis term m ~ E): the gap is O(m^2 / df), far below 1e-6.
    y = n_head.sample(p, generator=torch.Generator().manual_seed(1))
    torch.testing.assert_close(t_head.log_prob(p, y), n_head.log_prob(p, y), rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("head", _HEADS, ids=repr)
def test_outlying_vectors_stay_finite_in_float32(head: kleros.layers.DistributionHead) -> None:
    """log(1 + m / df) is computed without m: finite even where m overflows float32."""
    p = {k: v.float() for k, v in _params(head).items()}
    for value in (1e3, 1e15, 1e30):
        y = torch.full((6, 3), value)
        lp = head.log_prob(p, y)
        assert torch.isfinite(lp).all()
    q64 = {k: v.double() for k, v in p.items()}
    for value in (1e15, 1e30):
        y = torch.full((6, 3), value)
        ref = head.log_prob(q64, y.double())
        torch.testing.assert_close(head.log_prob(p, y).double(), ref, rtol=1e-5, atol=0)
        y.requires_grad_(True)
        head.log_prob(p, y).sum().backward()
        assert y.grad is not None and torch.isfinite(y.grad).all()


def test_same_layout_as_the_normal_heads() -> None:
    pairs = [
        (TriL(event_shape=3, df=4.0), kleros.layers.MultivariateNormalTriL(event_shape=3)),
        (
            LowRank(event_shape=4, df=4.0, rank=2),
            kleros.layers.MultivariateNormalLowRank(event_shape=4, rank=2),
        ),
    ]
    for t_head, n_head in pairs:
        assert t_head.input_size == n_head.input_size
        x = torch.randn(5, t_head.input_size, dtype=torch.float64)
        for name, value in t_head(x).items():
            torch.testing.assert_close(value, n_head(x)[name])


def test_marginal_summaries_follow_df() -> None:
    assert TriL(event_shape=2, df=1.0).default_summaries() == ()
    assert TriL(event_shape=2, df=1.0).supported_summaries() == ("entropy",)
    head = TriL(event_shape=2, df=1.0)
    p = _params(head)
    with pytest.raises(ValueError, match="does not support the summary 'mean'"):
        head.mean(p)
    q = head.quantiles(p, (0.25, 0.75))
    sigma = torch.sqrt((p["scale_tril"] ** 2).sum(-1))
    torch.testing.assert_close(q[..., 1] - q[..., 0], 2 * sigma)  # Cauchy quartiles: +-1


def test_invalid_arguments() -> None:
    with pytest.raises(ValueError, match="needs a finite df > 0"):
        TriL(event_shape=2, df=0.0)
    with pytest.raises(ValueError, match="one random vector"):
        TriL(event_shape=1, df=4.0)
    with pytest.raises(ValueError, match="int rank >= 1"):
        LowRank(event_shape=3, df=4.0, rank=0)
    with pytest.raises(TypeError):
        TriL(event_shape=2)  # type: ignore[call-arg]
    assert np.isclose(LowRank(event_shape=3, df=4.0, rank=1).df, 4.0)
