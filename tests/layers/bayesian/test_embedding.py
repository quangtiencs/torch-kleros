"""BayesianEmbedding: posterior rows, a new draw per lookup, KL over the table."""

import pytest
import torch
import torch.nn.functional as F

import kleros
from kleros.layers.bayesian._base import scale_of


def test_eval_returns_the_means_and_training_draws_each_lookup() -> None:
    torch.manual_seed(0)
    table = kleros.layers.BayesianEmbedding(num_embeddings=4, embedding_dim=3, init_scale=1.0)
    index = torch.tensor([[0, 2], [2, 3]])
    torch.testing.assert_close(table.eval()(index), F.embedding(index, table.weight_loc))
    draws = table.train()(torch.full((20_000,), 2)).double()
    scale = scale_of(table.weight_rho, table.prior_scale)[2].double()
    n = draws.shape[0]
    assert torch.all((draws.mean(0) - table.weight_loc[2]).abs() <= 6 * scale / n**0.5)
    assert torch.all((draws.std(0) - scale).abs() <= 6 * scale / (2 * n) ** 0.5)
    pair = table(torch.tensor([1, 1]))
    assert not torch.equal(pair[0], pair[1])  # independent draws of one row


def test_kl_matches_torch_and_errors() -> None:
    torch.manual_seed(0)
    table = kleros.layers.BayesianEmbedding(num_embeddings=6, embedding_dim=2, prior_scale=0.5)
    table = table.double()
    q = torch.distributions.Normal(table.weight_loc, scale_of(table.weight_rho, 0.5))
    p = torch.distributions.Normal(torch.zeros((), dtype=torch.float64), torch.tensor(0.5).double())
    want = torch.distributions.kl_divergence(q, p).sum()
    torch.testing.assert_close(table.kl(), want, rtol=1e-10, atol=0)
    table(torch.tensor([0, 5])).sum().backward()
    assert torch.isfinite(table.weight_rho.grad).all()
    with pytest.raises(ValueError, match="num_embeddings >= 1"):
        kleros.layers.BayesianEmbedding(num_embeddings=0, embedding_dim=2)
    assert "embedding_dim=2" in repr(table)
