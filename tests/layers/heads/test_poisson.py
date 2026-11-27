import torch
from scipy import stats

import kleros


def test_centred_log_prob_keeps_float32_accuracy_for_large_counts() -> None:
    head = kleros.layers.IndependentPoisson()
    k = torch.tensor([0.0, 1.0, 50.0, 1e4, 1e6, 3e6])
    rate = k * 1.001 + 0.5
    ref = torch.as_tensor(stats.poisson.logpmf(k.double().numpy(), rate.double().numpy()))
    got = head.log_prob({"rate": rate}, k).double()
    naive = torch.distributions.Poisson(rate).log_prob(k).double()
    assert (got - ref).abs().max() < 1e-3
    assert (naive - ref).abs().max() > 0.05  # the direct form loses this much in float32


def test_integer_targets_in_any_dtype() -> None:
    head = kleros.layers.IndependentPoisson(event_shape=1)
    p = head(torch.zeros(3, 1))
    y_float = torch.tensor([[0.0], [2.0], [5.0]])
    for y in (y_float, y_float.long(), y_float.int()):
        torch.testing.assert_close(head.log_prob(p, y), head.log_prob(p, y_float))
    assert torch.all(head.log_prob(p, torch.tensor([[0.5], [-1.0], [2.5]])) == -torch.inf)
