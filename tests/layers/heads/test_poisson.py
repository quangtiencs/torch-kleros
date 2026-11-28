import math

import pytest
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


@pytest.mark.parametrize(
    ("head", "p"),
    [
        (kleros.layers.IndependentPoisson, {"rate": [30.0, 1e6]}),
        (kleros.layers.IndependentNegativeBinomial, {"rate": [1e5], "concentration": [0.1]}),
    ],
)
def test_documented_bisection_steps_are_enough(head, p) -> None:
    # The User Guide: levels in [1e-3, 1 - 1e-3] are exact with ceil(log2(32 sigma + 2)).
    p = {k: torch.tensor(v, dtype=torch.float64) for k, v in p.items()}
    levels = (0.001, 0.5, 0.999)
    sigma = float(head().stddev(p).max())
    steps = math.ceil(math.log2(32 * sigma + 2))
    exact = head(bisection_steps=40).quantiles(p, levels)
    assert torch.equal(head(bisection_steps=steps).quantiles(p, levels), exact)
