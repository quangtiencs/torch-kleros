import math

import numpy as np
import pytest
import torch
import torch.nn as nn
from scipy import stats

import kleros


def test_hyper_parameters_validated() -> None:
    for k in (0, -1, 2.5, True):
        with pytest.raises(ValueError, match="num_components"):
            kleros.layers.IndependentMixtureNormal(num_components=k)
    with pytest.raises(ValueError, match="bisection_steps"):
        kleros.layers.IndependentMixtureNormal(num_components=2, bisection_steps=0)


def test_bracket_is_exact() -> None:
    """At lo every component cdf is <= q and at hi >= q (CATALOG.md)."""
    head = kleros.layers.IndependentMixtureNormal(num_components=4, event_shape=1)
    p = head(torch.randn(200, head.input_size, dtype=torch.float64) * 3)
    q = 0.3
    z = torch.distributions.Normal(0.0, 1.0).icdf(torch.tensor(q, dtype=torch.float64))
    c = p["loc"] + p["scale"] * z
    lo, hi = c.amin(-1), c.amax(-1)
    assert torch.all(head.cdf(p, lo) <= q + 1e-12) and torch.all(head.cdf(p, hi) >= q - 1e-12)


def test_well_separated_modes() -> None:
    head = kleros.layers.IndependentMixtureNormal(num_components=2)
    p = {
        "logits": torch.tensor([[0.0, 0.0]], dtype=torch.float64),
        "loc": torch.tensor([[-10.0, 10.0]], dtype=torch.float64),
        "scale": torch.tensor([[1.0, 1.0]], dtype=torch.float64),
    }
    assert head.quantile(p, 0.25).item() == pytest.approx(-10.0, abs=1e-5)
    assert head.mean(p).item() == pytest.approx(0.0)
    assert head.stddev(p).item() == pytest.approx(math.sqrt(101.0))
    s = head.sample(p, (20_000,), generator=torch.Generator().manual_seed(0))
    assert (s > 0).double().mean().item() == pytest.approx(0.5, abs=0.02)


def test_centred_variance_for_large_locations() -> None:
    head = kleros.layers.IndependentMixtureNormal(num_components=2)
    p = {
        "logits": torch.zeros(1, 2),
        "loc": torch.tensor([[250000.0, 250000.0]]),
        "scale": torch.tensor([[0.5, 1.0]]),
    }
    assert head.stddev(p).item() == pytest.approx(math.sqrt(0.625), rel=1e-6)


def test_init_bias_needs_distinct_components_with_zero_weight() -> None:
    head = kleros.layers.IndependentMixtureNormal(num_components=3)
    proj = nn.Linear(4, head.input_size)
    with pytest.raises(ValueError, match="differs across components"):
        head.init_bias_(proj, zero_weight=True, loc=0.0, scale=1.0)
    head.init_bias_(proj, zero_weight=True, loc=torch.tensor([-1.0, 0.0, 1.0]), scale=1.0)
    head.init_bias_(proj, loc=0.0)  # random weights still separate the components


def test_probs_alias() -> None:
    head = kleros.layers.IndependentMixtureNormal(num_components=2)
    proj = nn.Linear(4, head.input_size)
    head.init_bias_(
        proj, zero_weight=True, probs=torch.tensor([0.25, 0.75]), loc=torch.tensor([0.0, 1.0])
    )
    p = head(proj(torch.randn(2, 4)))
    torch.testing.assert_close(torch.softmax(p["logits"], -1), torch.tensor([[0.25, 0.75]] * 2))
    with pytest.raises(ValueError, match="probs alias"):
        head.init_bias_(proj, logits=torch.zeros(2), probs=torch.tensor([0.5, 0.5]))


def test_mixture_quantiles_polish_with_newton_in_float64() -> None:
    # Components 1e4 apart: 30 bisection steps alone leave about 3e-5 in level.
    head = kleros.layers.IndependentMixtureNormal(num_components=3)
    g = torch.Generator().manual_seed(0)
    p = {
        "logits": torch.randn(200, 3, generator=g, dtype=torch.float64),
        "loc": 1e4 * torch.randn(200, 3, generator=g, dtype=torch.float64),
        "scale": torch.exp(torch.randn(200, 3, generator=g, dtype=torch.float64)),
    }
    levels = [1e-4, 0.01, 0.3, 0.5, 0.9, 1 - 1e-4]
    q = head.quantiles(p, levels).numpy()
    w = torch.softmax(p["logits"], -1).numpy()[:, None, :]
    z = (q[..., None] - p["loc"].numpy()[:, None, :]) / p["scale"].numpy()[:, None, :]
    level = (w * stats.norm.cdf(z)).sum(-1)
    assert np.max(np.abs(level - np.array(levels))) <= 1e-11
