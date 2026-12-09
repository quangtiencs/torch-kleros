"""Tests specific to IndependentZeroOneInflatedBeta."""

import pytest
import torch

import kleros


def test_boundary_atoms_and_out_of_support() -> None:
    head = kleros.layers.IndependentZeroOneInflatedBeta(event_shape=1)
    proj = torch.nn.Linear(2, head.input_size)
    head.init_bias_(
        proj, zero_weight=True, gate_probs=[[0.2, 0.5, 0.3]], proportion=0.4, concentration=10.0
    )
    p = head(proj(torch.zeros(5, 2)))
    y = torch.tensor([[-0.1], [0.0], [0.5], [1.0], [1.1]])
    lp = head.log_prob(p, y)
    assert lp[0] == -torch.inf and lp[4] == -torch.inf
    torch.testing.assert_close(lp[1].exp(), torch.tensor([0.2]), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(lp[3].exp(), torch.tensor([0.3]), atol=1e-5, rtol=1e-5)
    assert torch.isfinite(lp[2])


def test_quantiles_hit_boundary_atoms() -> None:
    head = kleros.layers.IndependentZeroOneInflatedBeta()
    proj = torch.nn.Linear(2, head.input_size)
    head.init_bias_(
        proj, zero_weight=True, gate_probs=[0.25, 0.5, 0.25], proportion=0.5, concentration=8.0
    )
    with torch.no_grad():
        p = head(proj(torch.zeros(1, 2)))
        qs = head.quantiles(p, (0.1, 0.25, 0.5, 0.75, 0.9))
    assert float(qs[0, 0]) == 0.0
    assert float(qs[0, 1]) == 0.0
    torch.testing.assert_close(qs[0, 2], torch.tensor(0.5), atol=1e-4, rtol=1e-4)
    assert float(qs[0, 3]) == 1.0
    assert float(qs[0, 4]) == 1.0


def test_no_standardisation_arguments() -> None:
    with pytest.raises(TypeError):
        kleros.layers.IndependentZeroOneInflatedBeta(target_loc=0.5)  # type: ignore[call-arg]
