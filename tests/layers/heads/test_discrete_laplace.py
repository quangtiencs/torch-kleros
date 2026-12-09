"""Tests specific to IndependentDiscreteLaplace."""

import pytest
import torch

import kleros


def test_pmf_sums_to_one_over_signed_integers() -> None:
    head = kleros.layers.IndependentDiscreteLaplace()
    p = {
        "rate_pos": torch.tensor([1.5], dtype=torch.float64),
        "rate_neg": torch.tensor([0.8], dtype=torch.float64),
    }
    ks = torch.arange(-100, 101, dtype=torch.float64)
    p_wide = {k: v.expand_as(ks) for k, v in p.items()}
    total = head.pdf(p_wide, ks).sum()
    torch.testing.assert_close(total, torch.tensor(1.0, dtype=torch.float64), atol=1e-10, rtol=0)


def test_non_integers_get_minus_inf() -> None:
    head = kleros.layers.IndependentDiscreteLaplace()
    p = head(torch.zeros(3, head.input_size, dtype=torch.float64))
    y = torch.tensor([-2.5, 0.3, 1.1], dtype=torch.float64)
    assert torch.all(head.log_prob(p, y) == -torch.inf)


def test_no_standardisation_arguments() -> None:
    with pytest.raises(TypeError):
        kleros.layers.IndependentDiscreteLaplace(target_scale=1.0)  # type: ignore[call-arg]
