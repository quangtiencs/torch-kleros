import math

import pytest
import torch

import kleros


def test_mean_is_not_exp_of_median() -> None:
    head = kleros.layers.IndependentLogNormal()
    p = {"loc": torch.tensor([0.0]), "scale": torch.tensor([1.0])}
    assert torch.allclose(head.quantile(p, 0.5), torch.tensor([1.0]))
    assert torch.allclose(head.mean(p), torch.tensor([math.exp(0.5)]))


def test_nll_offset_includes_the_jacobian() -> None:
    """Original-units NLL = normal NLL of standardised log y + sum log target_scale + sum log y."""
    tl, ts = 1.5, 0.7
    head = kleros.layers.IndependentLogNormal(event_shape=2, target_loc=tl, target_scale=ts)
    unit = kleros.layers.IndependentNormal(event_shape=2)
    raw = torch.randn(6, 4, dtype=torch.float64)
    y = torch.rand(6, 2, dtype=torch.float64) * 5 + 0.1
    z = (torch.log(y) - tl) / ts
    expected = unit.nll(unit(raw), z) + 2 * math.log(ts) + torch.log(y).sum(-1)
    torch.testing.assert_close(head.nll(head(raw), y), expected)


def test_stddev_keeps_relative_accuracy_for_tiny_scales() -> None:
    head = kleros.layers.IndependentLogNormal()
    p = {"loc": torch.tensor([2.0]), "scale": torch.tensor([1e-5])}
    expected = math.exp(2.0 + 0.5e-10) * math.sqrt(math.expm1(1e-10))
    assert torch.allclose(head.stddev(p), torch.tensor([expected]), rtol=1e-6)


def test_out_of_support_cdf_and_samples() -> None:
    head = kleros.layers.IndependentLogNormal(event_shape=1)
    p = head(torch.zeros(3, 2))
    assert torch.all(head.cdf(p, torch.tensor([[-1.0], [0.0], [1e-30]])) == 0)
    assert torch.all(head.sample(p, (100,)) > 0)


def test_masked_targets_use_an_in_support_value() -> None:
    head = kleros.layers.IndependentLogNormal()
    p = head(torch.zeros(2, 2))
    y = torch.tensor([float("nan"), 2.0])
    loss = kleros.losses.NLLLoss(head, "none")(p, y, mask=~torch.isnan(y))
    assert loss[0] == 0 and torch.isfinite(loss[1])
    with pytest.raises(ValueError, match="outside the support"):
        kleros.losses.NLLLoss(head)(p, torch.tensor([-1.0, 2.0]))
