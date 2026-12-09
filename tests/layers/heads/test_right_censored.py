"""Tests specific to IndependentRightCensoredWeibull and IndependentRightCensoredLogNormal."""

import warnings

import numpy as np
import pytest
import torch
from scipy import stats

import kleros


def test_right_censored_weibull_matches_survival_function() -> None:
    head = kleros.layers.IndependentRightCensoredWeibull(event_shape=2)
    g = torch.Generator().manual_seed(0)
    raw = torch.randn(6, head.input_size, generator=g, dtype=torch.float64)
    uncensored = torch.tensor([[1.0, 0.0]] * 6, dtype=torch.float64)
    p = head(raw, uncensored=uncensored)
    y = torch.rand(6, 2, generator=g, dtype=torch.float64) * 3.0 + 0.1
    got = head.log_prob(p, y)
    scale = p["scale"].numpy()
    k = p["concentration"].numpy()
    yv = y.numpy()
    expected_obs = stats.weibull_min.logpdf(yv[:, 0], k[:, 0], scale=scale[:, 0])
    expected_cens = stats.weibull_min.logsf(yv[:, 1], k[:, 1], scale=scale[:, 1])
    torch.testing.assert_close(got[:, 0], torch.as_tensor(expected_obs))
    torch.testing.assert_close(got[:, 1], torch.as_tensor(expected_cens))


def test_right_censored_lognormal_matches_survival_function() -> None:
    head = kleros.layers.IndependentRightCensoredLogNormal(event_shape=2)
    g = torch.Generator().manual_seed(0)
    raw = torch.randn(6, head.input_size, generator=g, dtype=torch.float64)
    uncensored = torch.tensor([[1.0, 0.0]] * 6, dtype=torch.float64)
    p = head(raw, uncensored=uncensored)
    y = torch.rand(6, 2, generator=g, dtype=torch.float64) * 3.0 + 0.1
    got = head.log_prob(p, y)
    loc = p["loc"].numpy()
    scale = p["scale"].numpy()
    yv = y.numpy()
    expected_obs = stats.lognorm.logpdf(yv[:, 0], scale[:, 0], scale=np.exp(loc[:, 0]))
    expected_cens = stats.lognorm.logsf(yv[:, 1], scale[:, 1], scale=np.exp(loc[:, 1]))
    torch.testing.assert_close(got[:, 0], torch.as_tensor(expected_obs))
    torch.testing.assert_close(got[:, 1], torch.as_tensor(expected_cens))


def test_right_censored_gradients_are_finite_for_both_observed_and_censored() -> None:
    for cls in (
        kleros.layers.IndependentRightCensoredWeibull,
        kleros.layers.IndependentRightCensoredLogNormal,
    ):
        head = cls(event_shape=2)
        raw = torch.randn(8, head.input_size, requires_grad=True)
        uncensored = torch.tensor([[1.0, 0.0]] * 8)
        y = torch.rand(8, 2) * 5.0 + 0.5
        loss = kleros.losses.NLLLoss(head)(head(raw, uncensored=uncensored), y)
        (grad,) = torch.autograd.grad(loss, raw)
        assert torch.isfinite(loss) and torch.isfinite(grad).all()


def test_invalid_indicators_rejected() -> None:
    for cls in (
        kleros.layers.IndependentRightCensoredWeibull,
        kleros.layers.IndependentRightCensoredLogNormal,
    ):
        with pytest.raises(ValueError, match="uncensored"):
            cls(uncensored=2.0)
        head = cls()
        p = head(torch.zeros(2, head.input_size), uncensored=torch.tensor([0.5, 1.0]))
        lp = head.log_prob(p, torch.tensor([1.0, 1.0]))
        assert lp[0] == -torch.inf and torch.isfinite(lp[1])
        with pytest.raises(ValueError, match="outside the support"):
            kleros.losses.NLLLoss(head, validate=True)(p, torch.tensor([1.0, 1.0]))


def test_loss_warns_once_when_no_target_is_censored() -> None:
    for cls in (
        kleros.layers.IndependentRightCensoredWeibull,
        kleros.layers.IndependentRightCensoredLogNormal,
    ):
        head = cls(event_shape=2)
        raw = torch.zeros(4, head.input_size)
        y = torch.ones(4, 2)
        with pytest.warns(UserWarning, match=r"head\(raw, uncensored=uncensored\)"):
            kleros.losses.NLLLoss(head)(head(raw), y)
        uncensored = torch.tensor([[1.0, 0.0]] * 4)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            kleros.losses.NLLLoss(head)(head(raw, uncensored=uncensored), y)
