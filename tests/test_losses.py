import math
import warnings

import pytest
import torch
import torch.nn as nn

import kleros


def _setup(event_shape=(2,), batch=4):
    head = kleros.layers.IndependentNormal(event_shape=event_shape)
    raw = torch.randn(batch, head.input_size, dtype=torch.float64, requires_grad=True)
    y = torch.randn((batch,) + head.event_shape, dtype=torch.float64)
    return head, raw, y


def test_reductions() -> None:
    head, raw, y = _setup()
    p = head(raw)
    per_sample = head.nll(p, y)
    assert torch.allclose(kleros.losses.NLLLoss(head, "none")(p, y), per_sample)
    assert torch.allclose(kleros.losses.NLLLoss(head, "sum")(p, y), per_sample.sum())
    assert torch.allclose(kleros.losses.NLLLoss(head)(p, y), per_sample.mean())
    with pytest.raises(ValueError, match="reduction"):
        kleros.losses.NLLLoss(head, "avg")  # type: ignore[arg-type]


def test_mask_removes_nan_targets_and_keeps_gradients_finite() -> None:
    head, raw, y = _setup()
    y = y.clone()
    y[0, 1] = float("nan")
    y[2] = float("nan")
    mask = ~torch.isnan(y)
    loss = kleros.losses.NLLLoss(head)(head(raw), y, mask=mask)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(raw.grad).all()
    p = head(raw)
    lp = head.log_prob(p, torch.nan_to_num(y))
    expected = -(torch.where(mask, lp, 0).sum(-1)).sum() / 4  # divided by samples, not count
    assert torch.allclose(loss, expected)


def test_per_sample_mask() -> None:
    head, raw, y = _setup()
    p = head(raw)
    mask = torch.tensor([True, False, True, False])
    loss = kleros.losses.NLLLoss(head, "none")(p, y, mask=mask)
    assert loss[1] == 0 and loss[3] == 0
    assert torch.allclose(loss[0], head.nll(p, y)[0])


def test_weights_per_sample_and_per_element() -> None:
    head, raw, y = _setup()
    p = head(raw)
    w = torch.tensor([1.0, 2.0, 0.0, 0.5], dtype=torch.float64)
    loss = kleros.losses.NLLLoss(head)(p, y, weight=w)
    assert torch.allclose(loss, (head.nll(p, y) * w).sum() / 4)
    we = torch.ones(4, 2, dtype=torch.float64)
    we[:, 1] = 3
    loss_e = kleros.losses.NLLLoss(head, "none")(p, y, weight=we)
    lp = head.log_prob(p, y)
    assert torch.allclose(loss_e, -(lp[:, 0] + 3 * lp[:, 1]))
    with pytest.raises(ValueError, match="weight must have shape"):
        kleros.losses.NLLLoss(head)(p, y, weight=torch.ones(3))


def test_validate_names_positions() -> None:
    head = kleros.layers.IndependentNormal(event_shape=1)
    p = head(torch.zeros(3, 2))
    y = torch.tensor([[1.0], [float("inf")], [3.0]])
    with pytest.raises(ValueError, match=r"positions \[\(1, 0\)\]"):
        kleros.losses.NLLLoss(head)(p, y)
    # masked out-of-support values are fine, and validate=False skips the check
    kleros.losses.NLLLoss(head)(p, y, mask=torch.isfinite(y))
    assert kleros.losses.NLLLoss(head, validate=False)(p, y) == math.inf


def test_errors() -> None:
    head, raw, y = _setup()
    p = head(raw)
    loss_fn = kleros.losses.NLLLoss(head)
    with pytest.raises(TypeError, match="to_torch"):
        loss_fn(head.to_torch(p), y)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="bool"):
        loss_fn(p, y, mask=torch.ones(4))
    with pytest.raises(ValueError, match="expects y of shape"):
        loss_fn(p, y[:, 0])
    with pytest.raises(TypeError, match="head object"):
        kleros.losses.NLLLoss(nn.Linear(2, 2))  # type: ignore[arg-type]


def test_loss_has_no_state_and_does_not_own_the_head() -> None:
    head, _, _ = _setup()
    loss_fn = kleros.losses.NLLLoss(head)
    assert loss_fn.state_dict() == {} and list(loss_fn.children()) == []
    loss_fn.to(torch.float64)
    assert head.target_loc.dtype == torch.float32
    assert "IndependentNormal(event_shape=2)" in repr(loss_fn)


def _scale_warnings(head, y, mask=None, **kwargs) -> list[str]:
    loss_fn = kleros.losses.NLLLoss(head, **kwargs)
    params = head(torch.zeros(y.shape[0], head.input_size, dtype=torch.float64))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        loss_fn(params, y, mask=mask)
        loss_fn(params, y, mask=mask)  # the check runs once per loss
    return [str(w.message) for w in caught if "standardised units" in str(w.message)]


_G = torch.Generator().manual_seed(0)  # fixed targets for the parametrised cases


@pytest.mark.parametrize(
    ("head", "y", "phrase"),
    [
        (
            kleros.layers.IndependentNormal(event_shape=1),
            2e6 + 3e5 * torch.randn(256, 1, dtype=torch.float64, generator=_G),
            "training is slow",
        ),
        (
            kleros.layers.IndependentNormal(event_shape=1),
            5e4 + torch.randn(256, 1, dtype=torch.float64, generator=_G),
            "a mean of 5e+04",
        ),
        (
            kleros.layers.IndependentNormal(event_shape=2),
            torch.stack(
                [torch.randn(256, generator=_G), 1e-8 * torch.randn(256, generator=_G)], -1
            ).double(),
            "(element 1)",
        ),
        (
            kleros.layers.IndependentGamma(event_shape=1),
            1e-7 + 1e-6 * torch.rand(256, 1, dtype=torch.float64, generator=_G),
            "coarser than the targets",
        ),
    ],
)
def test_warns_once_for_targets_far_from_standardised_units(head, y, phrase) -> None:
    messages = _scale_warnings(head, y)
    assert len(messages) == 1
    assert phrase in messages[0] and "estimate_target_stats_(y_train)" in messages[0]
    if head._scale_only:
        assert "pass target_scale to" in messages[0]


def test_no_scale_warning_when_the_targets_are_standardised() -> None:
    torch.manual_seed(0)
    y = 2e6 + 3e5 * torch.randn(256, 1, dtype=torch.float64)
    head = kleros.layers.IndependentNormal(event_shape=1)
    assert _scale_warnings(head.estimate_target_stats_(y), y) == []
    # Targets near unit scale need no statistics.
    assert _scale_warnings(kleros.layers.IndependentNormal(event_shape=1), 3 * y / y.std()) == []
    # Heads without statistics, constant batches and validate=False are never checked.
    assert _scale_warnings(kleros.layers.IndependentBernoulli(), torch.ones(64)) == []
    assert _scale_warnings(kleros.layers.IndependentPoisson(), torch.zeros(64)) == []
    assert _scale_warnings(kleros.layers.IndependentNormal(), torch.full((64,), 1e9)) == []
    assert _scale_warnings(kleros.layers.IndependentNormal(), 1e9 * y[:, 0], validate=False) == []
    # Too few observed values per element for a batch std.
    assert _scale_warnings(kleros.layers.IndependentNormal(), 1e9 * y[:4, 0]) == []


def test_scale_check_ignores_masked_and_nan_targets() -> None:
    torch.manual_seed(0)
    y = torch.randn(64, 1, dtype=torch.float64)
    y[:8] = 1e12
    y[8:16] = float("nan")
    mask = torch.ones(64, dtype=torch.bool)
    mask[:16] = False
    head = kleros.layers.IndependentNormal(event_shape=1)
    assert _scale_warnings(head, y, mask=mask) == []
    assert len(_scale_warnings(head, y.nan_to_num(0.0))) == 1


def test_scale_check_uses_the_target_transform() -> None:
    torch.manual_seed(0)
    y = torch.exp(torch.randn(256, 1, dtype=torch.float64)) * 1e6  # log y is about 14 +- 1
    assert _scale_warnings(kleros.layers.IndependentLogNormal(event_shape=1), y) == []
    hurdle = kleros.layers.IndependentHurdleGamma(event_shape=1)
    zeros_and_tiny = torch.where(torch.rand(256, 1) < 0.5, 0.0, 1e-7).double()
    assert len(_scale_warnings(hurdle, zeros_and_tiny * (1 + torch.rand(256, 1)))) == 1


def test_scale_check_skips_under_torch_compile(monkeypatch) -> None:
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    y = 1e9 * torch.randn(64, dtype=torch.float64)
    assert _scale_warnings(kleros.layers.IndependentNormal(), y) == []


def test_scale_warning_names_the_calling_line() -> None:
    head = kleros.layers.IndependentNormal()
    loss_fn = kleros.losses.NLLLoss(head)
    with pytest.warns(UserWarning, match="standardised units") as caught:
        loss_fn(head(torch.zeros(64, 2)), 1e6 * torch.randn(64, dtype=torch.float64))
    assert caught[0].filename == __file__  # not torch's nn.Module dispatch


# ---------------------------------------------------------------- CRPSLoss (design 0010)


def _crps_setup(batch=4, **stats):
    head = kleros.layers.IndependentSplineQuantile(event_shape=2, num_knots=5, **stats)
    g = torch.Generator().manual_seed(0)
    raw = torch.randn(batch, head.input_size, dtype=torch.float64, generator=g).requires_grad_()
    y = torch.randn((batch, 2), dtype=torch.float64, generator=g)
    return head, raw, y


def test_crps_loss_reductions() -> None:
    head, raw, y = _crps_setup()
    p = head(raw)
    per_sample = head.crps(p, y).sum(-1)
    assert torch.allclose(kleros.losses.CRPSLoss(head, "none")(p, y), per_sample)
    assert torch.allclose(kleros.losses.CRPSLoss(head, "sum")(p, y), per_sample.sum())
    assert torch.allclose(kleros.losses.CRPSLoss(head)(p, y), per_sample.mean())
    with pytest.raises(ValueError, match="reduction"):
        kleros.losses.CRPSLoss(head, "avg")  # type: ignore[arg-type]


def test_crps_loss_is_in_standardised_units() -> None:
    scale = torch.tensor([2.0, 500.0])
    head, raw, y = _crps_setup(target_loc=torch.tensor([1.0, -300.0]), target_scale=scale)
    p = head(raw)
    y = 1.0 + scale.double() * y
    y[:, 1] -= 301.0
    # Each element divided by its own target_scale; head.crps stays in original units.
    expected = (head.crps(p, y) / scale.double()).sum(-1)
    assert torch.allclose(kleros.losses.CRPSLoss(head, "none")(p, y), expected)
    ratio = (head.crps(p, y)[:, 1] / head.crps(p, y)[:, 0]).detach()
    assert float(ratio.median()) > 20  # in original units the second element dominates


def test_crps_loss_mask_removes_nan_targets_and_keeps_gradients_finite() -> None:
    head, raw, y = _crps_setup()
    y = y.clone()
    y[0, 1] = float("nan")
    y[2] = float("nan")
    mask = ~torch.isnan(y)
    loss = kleros.losses.CRPSLoss(head)(head(raw), y, mask=mask)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(raw.grad).all()
    term = head.crps(head(raw), torch.nan_to_num(y))
    expected = torch.where(mask, term, 0).sum() / 4  # divided by samples, not by the count
    assert torch.allclose(loss, expected)
    per_sample = kleros.losses.CRPSLoss(head, "none")(
        head(raw), y, mask=torch.tensor([False, True, False, True])
    )
    assert per_sample[0] == 0 and per_sample[2] == 0
    assert torch.allclose(per_sample[1], term[1].sum())


def test_crps_loss_weights() -> None:
    head, raw, y = _crps_setup()
    p = head(raw)
    term = head.crps(p, y)
    w = torch.tensor([1.0, 2.0, 0.0, 0.5], dtype=torch.float64)
    assert torch.allclose(kleros.losses.CRPSLoss(head)(p, y, weight=w), (term.sum(-1) * w).mean())
    we = torch.ones(4, 2, dtype=torch.float64)
    we[:, 1] = 3
    loss_e = kleros.losses.CRPSLoss(head, "none")(p, y, weight=we)
    assert torch.allclose(loss_e, term[:, 0] + 3 * term[:, 1])


def test_crps_loss_validates_and_names_itself() -> None:
    head = kleros.layers.IndependentSplineQuantile(event_shape=1, num_knots=3)
    p = head(torch.zeros(3, head.input_size))
    y = torch.tensor([[1.0], [float("inf")], [3.0]])
    with pytest.raises(ValueError, match=r"CRPSLoss found observed targets.*\[\(1, 0\)\]"):
        kleros.losses.CRPSLoss(head)(p, y)
    kleros.losses.CRPSLoss(head)(p, y, mask=torch.isfinite(y))
    assert kleros.losses.CRPSLoss(head, validate=False)(p, y) == math.inf
    with pytest.raises(ValueError, match="CRPSLoss expects y of shape"):
        kleros.losses.CRPSLoss(head)(p, y[:, 0])
    with pytest.raises(TypeError, match=r"CRPSLoss takes the head object, e.g. CRPSLoss\(head\)"):
        kleros.losses.CRPSLoss(nn.Linear(2, 2))  # type: ignore[arg-type]
    loss_fn = kleros.losses.CRPSLoss(head)
    assert loss_fn.state_dict() == {} and list(loss_fn.children()) == []
    assert "IndependentSplineQuantile(event_shape=1, num_knots=3)" in repr(loss_fn)


def test_crps_loss_needs_a_head_with_a_closed_form() -> None:
    with pytest.raises(NotImplementedError, match=r"has none; train it with .*NLLLoss\(head\)"):
        kleros.losses.CRPSLoss(kleros.layers.IndependentJohnsonSU())
    last_layer = kleros.layers.VariationalRegressionNormal(in_features=3)
    with pytest.raises(NotImplementedError, match="ELBOLoss"):
        kleros.losses.CRPSLoss(last_layer)


def test_nll_loss_refuses_a_head_that_the_likelihood_does_not_train() -> None:
    head = kleros.layers.IndependentSplineQuantile()
    with pytest.raises(TypeError, match=r"maximum likelihood does not train.*CRPSLoss\(head\)"):
        kleros.losses.NLLLoss(head)


def test_crps_loss_warns_once_for_targets_far_from_standardised_units() -> None:
    torch.manual_seed(0)
    head = kleros.layers.IndependentSplineQuantile(event_shape=1, num_knots=3)
    y = 2e6 + 3e5 * torch.randn(256, 1, dtype=torch.float64)
    loss_fn = kleros.losses.CRPSLoss(head)
    params = head(torch.zeros(256, head.input_size, dtype=torch.float64))
    with pytest.warns(UserWarning, match=r"^CRPSLoss: the targets.*CRPSLoss\(validate=False\)"):
        loss_fn(params, y)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        loss_fn(params, y)  # the check runs once per loss
        head.estimate_target_stats_(y)
        kleros.losses.CRPSLoss(head)(head(torch.zeros(256, 5, dtype=torch.float64)), y)
