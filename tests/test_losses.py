import math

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
