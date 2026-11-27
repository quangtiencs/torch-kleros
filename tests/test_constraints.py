import pytest
import torch

import kleros


def test_names_and_get() -> None:
    assert kleros.constraints.names() == (
        "real",
        "positive",
        "logits_softmax",
        "logits_sigmoid",
        "positive_exp",
        "unit_interval",
    )
    for name in kleros.constraints.names():
        assert kleros.constraints.get(name).name == name
    with pytest.raises(ValueError, match="unknown constraint 'nope'"):
        kleros.constraints.get("nope")


@pytest.mark.parametrize("name", kleros.constraints.names())
def test_round_trip(name: str) -> None:
    c = kleros.constraints.get(name)
    raw = torch.linspace(-30, 30, 101, dtype=torch.float64)
    value = c.forward(raw, min_positive=1e-6)
    back = c.inverse(value, min_positive=1e-6)
    # softplus saturates to min_positive far below zero, so compare where it is invertible
    # Floors make the positive and unit-interval maps flat far out; compare where invertible.
    keep = raw.abs() < 12 if name in ("positive", "positive_exp", "unit_interval") else slice(None)
    torch.testing.assert_close(back[keep], raw[keep], rtol=1e-9, atol=1e-9)


def test_positive_forward_floor_and_large_values() -> None:
    c = kleros.constraints.get("positive")
    v = c.forward(torch.tensor([-1e4, 0.0, 1e4]), min_positive=1e-3)
    assert v[0] == pytest.approx(1e-3) and v[2] == pytest.approx(1e4)


def test_positive_inverse_rejects_values_at_the_floor() -> None:
    c = kleros.constraints.get("positive")
    with pytest.raises(ValueError, match="> min_positive"):
        c.inverse(torch.tensor([1e-6]), min_positive=1e-6)
    with pytest.raises(ValueError, match="> min_positive"):
        c.inverse(torch.tensor([float("inf")]), min_positive=1e-6)


def test_real_inverse_rejects_non_finite() -> None:
    with pytest.raises(ValueError, match="finite"):
        kleros.constraints.get("real").inverse(torch.tensor([float("nan")]), 1e-6)


def test_logits_from_probs() -> None:
    c = kleros.constraints.get("logits_softmax")
    probs = torch.tensor([[0.2, 0.3, 0.5]], dtype=torch.float64)
    torch.testing.assert_close(torch.softmax(c.inverse_probs(probs), -1), probs)
    with pytest.raises(ValueError, match="> 0"):
        c.inverse_probs(torch.tensor([0.0, 1.0]))
    with pytest.raises(ValueError, match="sum to 1"):
        c.inverse_probs(torch.tensor([0.2, 0.2]))


def test_positive_exp_is_a_capped_log_link() -> None:
    c = kleros.constraints.get("positive_exp")
    v = c.forward(torch.tensor([-200.0, 0.0, 2.0, 1e4]), min_positive=1e-6)
    assert torch.isfinite(v).all() and v[0] == pytest.approx(1e-6)
    assert v[1] == pytest.approx(1.0) and v[2] == pytest.approx(7.389056, rel=1e-6)
    with pytest.raises(ValueError, match="> min_positive"):
        c.inverse(torch.tensor([0.0]), min_positive=1e-6)


def test_logits_sigmoid_from_probs() -> None:
    c = kleros.constraints.get("logits_sigmoid")
    probs = torch.tensor([1e-6, 0.3, 0.999], dtype=torch.float64)
    torch.testing.assert_close(torch.sigmoid(c.inverse_probs(probs)), probs)
    for bad in (0.0, 1.0, 1.5):
        with pytest.raises(ValueError, match="strictly between 0 and 1"):
            c.inverse_probs(torch.tensor([bad]))


def test_unit_interval_stays_inside() -> None:
    c = kleros.constraints.get("unit_interval")
    v = c.forward(torch.tensor([-1e4, 0.0, 1e4]), min_positive=1e-6)
    assert v[0] == pytest.approx(1e-6) and v[1] == pytest.approx(0.5) and v[2] < 1
    with pytest.raises(ValueError, match="clip"):
        c.inverse(torch.tensor([0.0]), min_positive=1e-6)
