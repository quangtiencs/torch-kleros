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
        "lower_cholesky",
        "unit_vector",
        "probit_logits",
        "cloglog_logits",
        "cauchit_logits",
    )
    for name in kleros.constraints.names():
        assert kleros.constraints.get(name).name == name
    with pytest.raises(ValueError, match="unknown constraint 'nope'"):
        kleros.constraints.get("nope")


# Structured constraints have their own tests below.
@pytest.mark.parametrize(
    "name", [n for n in kleros.constraints.names() if n not in ("lower_cholesky", "unit_vector")]
)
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


@pytest.mark.parametrize("name", ["probit_logits", "cloglog_logits", "cauchit_logits"])
def test_binary_link_constraints(name: str) -> None:
    from scipy import stats

    c = kleros.constraints.get(name)
    raw = torch.tensor([-25.0, -5.0, -1.0, -0.2, 0.0, 0.2, 1.0, 5.0, 25.0], dtype=torch.float64)
    logits = c.forward(raw, min_positive=1e-6)
    probs = torch.sigmoid(logits)
    x = raw.numpy()
    if name == "probit_logits":
        want = torch.as_tensor(stats.norm.cdf(x), dtype=torch.float64)
    elif name == "cloglog_logits":
        want = -torch.expm1(-torch.exp(raw))
    else:
        want = torch.as_tensor(stats.cauchy.cdf(x), dtype=torch.float64)
    torch.testing.assert_close(probs, want, rtol=1e-6, atol=0)
    # Inverse from probabilities and from logits both recover raw.
    p_mid = torch.tensor([1e-6, 0.1, 0.5, 0.9, 1 - 1e-6], dtype=torch.float64)
    torch.testing.assert_close(
        torch.sigmoid(c.forward(c.inverse_probs(p_mid), 1e-6)), p_mid, rtol=1e-9, atol=0
    )
    for bad in (0.0, 1.0, -0.1, 1.5):
        with pytest.raises(ValueError, match="strictly between 0 and 1"):
            c.inverse_probs(torch.tensor([bad]))
    with pytest.raises(ValueError, match="finite"):
        c.inverse(torch.tensor([float("nan")]), 1e-6)
    # Extreme raw values stay finite with finite gradients in float32.
    extreme = torch.tensor([-120.0, -40.0, 0.0, 40.0, 120.0], requires_grad=True)
    out = c.forward(extreme, min_positive=1e-6)
    assert torch.isfinite(out).all()
    (grad,) = torch.autograd.grad(out.sum(), extreme)
    assert torch.isfinite(grad).all()


def test_unit_interval_stays_inside() -> None:
    c = kleros.constraints.get("unit_interval")
    v = c.forward(torch.tensor([-1e4, 0.0, 1e4]), min_positive=1e-6)
    assert v[0] == pytest.approx(1e-6) and v[1] == pytest.approx(0.5) and v[2] < 1
    with pytest.raises(ValueError, match="clip"):
        c.inverse(torch.tensor([0.0]), min_positive=1e-6)


def test_lower_cholesky_layout_and_round_trip() -> None:
    c = kleros.constraints.get("lower_cholesky")
    assert c.raw_size((3, 3)) == 6 and c.raw_size((2, 4, 4)) == 20
    raw = torch.randn(5, 6, dtype=torch.float64)
    m = c.unflatten(raw, (3, 3))
    # Row by row in torch.tril_indices order: [L00, L10, L11, L20, L21, L22].
    assert torch.equal(m[:, 1, 0], raw[:, 1]) and torch.equal(m[:, 2, 1], raw[:, 4])
    assert torch.all(torch.triu(m, 1) == 0)
    value = c.forward(m, min_positive=1e-6)
    assert torch.all(torch.diagonal(value, dim1=-2, dim2=-1) > 1e-6)
    back = torch.stack([c.flatten(c.inverse(v, 1e-6), (3, 3)) for v in value])
    torch.testing.assert_close(back, raw)
    with pytest.raises(ValueError, match="cholesky"):
        c.inverse(torch.ones(3, 3), 1e-6)


def test_unit_vector_normalises_the_last_axis() -> None:
    c = kleros.constraints.get("unit_vector")
    assert c.raw_size((2, 3)) == 6
    raw = torch.tensor([[3.0, 4.0], [1e30, -1e30], [1e-30, 0.0], [-2.0, 0.0]])
    v = c.forward(raw, min_positive=1e-6)  # no overflow above 1e19, no underflow below
    torch.testing.assert_close(v.norm(dim=-1), torch.ones(4))
    torch.testing.assert_close(v[0], torch.tensor([0.6, 0.8]))
    torch.testing.assert_close(v[2], torch.tensor([1.0, 0.0]))
    assert not torch.isnan(c.forward(torch.zeros(2, 3), 1e-6)).any()
    unit = c.forward(torch.randn(5, 4, dtype=torch.float64), 1e-6)
    # init_bias_ writes a unit vector itself into the bias: forward gives it back.
    torch.testing.assert_close(c.forward(c.inverse(unit, 1e-6), 1e-6), unit)
    with pytest.raises(ValueError, match="unit vectors along the last axis"):
        c.inverse(torch.tensor([1.0, 1.0]), 1e-6)
