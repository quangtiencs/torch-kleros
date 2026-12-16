"""Tests specific to IndependentBernoulli: link functions and closed-form CRPS."""

import pytest
import torch
import torch.nn as nn
from scipy import special, stats

import kleros

LINKS = ("logit", "probit", "cloglog", "cauchit")


def test_unknown_link_raises() -> None:
    with pytest.raises(ValueError, match="IndependentBernoulli link must be one of"):
        kleros.layers.IndependentBernoulli(link="identity")  # type: ignore[arg-type]


@pytest.mark.parametrize("link", LINKS)
def test_link_probabilities_match_scipy(link: str) -> None:
    head = kleros.layers.IndependentBernoulli(event_shape=1, link=link)
    raw = torch.tensor([[-8.0], [-2.5], [-0.5], [0.0], [0.5], [2.5], [8.0]], dtype=torch.float64)
    p = head(raw)
    probs = head.mean(p)
    x = raw.numpy()
    if link == "logit":
        want = special.expit(x)
    elif link == "probit":
        want = stats.norm.cdf(x)
    elif link == "cloglog":
        want = -torch.expm1(-torch.exp(raw)).numpy()
    else:
        want = stats.cauchy.cdf(x)
    torch.testing.assert_close(probs, torch.as_tensor(want, dtype=torch.float64), rtol=1e-6, atol=0)


@pytest.mark.parametrize("link", LINKS)
def test_init_bias_with_probs_and_logits(link: str) -> None:
    head = kleros.layers.IndependentBernoulli(event_shape=2, link=link)
    proj = nn.Linear(4, head.input_size)

    target_probs = torch.tensor([0.15, 0.85])
    head.init_bias_(proj, zero_weight=True, probs=target_probs)
    got_probs = head.mean(head(proj(torch.randn(5, 4))))
    torch.testing.assert_close(got_probs, target_probs.expand(5, 2), rtol=1e-4, atol=1e-5)

    target_logits = torch.tensor([-2.0, 1.5])
    head.init_bias_(proj, zero_weight=True, logits=target_logits)
    got_logits = head(proj(torch.randn(5, 4)))["logits"]
    torch.testing.assert_close(got_logits, target_logits.expand(5, 2), rtol=1e-4, atol=1e-5)

    with pytest.raises(ValueError, match="both 'logits' and its probs alias"):
        head.init_bias_(proj, logits=0.0, probs=0.5)
    for bad in (0.0, 1.0, -0.1, 1.5):
        with pytest.raises(ValueError, match="strictly between 0 and 1"):
            head.init_bias_(proj, probs=bad)
    with pytest.raises(ValueError, match="finite"):
        head.init_bias_(proj, logits=float("nan"))


@pytest.mark.parametrize("link", ("probit", "cloglog", "cauchit"))
def test_link_round_trip_and_extreme_raw_values(link: str) -> None:
    head = kleros.layers.IndependentBernoulli(event_shape=1, link=link)
    proj = nn.Linear(2, 1)
    # Exact round-trip in float64 from raw through logits and back via init_bias_.
    raw = torch.linspace(-30, 30, 61, dtype=torch.float64)[:, None]
    logits = head(raw)["logits"]
    proj64 = nn.Linear(2, 1, dtype=torch.float64)
    for r, lval in zip(raw[:, 0], logits[:, 0], strict=True):
        head.init_bias_(proj64, zero_weight=True, logits=lval)
        torch.testing.assert_close(proj64.bias[0].detach(), r, rtol=1e-9, atol=1e-9)
    # Extreme raw values stay finite with finite gradients in float32.
    extreme = torch.tensor([[-120.0], [-40.0], [0.0], [40.0], [120.0]], requires_grad=True)
    out = head(extreme)["logits"]
    assert torch.isfinite(out).all()
    (grad,) = torch.autograd.grad(out.sum(), extreme)
    assert torch.isfinite(grad).all()
    # Unreachable logits (cauchit overflows float64 cotangent beyond |logits| ~ 710) raise
    # without mutating proj.
    if link == "cauchit":
        before = proj.bias.detach().clone()
        with pytest.raises(ValueError, match=r"got values in \[800, 800\]; pass logits closer"):
            head.init_bias_(proj, logits=800.0)
        assert torch.equal(proj.bias.detach(), before)


@pytest.mark.parametrize("link", ("probit", "cloglog", "cauchit"))
def test_link_gradient_is_exact_at_the_branch_points(link: str) -> None:
    # The links switch formulas at 0 (cloglog) and at +-1 (cauchit); a clamp there would
    # zero the gradient at the switch itself.
    head = kleros.layers.IndependentBernoulli(event_shape=1, link=link).double()
    raw = torch.tensor([[-1.0], [0.0], [1.0], [-1e-3], [1e-3]], dtype=torch.float64)
    (grad,) = torch.autograd.grad(head(raw.requires_grad_())["logits"].sum(), raw)
    step = 1e-6
    with torch.no_grad():
        want = (head(raw + step)["logits"] - head(raw - step)["logits"]) / (2 * step)
    torch.testing.assert_close(grad, want, rtol=1e-6, atol=0)


@pytest.mark.parametrize("link", LINKS)
@pytest.mark.parametrize("probs", (0.25, 0.75, 0.6321205588285577))
def test_training_starts_from_init_bias_at_every_base_rate(link: str, probs: float) -> None:
    # 1/4 and 3/4 put the cauchit raw output at +-1, 1 - 1/e the cloglog one at 0.
    torch.manual_seed(0)
    head = kleros.layers.IndependentBernoulli(event_shape=1, link=link)
    proj = nn.Linear(4, head.input_size)
    head.init_bias_(proj, zero_weight=True, probs=probs)
    y = torch.bernoulli(torch.full((64, 1), 0.3))
    kleros.losses.NLLLoss(head)(head(proj(torch.randn(64, 4))), y).backward()
    assert proj.bias.grad is not None and proj.bias.grad.abs().item() > 1e-3


def test_crps_is_brier_score_and_accepts_int_and_bool_targets() -> None:
    head = kleros.layers.IndependentBernoulli(event_shape=3)
    raw = torch.tensor([[-3.0, 0.0, 2.5], [4.0, -0.5, 1.0]], dtype=torch.float64)
    p = head(raw)
    probs = head.mean(p)
    y_float = torch.tensor([[0.0, 1.0, 0.0], [1.0, 0.0, 1.0]], dtype=torch.float64)
    want = (y_float - probs) ** 2
    torch.testing.assert_close(head.crps(p, y_float), want, rtol=1e-12, atol=0)
    torch.testing.assert_close(head.crps(p, y_float.long()), want, rtol=1e-12, atol=0)
    torch.testing.assert_close(head.crps(p, y_float.bool()), want, rtol=1e-12, atol=0)


def test_crps_keeps_relative_accuracy_for_rare_events() -> None:
    """In float32, (1 - sigmoid(20))^2 rounds to 0; -2 softplus keeps its digits."""
    head = kleros.layers.IndependentBernoulli()
    logits = torch.tensor([-20.0, 20.0], dtype=torch.float32)
    p = {"logits": logits}
    # At logits = -20 with y = 0, score is p^2 = exp(-40); at +20 with y = 1, (1 - p)^2 = exp(-40).
    y = torch.tensor([0.0, 1.0], dtype=torch.float32)
    got = head.crps(p, y)
    want = head.crps({"logits": logits.double()}, y.double()).float()
    assert (got > 0).all()
    torch.testing.assert_close(got, want, rtol=1e-5, atol=0)


def test_crps_linear_inside_unit_interval_and_distance_outside() -> None:
    head = kleros.layers.IndependentBernoulli()
    p = {"logits": torch.tensor([-1.2, 0.0, 2.3], dtype=torch.float64)}
    prob = head.mean(p)
    y_mid = torch.tensor([0.25, 0.5, 0.75], dtype=torch.float64)
    want_mid = y_mid * (1 - prob) ** 2 + (1 - y_mid) * prob**2
    torch.testing.assert_close(head.crps(p, y_mid), want_mid, rtol=1e-12, atol=0)

    y_low = torch.tensor([-0.5, -2.0, -10.0], dtype=torch.float64)
    torch.testing.assert_close(head.crps(p, y_low), prob**2 - y_low, rtol=1e-12, atol=0)

    y_high = torch.tensor([1.5, 3.0, 11.0], dtype=torch.float64)
    torch.testing.assert_close(
        head.crps(p, y_high), (1 - prob) ** 2 + (y_high - 1), rtol=1e-12, atol=0
    )


@pytest.mark.parametrize("link", LINKS)
def test_constructor_kwargs_and_repr_record_link(link: str) -> None:
    head = kleros.layers.IndependentBernoulli(event_shape=2, link=link)
    assert head._constructor_kwargs() == {"event_shape": [2], "link": link, "temperature": 1.0}
    if link == "logit":
        assert "link=" not in repr(head)
    else:
        assert f"link={link!r}" in repr(head)


@pytest.mark.parametrize("link", LINKS)
def test_crps_loss_trains_every_link(link: str) -> None:
    torch.manual_seed(0)
    head = kleros.layers.IndependentBernoulli(event_shape=1, link=link)
    proj = nn.Linear(4, head.input_size)
    x = torch.randn(32, 4)
    y = torch.bernoulli(torch.full((32, 1), 0.3))
    loss = kleros.losses.CRPSLoss(head)(head(proj(x)), y)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(proj.weight.grad).all()
