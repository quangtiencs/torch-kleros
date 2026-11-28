import pytest
import torch

import kleros


def _params(batch: int = 5, e: int = 4, spread: float = 2.0) -> dict[str, torch.Tensor]:
    head = kleros.layers.Dirichlet(event_shape=e)
    g = torch.Generator().manual_seed(0)
    return head(torch.randn(batch, e, generator=g, dtype=torch.float64) * spread)


def test_masked_loss_uses_the_aggregation_property() -> None:
    head = kleros.layers.Dirichlet(event_shape=4)
    p = _params()
    a = p["concentration"]
    torch.manual_seed(0)
    y = torch.distributions.Dirichlet(a).sample()
    mask = torch.tensor([True, False, True, False]).expand(5, 4)
    loss = kleros.losses.NLLLoss(head, reduction="none")(
        p, y.masked_fill(~mask, float("nan")), mask=mask
    )
    agg = torch.distributions.Dirichlet(torch.stack([a[:, 0], a[:, 2], a[:, 1] + a[:, 3]], -1))
    rest = 1 - y[:, 0] - y[:, 2]
    torch.testing.assert_close(loss, -agg.log_prob(torch.stack([y[:, 0], y[:, 2], rest], -1)))


def test_large_concentrations_in_float32() -> None:
    # The lgamma terms are about 1e6 here; the centred form keeps the result accurate.
    head = kleros.layers.Dirichlet(event_shape=3)
    alpha = torch.tensor([[2e5, 3e5, 5e5]])
    y = torch.tensor([[0.2001, 0.2999, 0.5]])
    got = head.log_prob({"concentration": alpha}, y)
    want = torch.distributions.Dirichlet(alpha.double()).log_prob(y.double())
    torch.testing.assert_close(got.double(), want, rtol=1e-5, atol=1e-2)


def test_out_of_support() -> None:
    head = kleros.layers.Dirichlet(event_shape=3)
    p = {"concentration": torch.ones(3, 3)}
    y = torch.tensor([[0.2, 0.3, 0.6], [0.0, 0.5, 0.5], [0.2, 0.3, 0.5]])
    lp = head.log_prob(p, y)
    assert lp[0] == -torch.inf and lp[1] == -torch.inf and torch.isfinite(lp[2])
    with pytest.raises(ValueError, match="support"):
        kleros.losses.NLLLoss(head)(p, y)


def test_stick_breaking_matches_the_moments() -> None:
    head = kleros.layers.Dirichlet(event_shape=4)
    p = _params(batch=2)
    n = 40_000
    noise = head.base_noise(p, (n,), generator=torch.Generator().manual_seed(1))
    assert noise.shape == (n, 2, 3)
    s = head.transform_noise(p, noise)
    torch.testing.assert_close(s.sum(-1), torch.ones(n, 2, dtype=torch.float64))
    sd = head.stddev(p)
    tol = 5 * sd / n**0.5
    assert ((s.mean(0) - head.mean(p)).abs() < tol).all()
    assert ((s.std(0) - sd).abs() < 5 * sd / (2 * n) ** 0.5 + 1e-3).all()


def test_small_concentrations_do_not_underflow() -> None:
    # Shares of Dirichlet(0.05) go down to about 1e-100: float64 holds them, and the
    # samplers must not round them to 0 on the way (gamma draws in log space).
    head = kleros.layers.Dirichlet(event_shape=3)
    p = {"concentration": torch.full((1, 3), 0.05, dtype=torch.float64)}
    g = torch.Generator().manual_seed(0)
    s = head.sample(p, (1000,), generator=g)
    many = {"concentration": p["concentration"].expand(1000, 3)}
    assert (s > 0).all() and torch.isfinite(head.log_prob(many, s[:, 0])).all()
    s = head.transform_noise(p, head.base_noise(p, (1000,), generator=g))
    ones = torch.ones(1000, 1, dtype=torch.float64)
    assert (s >= 0).all() and torch.allclose(s.sum(-1), ones)


def test_extreme_parameters_stay_finite_in_float32() -> None:
    head = kleros.layers.Dirichlet(event_shape=3)
    g = torch.Generator().manual_seed(3)
    raw = (torch.randn(64, 3, generator=g) * 30).requires_grad_()
    # Valid compositions: samples of the extreme distributions round to exact 0 in float32.
    y = torch.distributions.Dirichlet(torch.ones(64, 3)).sample()
    for mask in (None, torch.rand(64, 3, generator=g) > 0.3):
        loss = kleros.losses.NLLLoss(head)(head(raw), y, mask=mask)
        (grad,) = torch.autograd.grad(loss, raw)
        assert torch.isfinite(loss) and torch.isfinite(grad).all()


def test_leading_event_dims_are_independent_compositions() -> None:
    head = kleros.layers.Dirichlet(event_shape=(2, 3))
    p = head(torch.randn(4, head.input_size, dtype=torch.float64))
    y = torch.distributions.Dirichlet(p["concentration"]).sample()
    assert head.log_prob(p, y).shape == (4, 2)
    assert head.base_noise(p, (5,)).shape == (5, 4, 2, 2)
    nll = kleros.losses.NLLLoss(head, reduction="none")(p, y)
    torch.testing.assert_close(nll, -head.to_torch(p).log_prob(y))


def test_event_shape_must_end_in_two_shares() -> None:
    for bad in (1, (3, 1), ()):
        with pytest.raises(ValueError, match="E >= 2 shares"):
            kleros.layers.Dirichlet(event_shape=bad)


def test_gradient_stays_finite_for_subnormal_shares() -> None:
    # A share of 2e-44 is in the support (float32 keeps subnormals); the derivative
    # 1 / (y * total) of the centred term used to overflow to -inf.
    head = kleros.layers.Dirichlet(event_shape=3)
    raw = torch.tensor([[1.0, -3.8, -0.4]], requires_grad=True)
    y = torch.tensor([[0.8823, 1.8217e-44, 0.1177]])
    loss = kleros.losses.NLLLoss(head)(head(raw), y)
    (grad,) = torch.autograd.grad(loss, raw)
    assert torch.isfinite(loss) and torch.isfinite(grad).all()
    p64 = {"concentration": head(raw.double())["concentration"].detach()}
    want = torch.distributions.Dirichlet(p64["concentration"]).log_prob(y.double())
    torch.testing.assert_close(head.log_prob(p64, y.double()), want)
