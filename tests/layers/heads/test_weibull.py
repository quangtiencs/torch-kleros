import torch

import kleros


def test_tiny_targets_next_to_a_large_scale_stay_finite() -> None:
    # 2e-43 / 4.5e7 underflows to 0 in float32; log(0) made (k - 1) * log z = +inf.
    head = kleros.layers.IndependentWeibull(event_shape=1)
    p = {"scale": torch.tensor([[4.5e7]]), "concentration": torch.tensor([[0.93]])}
    y = torch.tensor([[2.186e-43]])
    lp = head.log_prob(p, y)
    p64 = {k: v.double() for k, v in p.items()}
    want = torch.distributions.Weibull(p64["scale"], p64["concentration"]).log_prob(y.double())
    torch.testing.assert_close(lp.double(), want, rtol=1e-5, atol=0)
    assert head.cdf(p, y).item() >= 0


def test_quantiles_do_not_overflow_before_the_scale() -> None:
    # (-log(1 - q)) ** (1 / concentration) overflows float32 at concentration 0.009, while
    # scale times it is still a float32 number.
    for head in (kleros.layers.IndependentWeibull(),):
        p32 = {"scale": torch.tensor([0.0743]), "concentration": torch.tensor([0.00916])}
        p64 = {k: v.double() for k, v in p32.items()}
        q32 = head.quantiles(p32, (0.5, 0.9))[0]
        assert torch.isfinite(q32).all()
        torch.testing.assert_close(
            q32.double(), head.quantiles(p64, (0.5, 0.9))[0], rtol=1e-3, atol=0
        )


def test_log_ratio_gradient_is_finite_where_the_ratio_is_not() -> None:
    """The heads built on _log_ratio keep finite gradients at y / scale out of range.

    A ratio that overflows float32 used to pass 0 * inf = NaN to the gradient of
    ``scale``, and a ratio of 1e-16 an infinite one through ``1 / ratio``, although the
    gradient itself is finite (design 0031).
    """
    y = torch.tensor([[1.2e-38], [3.4e38], [1.7e-15], [1.0]])
    heads = (
        (kleros.layers.IndependentWeibull(event_shape=1), {}),
        (kleros.layers.IndependentLogLogistic(event_shape=1), {}),
        (kleros.layers.IndependentDagum(event_shape=1), {"shape": 1e3}),
    )
    for head, extra in heads:
        scale = torch.full((4, 1), 0.8, requires_grad=True)
        p = {"scale": scale, "concentration": torch.full((4, 1), 0.9)}
        p.update({k: torch.full((4, 1), v) for k, v in extra.items()})
        if isinstance(head, kleros.layers.IndependentDagum):
            p["concentration"] = torch.tensor([[0.9], [0.9], [1e16], [0.9]])
        lp = head.log_prob(p, y)
        finite = torch.isfinite(lp)
        (grad,) = torch.autograd.grad(torch.where(finite, lp, 0.0).sum(), scale)
        assert torch.isfinite(grad).all(), (type(head).__name__, grad.flatten().tolist())
    # The value is still the log of the ratio, accurate near 1.
    s = torch.tensor([3.0], dtype=torch.float64)
    yy = s * (1 + 1e-12)
    got = kleros.layers.IndependentWeibull._log_ratio(yy, s)
    torch.testing.assert_close(got, torch.log1p(torch.tensor([1e-12], dtype=torch.float64)))
