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
