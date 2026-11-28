import torch

import kleros


def test_subnormal_targets_keep_a_finite_density() -> None:
    # 1.4e-45 / 4.18 underflows to 0 in float32, and log(0) made the density -inf; the
    # hurdle gamma head shares this density for its positive part.
    head = kleros.layers.IndependentGamma(event_shape=1)
    raw = torch.tensor([[-6.7, 1.0], [0.5, 0.0], [4.0, -7.0]], requires_grad=True)
    p = head(raw)
    y = torch.tensor([[1.4e-45], [1e-40], [1e-30]])
    lp = head.log_prob(p, y)
    p64 = {k: v.detach().double() for k, v in p.items()}
    want = torch.distributions.Gamma(p64["concentration"], 1 / p64["scale"]).log_prob(y.double())
    torch.testing.assert_close(lp.detach().double(), want, rtol=1e-5, atol=0)
    lp.sum().backward()
    assert raw.grad is not None and torch.isfinite(raw.grad).all()
    hurdle = kleros.layers.IndependentHurdleGamma(event_shape=1)
    gate = {"gate_logits": torch.zeros(3, 1), **p64}
    assert torch.isfinite(hurdle.log_prob({k: v.float() for k, v in gate.items()}, y)).all()
