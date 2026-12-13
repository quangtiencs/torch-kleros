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


def test_quantiles_reach_the_accuracy_of_the_cdf() -> None:
    """Six Newton steps from Wilson-Hilferty, float64, shapes 0.05 to 299 (design 0009, D3)."""
    import numpy as np
    from scipy import special

    rng = np.random.default_rng(0)
    k = np.exp(rng.uniform(np.log(0.05), np.log(299.0), 20_000))
    q = rng.uniform(1e-4, 1 - 1e-4, k.size)
    head = kleros.layers.IndependentGamma()
    p = {"concentration": torch.tensor(k), "scale": torch.ones(k.size, dtype=torch.float64)}
    y = head._quantile_at(p, torch.tensor(q)[:, None])[:, 0].numpy()
    assert np.max(np.abs(special.gammainc(k, y) - q)) <= 1e-11


def test_upper_quantiles_of_small_shapes_converge() -> None:
    """Shapes 1e-3 to 1 above the median: the right-tail start (design 0024, Q3).

    From Wilson-Hilferty alone, six steps left the tail 1e-4 off in relative terms at
    ``k = 0.0126``, ``q = 0.9999``.
    """
    import numpy as np
    from scipy import special

    rng = np.random.default_rng(1)
    k = np.exp(rng.uniform(np.log(1e-3), 0.0, 20_000))
    q = rng.uniform(0.5, 1 - 1e-4, k.size)
    head = kleros.layers.IndependentGamma()
    p = {"concentration": torch.tensor(k), "scale": torch.ones(k.size, dtype=torch.float64)}
    y = head._quantile_at(p, torch.tensor(q)[:, None])[:, 0].numpy()
    tail = 1 - q
    assert np.max(np.abs(special.gammaincc(k, y) - tail) / tail) <= 1e-7
