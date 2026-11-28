import mpmath as mp
import torch

import kleros


def test_density_stays_finite_far_in_the_tails() -> None:
    # (y - loc) / scale overflows float32 at y = 3.4e38, while the log density is about -96.
    head = kleros.layers.IndependentJohnsonSU()
    raw = torch.tensor([[0.0, -3.0, 0.5, -4.0], [1.0, 2.0, -1.0, 0.0]], requires_grad=True)
    p = head(raw)
    for y in (3.4e38, -3.4e38, 1e20, 5.0):
        lp = head.log_prob(p, torch.full((2,), y))
        for i in range(2):
            loc, sc, g, d = (
                float(p[k][i].detach()) for k in ("loc", "scale", "skewness", "tailweight")
            )
            z = (mp.mpf(y) - loc) / sc
            want = (
                mp.log(d) - mp.log(sc) - mp.log(mp.sqrt(2 * mp.pi))
                - mp.log(1 + z * z) / 2 - (g + d * mp.asinh(z)) ** 2 / 2
            )  # fmt: skip
            assert abs(float(lp[i].detach()) - float(want)) <= 1e-5 * (1 + abs(float(want)))
        (grad,) = torch.autograd.grad(lp.sum(), raw, retain_graph=True)
        assert torch.isfinite(grad).all()
