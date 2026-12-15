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


def test_quantiles_and_samples_do_not_overflow_before_the_scale() -> None:
    # sinh((z - gamma) / delta) overflows float32 for a small tailweight, while the
    # quantile, scale times it, is still a float32 number.
    head = kleros.layers.IndependentJohnsonSU()
    params = {"loc": -1.28, "scale": 0.0623, "skewness": -4.09, "tailweight": 0.0196}
    levels = (0.001, 0.01)  # quantiles of about 1e36 and 4e37
    p32 = {k: torch.tensor([v]) for k, v in params.items()}
    p64 = {k: v.double() for k, v in p32.items()}
    q32, q64 = head.quantiles(p32, levels)[0], head.quantiles(p64, levels)[0]
    assert torch.isfinite(q32).all()
    torch.testing.assert_close(q32.double(), q64, rtol=1e-4, atol=0)
    noise = torch.tensor([[-3.09], [-2.33]])
    s32 = head.transform_noise(p32, noise)
    torch.testing.assert_close(
        s32.double(), head.transform_noise(p64, noise.double()), rtol=1e-4, atol=0
    )


def _moments_mpmath(skewness: float, tailweight: float, scale: float) -> tuple[float, float]:
    mp.mp.dps = 50
    g, d, s = mp.mpf(skewness), mp.mpf(tailweight), mp.mpf(scale)
    w = mp.exp(1 / d**2)
    mean = 0.5 - s * mp.sqrt(w) * mp.sinh(g / d)
    var = s**2 * (w - 1) * (w * mp.cosh(2 * g / d) + 1) / 2
    return float(mean), float(mp.sqrt(var))


def test_moments_overflow_only_beyond_the_float_range() -> None:
    # The variance was formed before its square root, and sqrt(w) before sinh: the
    # float32 stddev was inf from tailweight 0.149 (1e19), the mean NaN at zero skewness.
    head = kleros.layers.IndependentJohnsonSU()
    for dtype, rtol in ((torch.float32, 2e-5), (torch.float64, 1e-12)):
        big = torch.finfo(dtype).max
        for tailweight in (0.03, 0.08, 0.107, 0.12, 0.149, 0.2, 1.0, 50.0):
            for skewness in (0.0, 0.3, -2.0):
                for scale in (1e-3, 1.0, 1e3):
                    values = {"loc": 0.5, "scale": scale, "skewness": skewness}
                    p = {k: torch.tensor([v], dtype=dtype) for k, v in values.items()}
                    p["tailweight"] = torch.tensor([tailweight], dtype=dtype)
                    mean, sd = _moments_mpmath(skewness, tailweight, scale)
                    for got, want in ((head.mean(p), mean), (head.stddev(p), sd)):
                        got = float(got)
                        if abs(want) > big:
                            assert abs(got) == float("inf")
                        else:
                            assert abs(got - want) <= rtol * max(abs(want), 0.5), (got, want)
