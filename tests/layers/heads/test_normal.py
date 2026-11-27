import torch
from scipy import special

import kleros


def test_cdf_keeps_relative_accuracy_in_the_lower_tail() -> None:
    head = kleros.layers.IndependentNormal()
    for dtype, y in ((torch.float32, [-6.0, -10.0, -12.0]), (torch.float64, [-15.0, -30.0])):
        y = torch.tensor(y, dtype=dtype)
        p = {"loc": torch.zeros_like(y), "scale": torch.ones_like(y)}
        ref = torch.as_tensor(special.ndtr(y.double().numpy()))
        assert torch.allclose(head.cdf(p, y).double(), ref, rtol=1e-6, atol=0)


def test_mixture_and_lognormal_cdfs_share_the_accurate_tail() -> None:
    mix = kleros.layers.IndependentMixtureNormal(num_components=2)
    p = {"logits": torch.zeros(1, 2), "loc": torch.zeros(1, 2), "scale": torch.ones(1, 2)}
    assert torch.allclose(mix.cdf(p, torch.tensor([-10.0])), torch.tensor([7.6199e-24]), rtol=1e-4)
    logn = kleros.layers.IndependentLogNormal()
    q = {"loc": torch.zeros(1), "scale": torch.ones(1)}
    got = logn.cdf(q, torch.tensor([float(torch.exp(torch.tensor(-10.0)))]))
    assert torch.allclose(got, torch.tensor([7.6199e-24]), rtol=1e-4)
