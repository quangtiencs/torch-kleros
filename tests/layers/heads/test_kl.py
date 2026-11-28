"""KL divergences: float32 accuracy of the centred formulas, against mpmath."""

import math

import mpmath
import numpy as np
import pytest
import torch
from scipy import integrate, stats

import kleros

mpmath.mp.dps = 40
F32 = torch.float32


def _gamma_kl(a1, t1, a2, t2):
    a1, t1, a2, t2 = (mpmath.mpf(float(v)) for v in (a1, t1, a2, t2))
    return (
        (a1 - a2) * mpmath.digamma(a1)
        - mpmath.loggamma(a1)
        + mpmath.loggamma(a2)
        + a2 * (mpmath.log(t2) - mpmath.log(t1))
        + a1 * (t1 - t2) / t2
    )


def _dirichlet_kl(a, b):
    a, b = [mpmath.mpf(float(v)) for v in a], [mpmath.mpf(float(v)) for v in b]
    a0, b0 = sum(a), sum(b)
    out = mpmath.loggamma(a0) - mpmath.loggamma(b0)
    for ai, bi in zip(a, b, strict=True):
        out += (
            mpmath.loggamma(bi)
            - mpmath.loggamma(ai)
            + (ai - bi) * (mpmath.digamma(ai) - mpmath.digamma(a0))
        )
    return out


@pytest.mark.parametrize("a", [1e-2, 1.0, 1e3, 1e5, 1e7])
def test_gamma_kl_float32_is_accurate_at_large_concentrations(a: float) -> None:
    head = kleros.layers.IndependentGamma()
    a2 = a * (1 + 1 / math.sqrt(a + 1))
    p = {"concentration": torch.tensor([a], dtype=F32), "scale": torch.tensor([1.0])}
    q = {"concentration": torch.tensor([a2], dtype=F32), "scale": torch.tensor([1.1])}
    exact = float(_gamma_kl(p["concentration"], 1.0, q["concentration"], q["scale"]))
    got = float(head.kl_divergence(p, q))
    assert abs(got - exact) <= 1e-5 * max(1.0, abs(exact)), (got, exact)


@pytest.mark.parametrize("scale", [1.0, 1e3, 1e6])
def test_dirichlet_and_beta_kl_float32(scale: float) -> None:
    a = torch.tensor([[1.0, 2.0, 3.0]], dtype=F32) * scale
    b = torch.tensor([[1.1, 1.9, 3.2]], dtype=F32) * scale
    exact = float(_dirichlet_kl(a[0], b[0]))
    got = float(
        kleros.layers.Dirichlet(event_shape=3).kl_divergence(
            {"concentration": a}, {"concentration": b}
        )
    )
    assert abs(got - exact) <= 1e-5 * max(1.0, abs(exact)) + 1e-6 * scale, (got, exact)
    beta = kleros.layers.IndependentBeta()

    def to_params(x: torch.Tensor) -> dict[str, torch.Tensor]:
        return {"proportion": x[0, :1] / x[0, :2].sum(), "concentration": x[0, :2].sum().reshape(1)}

    exact = float(_dirichlet_kl(a[0, :2], b[0, :2]))
    got = float(beta.kl_divergence(to_params(a), to_params(b)))
    assert abs(got - exact) <= 1e-4 * max(1.0, abs(exact)) + 1e-6 * scale, (got, exact)


def test_centred_normal_kl_beats_the_direct_formula_in_float32() -> None:
    # Close distributions: the direct formula subtracts nearly equal terms.
    head = kleros.layers.IndependentNormal()
    p = {"loc": torch.tensor([1e3]), "scale": torch.tensor([1.0])}
    q = {"loc": torch.tensor([1e3 + 1e-3]), "scale": torch.tensor([1.0 + 1e-4])}
    exact = (
        mpmath.log(mpmath.mpf(float(q["scale"])) / 1)
        + (1 + mpmath.mpf(float(q["loc"] - p["loc"])) ** 2)
        / (2 * mpmath.mpf(float(q["scale"])) ** 2)
        - mpmath.mpf(0.5)
    )
    got = float(head.kl_divergence(p, q))
    assert abs(got - float(exact)) <= 1e-12 + 1e-4 * float(exact)


def test_lowrank_matches_the_dense_covariance() -> None:
    g = torch.Generator().manual_seed(0)
    lowrank = kleros.layers.MultivariateNormalLowRank(event_shape=5, rank=2)
    tril = kleros.layers.MultivariateNormalTriL(event_shape=5)
    p = lowrank(torch.randn(4, lowrank.input_size, generator=g, dtype=torch.float64))
    q = lowrank(torch.randn(4, lowrank.input_size, generator=g, dtype=torch.float64))

    def dense(x: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        cov = x["cov_factor"] @ x["cov_factor"].mT + torch.diag_embed(x["scale_diag"] ** 2)
        return {"loc": x["loc"], "scale_tril": torch.linalg.cholesky(cov)}

    torch.testing.assert_close(lowrank.kl_divergence(p, q), tril.kl_divergence(dense(p), dense(q)))


def test_vae_latent_kl_has_finite_gradients_in_float32() -> None:
    # The encoder's posterior against N(0, I), at extreme raw outputs.
    head = kleros.layers.IndependentNormal(event_shape=8)
    raw = (torch.randn(64, head.input_size) * 30).requires_grad_()
    q = head(raw)
    prior = {"loc": torch.zeros_like(q["loc"]), "scale": torch.ones_like(q["scale"])}
    kl = head.kl_divergence(q, prior).sum(-1).mean()
    (grad,) = torch.autograd.grad(kl, raw)
    assert torch.isfinite(kl) and torch.isfinite(grad).all()


@pytest.mark.parametrize(
    ("name", "first", "second"),
    [
        ("IndependentWeibull", (1.0, 2.0), (1.5, 0.7)),
        ("IndependentWeibull", (3.0, 0.5), (2.0, 5.0)),
        ("IndependentVonMises", (0.3, 2.0), (-1.0, 0.5)),
        ("IndependentVonMises", (3.0, 80.0), (-3.0, 60.0)),
    ],
)
def test_kl_without_a_torch_formula_matches_quadrature(name, first, second) -> None:
    head = getattr(kleros.layers, name)()
    if name == "IndependentWeibull":  # (scale, concentration)
        keys, dists = (
            ("scale", "concentration"),
            [stats.weibull_min(k, scale=s) for s, k in (first, second)],
        )
        bounds = (0.0, np.inf)
    else:  # (loc, concentration)
        keys, dists = (
            ("loc", "concentration"),
            [stats.vonmises(k, loc=m) for m, k in (first, second)],
        )
        bounds = (first[0] - np.pi, first[0] + np.pi)
    p, q = (
        {k: torch.tensor([v], dtype=torch.float64) for k, v in zip(keys, pair, strict=True)}
        for pair in (first, second)
    )
    exact, _ = integrate.quad(
        lambda x: dists[0].pdf(x) * (dists[0].logpdf(x) - dists[1].logpdf(x)), *bounds, limit=400
    )
    torch.testing.assert_close(
        head.kl_divergence(p, q), torch.tensor([exact], dtype=torch.float64), rtol=1e-6, atol=1e-9
    )
