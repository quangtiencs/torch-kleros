"""Formulas specific to the directional heads (design 0005)."""

import math

import mpmath
import pytest
import torch

import kleros

PS = kleros.layers.PowerSpherical
VMF = kleros.layers.VonMisesFisher
HEADS = (PS, VMF)


def _unit(x: torch.Tensor) -> torch.Tensor:
    return x / x.norm(dim=-1, keepdim=True)


def _params(e: int, k: float, batch: int = 8, dtype=torch.float64, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    loc = _unit(torch.randn(batch, e, generator=g, dtype=torch.float64)).to(dtype)
    return {"loc": loc, "concentration": torch.full((batch,), k, dtype=dtype)}


def _near(loc: torch.Tensor, k: float, sign: float = 1.0, seed: int = 1) -> torch.Tensor:
    """Unit vectors at a typical distance 1 / sqrt(k) from ``sign * loc``."""
    g = torch.Generator().manual_seed(seed)
    noise = torch.randn(loc.shape, generator=g, dtype=torch.float64) / math.sqrt(k * loc.shape[-1])
    return _unit(sign * loc.double() + noise)


def _exact(head, loc: torch.Tensor, y: torch.Tensor, k: float) -> list[float]:
    """mpmath log density at the float inputs, with t = mu^T y / (|mu| |y|)."""
    mpmath.mp.dps = 60
    e = loc.shape[-1]
    out = []
    for m, v in zip(loc.double().tolist(), y.double().tolist(), strict=True):
        m, v = [mpmath.mpf(a) for a in m], [mpmath.mpf(a) for a in v]
        nm, nv = mpmath.sqrt(sum(a * a for a in m)), mpmath.sqrt(sum(a * a for a in v))
        t = sum(a * b for a, b in zip(m, v, strict=True)) / (nm * nv)
        kk = mpmath.mpf(k)
        if isinstance(head, PS):
            b = mpmath.mpf(e - 1) / 2
            a = b + kk
            log_c = mpmath.loggamma(a + b) - mpmath.loggamma(a) - (a + b) * mpmath.log(2)
            out.append(float(kk * mpmath.log1p(t) + log_c - b * mpmath.log(mpmath.pi)))
        else:
            nu = mpmath.mpf(e) / 2 - 1
            log_c = nu * mpmath.log(kk) - e / 2 * mpmath.log(2 * mpmath.pi)
            out.append(float(kk * t + log_c - mpmath.log(mpmath.besseli(nu, kk))))
    return out


@pytest.mark.parametrize("cls", HEADS)
@pytest.mark.parametrize("e", [3, 64])
@pytest.mark.parametrize("k", [1.0, 1e3, 1e5])
def test_float32_log_density_near_the_mean_direction(cls, e, k) -> None:
    """Centred forms: float32 follows the exact density at large concentrations (P2)."""
    head = cls(event_shape=e)
    p = _params(e, k, dtype=torch.float32)
    y = _near(p["loc"], k).float()
    got = head.log_prob(p, y).double()
    want = torch.tensor(_exact(head, p["loc"], y, k), dtype=torch.float64)
    # The normaliser grows like E log k: compare relative to its size.
    torch.testing.assert_close(got, want, rtol=3e-7, atol=1e-5)


def test_power_spherical_opposite_point_is_finite_in_float32() -> None:
    """Where 1 + mu^T y rounds to 0 the usual form returns -inf; the centred one does not."""
    head = PS(event_shape=3)
    p = _params(3, 100.0, dtype=torch.float32)
    y = _near(p["loc"], 1e8, sign=-1.0).float()
    naive = p["concentration"] * torch.log1p((p["loc"] * y).sum(-1))
    assert torch.isinf(naive).any()
    assert torch.isfinite(head.log_prob(p, y)).all()
    # The opposite point itself has density 0.
    assert torch.all(head.log_prob(p, -p["loc"]) == -math.inf)


def test_von_mises_fisher_opposite_point_costs_a_finite_loss() -> None:
    head = VMF(event_shape=3)
    p = _params(3, 50.0)
    lp = head.log_prob(p, -p["loc"])
    # log p(-mu) = log p(mu) - 2 kappa.
    torch.testing.assert_close(lp, head.log_prob(p, p["loc"]) - 100.0)


@pytest.mark.parametrize("cls", HEADS)
def test_masks_keep_whole_directions(cls) -> None:
    head = cls(event_shape=3)
    p = _params(3, 5.0, batch=4)
    y = head.sample(p, generator=torch.Generator().manual_seed(0))
    mask = torch.ones(4, 3, dtype=torch.bool)
    mask[1] = False  # a whole direction missing
    loss = kleros.losses.NLLLoss(head, reduction="none")(p, y, mask=mask)
    want = -head.log_prob(p, y)
    torch.testing.assert_close(loss[[0, 2, 3]], want[[0, 2, 3]])
    assert loss[1] == 0
    mask[2, 0] = False  # part of a direction: no marginal exists
    with pytest.raises(ValueError, match="outside the support"):
        kleros.losses.NLLLoss(head)(p, y, mask=mask)
    unchecked = kleros.losses.NLLLoss(head, reduction="none", validate=False)(p, y, mask=mask)
    assert unchecked[2] == math.inf


@pytest.mark.parametrize("cls", HEADS)
@pytest.mark.parametrize("e", [2, 3, 6])
def test_kl_divergence_uniform_by_monte_carlo(cls, e) -> None:
    head = cls(event_shape=e)
    p = _params(e, 4.0, batch=2)
    n = 200_000
    s = head.sample(p, (n,), generator=torch.Generator().manual_seed(0))
    lp = head.log_prob({k: v.expand((n,) + v.shape) for k, v in p.items()}, s)
    log_area = math.log(2) + e / 2 * math.log(math.pi) - math.lgamma(e / 2)
    mc = lp.mean(0) + log_area
    torch.testing.assert_close(
        head.kl_divergence_uniform(p), mc, rtol=0, atol=float(6 * lp.std(0).max() / math.sqrt(n))
    )
    zero = {"loc": p["loc"], "concentration": torch.zeros(2, dtype=torch.float64)}
    torch.testing.assert_close(
        head.kl_divergence_uniform(zero), torch.zeros(2, dtype=torch.float64), atol=1e-12, rtol=0
    )


def test_von_mises_fisher_kl_by_monte_carlo() -> None:
    head = VMF(event_shape=4)
    p, q = _params(4, 6.0, batch=2, seed=0), _params(4, 2.5, batch=2, seed=1)
    n = 200_000
    s = head.sample(p, (n,), generator=torch.Generator().manual_seed(0))
    diff = head.log_prob({k: v.expand((n,) + v.shape) for k, v in p.items()}, s) - head.log_prob(
        {k: v.expand((n,) + v.shape) for k, v in q.items()}, s
    )
    tol = float(6 * diff.std(0).max() / math.sqrt(n))
    torch.testing.assert_close(head.kl_divergence(p, q), diff.mean(0), rtol=0, atol=tol)
    # concentration 0 is the uniform distribution
    uniform = {"loc": q["loc"], "concentration": torch.zeros(2, dtype=torch.float64)}
    torch.testing.assert_close(head.kl_divergence(p, uniform), head.kl_divergence_uniform(p))


def test_von_mises_fisher_kl_is_centred() -> None:
    """Close parameter sets at a large concentration: no cancellation in float32."""
    head = VMF(event_shape=8)
    p = _params(8, 1e4, batch=4, dtype=torch.float32)
    q = {"loc": p["loc"], "concentration": p["concentration"] * (1 + 1e-3)}
    got = head.kl_divergence(p, q).double()
    p64 = {k: v.double() for k, v in p.items()}
    want = head.kl_divergence(p64, {k: v.double() for k, v in q.items()})
    torch.testing.assert_close(got, want, rtol=1e-3, atol=0)


def test_power_spherical_has_no_kl_between_two_heads() -> None:
    head = PS(event_shape=3)
    p = _params(3, 2.0, batch=2)
    with pytest.raises(NotImplementedError, match="no closed-form KL divergence"):
        head.kl_divergence(p, p)


@pytest.mark.parametrize("cls", HEADS)
@pytest.mark.parametrize("k", [1e2, 1e5])
def test_concentrated_samples_in_float32(cls, k) -> None:
    """E[1 - mu^T y] is (E - 1) / (2 k) for vMF and (E - 1) / (k + E - 1) for PS."""
    e = 5
    head = cls(event_shape=e)
    p = _params(e, k, batch=2, dtype=torch.float32)
    n = 50_000
    noise = head.base_noise(p, (n,), generator=torch.Generator().manual_seed(0))
    for path, s in {
        "sample": head.sample(p, (n,), generator=torch.Generator().manual_seed(0)),
        "transform_noise": head.transform_noise(p, noise),
    }.items():
        d = (s.double() - p["loc"].double()).pow(2).sum(-1) / 2  # 1 - t, without cancellation
        r = head.mean(p).double().norm(dim=-1)
        torch.testing.assert_close(d.mean(0), 1 - r, rtol=0.05, atol=0, msg=path)


@pytest.mark.parametrize("cls", HEADS)
def test_no_cdf_and_no_quantiles(cls) -> None:
    head = cls(event_shape=3)
    p = _params(3, 2.0, batch=2)
    with pytest.raises(NotImplementedError, match="no order"):
        head.cdf(p, p["loc"])
    with pytest.raises(NotImplementedError, match="no order"):
        head.quantile(p, 0.5)


@pytest.mark.parametrize("cls", HEADS)
def test_invalid_event_shape(cls) -> None:
    for bad in ((), 1, (3, 1)):
        with pytest.raises(ValueError, match="E >= 2 coordinates"):
            cls(event_shape=bad)


@pytest.mark.parametrize("k", [1e-4, 0.5, 10.0, 1e4])
def test_vmf_entropy_on_the_sphere(k: float) -> None:
    """E = 3: H = log(4 pi sinh(k) / k) - k coth(k) + 1, written without overflow."""
    head = kleros.layers.VonMisesFisher(event_shape=3)
    p = {
        "loc": torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float64),
        "concentration": torch.tensor([k], dtype=torch.float64),
    }
    # log sinh(k) = k + log1p(-exp(-2k)) - log 2; k coth(k) = k (1 + exp(-2k)) / (1 - exp(-2k)).
    e = math.exp(-2 * k)
    want = (
        math.log(4 * math.pi)
        + k
        + math.log(-math.expm1(-2 * k))
        - math.log(2)
        - math.log(k)
        - k * (1 + e) / -math.expm1(-2 * k)
        + 1
    )
    assert abs(float(head.entropy(p)) - want) <= 1e-9 * max(1.0, abs(want))
