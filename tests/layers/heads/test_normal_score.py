"""Normal scores Phi^-1(F(y)) of the copula marginals and their inverse (design 0004, C1)."""

from collections.abc import Callable

import numpy as np
import pytest
import torch
from scipy import special, stats

import kleros

L = kleros.layers
_FAMILIES: list[tuple[kleros.layers.DistributionHead, Callable[..., object]]] = [
    (L.IndependentNormal(), lambda p: stats.norm(p["loc"], p["scale"])),
    (L.IndependentLogNormal(), lambda p: stats.lognorm(p["scale"], scale=np.exp(p["loc"]))),
    (L.IndependentLogistic(), lambda p: stats.logistic(p["loc"], p["scale"])),
    (L.IndependentLaplace(), lambda p: stats.laplace(p["loc"], p["scale"])),
    (L.IndependentGumbel(), lambda p: stats.gumbel_r(p["loc"], p["scale"])),
    (L.IndependentCauchy(), lambda p: stats.cauchy(p["loc"], p["scale"])),
    (L.IndependentStudentT(df=3.0), lambda p: stats.t(3.0, p["loc"], p["scale"])),
    (
        L.IndependentWeibull(),
        lambda p: stats.weibull_min(p["concentration"], scale=p["scale"]),
    ),
    (L.IndependentGamma(), lambda p: stats.gamma(p["concentration"], scale=p["scale"])),
]
_IDS = [type(h).__name__ for h, _ in _FAMILIES]
SCORES = np.array([-30.0, -12.0, -6.0, -2.0, -0.5, 0.0, 0.5, 2.0, 6.0, 12.0, 30.0])


def _setup(head: kleros.layers.DistributionHead, ref: Callable[..., object]):
    """Distribution parameters, one per score, targets near each score and exact scores.

    scipy's ``ppf``/``isf`` lose digits deep in some tails (``t.isf(5e-198, 3)`` is off by a
    factor 8), so the exact score of each target comes from scipy's ``logcdf``/``logsf``.
    """
    g = torch.Generator().manual_seed(0)
    raw = 0.5 * torch.randn(len(SCORES), head.input_size, generator=g, dtype=torch.float64)
    p = head(raw)
    dist = ref({k: v.detach().numpy() for k, v in p.items()})
    y = np.where(SCORES < 0, dist.ppf(special.ndtr(SCORES)), dist.isf(special.ndtr(-SCORES)))
    return p, dist, y


def _exact_score(dist, y: np.ndarray) -> np.ndarray:
    log_f, log_s = dist.logcdf(y), dist.logsf(y)
    return np.where(log_f < log_s, special.ndtri_exp(log_f), -special.ndtri_exp(log_s))


def _normal_floats(y: np.ndarray, dtype) -> np.ndarray:
    info = np.finfo(dtype)
    return np.isfinite(y) & (np.abs(y) < info.max) & (np.abs(y) > info.tiny)


@pytest.mark.parametrize(("head", "ref"), _FAMILIES, ids=_IDS)
def test_normal_score_float64(head: kleros.layers.DistributionHead, ref) -> None:
    p, dist, y = _setup(head, ref)
    ok = _normal_floats(y, np.float64)
    got = head._normal_score(p, torch.tensor(y)).numpy()
    np.testing.assert_allclose(got[ok], _exact_score(dist, y)[ok], rtol=1e-6, atol=1e-6)
    back = head._from_normal_score(p, torch.tensor(SCORES)).numpy()
    ok = _normal_floats(back, np.float64)
    np.testing.assert_allclose(_exact_score(dist, back)[ok], SCORES[ok], rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize(("head", "ref"), _FAMILIES, ids=_IDS)
def test_normal_score_float32_keeps_both_tails(head: kleros.layers.DistributionHead, ref) -> None:
    """Where float32 holds the target, the score keeps 1e-4 relative accuracy out to 30.

    From the cdf alone, every score beyond about 5 would be wrong (design 0004, P1).
    """
    p, dist, y = _setup(head, ref)
    y32 = y.astype(np.float32)
    ok = _normal_floats(y, np.float32)
    p32 = {k: v.float() for k, v in p.items()}
    got = head._normal_score(p32, torch.tensor(y32)).double().numpy()
    want = _exact_score(dist, y32.astype(np.float64))
    np.testing.assert_allclose(got[ok], want[ok], rtol=1e-4, atol=1e-4)
    back = head._from_normal_score(p32, torch.tensor(SCORES, dtype=torch.float32))
    back = back.double().numpy()
    ok = ok & _normal_floats(back, np.float32)  # only where float32 holds the exact target
    np.testing.assert_allclose(_exact_score(dist, back)[ok], SCORES[ok], rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_weibull_score_where_the_power_underflows(dtype) -> None:
    # (y / scale)^k underflows float32 below about 1e-45 while y is still a normal float
    # (k = 2: y < 1e-23): the score was -inf there instead of about -14.3.
    head = L.IndependentWeibull()
    y = np.array([1e-12, 1e-20, 1e-23, 1e-30, 1e-37])
    for k in (2.0, 3.0):
        p = {"scale": torch.ones(len(y), dtype=dtype), "concentration": torch.full((len(y),), k)}
        p["concentration"] = p["concentration"].to(dtype)
        got = head._normal_score(p, torch.tensor(y, dtype=dtype)).double().numpy()
        y_in = torch.tensor(y, dtype=dtype).double().numpy()
        want = _exact_score(stats.weibull_min(k), y_in)
        np.testing.assert_allclose(got, want, rtol=1e-4 if dtype == torch.float32 else 1e-10)
        # and back: the targets of these scores, which underflowed to 0 the same way
        back = head._from_normal_score(p, torch.tensor(want, dtype=dtype)).double().numpy()
        np.testing.assert_allclose(back, y_in, rtol=1e-3 if dtype == torch.float32 else 1e-9)
