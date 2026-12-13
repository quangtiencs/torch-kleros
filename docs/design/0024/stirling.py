"""Float32 accuracy of the Stirling remainder below 10 (design 0024, Q4).

``r(a) = lgamma(a) - ((a - 1/2) log a - a + log(2 pi)/2)``. ``python stirling.py`` prints the
largest absolute float32 error against mpmath on ``(0, 1)`` and ``[1, 10)`` for the
Lanczos form of 0.16.0, the Lanczos sum as a ratio of polynomials, and five upward shifts
by ``r(a) = r(a + 1) + atanh(t)/t - 1`` with ``t = 1/(2a + 1)`` followed by the asymptotic
series at ``a + 5``; then the float32 ``log_prob`` error of four heads, in ulps of the
value, with the library's remainder (run it before and after the change).
"""

from __future__ import annotations

import mpmath as mp
import numpy as np
import torch
from scipy import stats

import kleros
from kleros import _math

mp.mp.dps = 40


def lanczos_ratio(a: torch.Tensor) -> torch.Tensor:
    """The Lanczos sum of ``_math.lgamma`` as P(x)/Q(x), both with positive coefficients."""
    coeffs = _math._LANCZOS
    den = np.poly1d([1.0])
    for i in range(1, 9):
        den = den * np.poly1d([1.0, i])
    num = coeffs[0] * den
    for i in range(1, 9):
        num = num + coeffs[i] * (den / np.poly1d([1.0, i]))[0]
    x = a - 1
    p = torch.zeros_like(x)
    d = torch.zeros_like(x)
    for c in num.coeffs:
        p = p * x + float(c)
    for c in den.coeffs:
        d = d * x + float(c)
    return (a - 0.5) * torch.log1p(6.5 / a) - 6.5 + torch.log(p / d)


def shifted(a: torch.Tensor) -> torch.Tensor:
    """Five shifts with the positive series of ``atanh(t)/t - 1``, then the asymptotic series."""
    b = a + 5
    inv = 1 / b
    inv2 = inv * inv
    out = inv * (1 / 12 - inv2 * (1 / 360 - inv2 * (1 / 1260 - inv2 * (1 / 1680 - inv2 / 1188))))
    for j in range(5):
        c = a + j
        t = 1 / (2 * c + 1)
        t2 = t * t
        s = torch.zeros_like(t)
        for n in range(9, 0, -1):
            s = t2 * (1 / (2 * n + 1) + s)
        direct = (c + 0.5) * torch.log1p(1 / c) - 1
        out = out + torch.where(c < 1, direct, s)
    return out


def remainder_errors() -> None:
    """Print the error of each form on (0, 1) and [1, 10)."""
    a64 = np.concatenate([np.logspace(-4, 0, 400), np.linspace(1, 10, 2000)[:-1]])
    ref = np.array(
        [float(mp.loggamma(x) - ((mp.mpf(x) - 0.5) * mp.log(x) - x + mp.log(2 * mp.pi) / 2)) for x in a64]
    )
    a = torch.tensor(a64, dtype=torch.float32)
    big = a64 >= 1
    # 0.16.0's remainder, kept for the series by design 0024 under this name.
    lanczos = getattr(_math, "_stirling_rem_lanczos", _math.stirling_rem)
    forms = {
        "Lanczos sum (0.16.0)": lanczos(a),
        "Lanczos as P/Q": torch.where(a >= 0.5, lanczos_ratio(a.clamp(min=0.5)), lanczos(a)),
        "five shifts + atanh series": shifted(a),
        "library": _math.stirling_rem(a),
    }
    for name, val in forms.items():
        e = np.abs(val.double().numpy() - ref)
        print(f"{name:<28} (0, 1): {e[~big].max():.1e}   [1, 10): {e[big].max():.1e}")


def ulps(got: np.ndarray, ref: np.ndarray) -> float:
    """Largest error in float32 ulps of the reference value."""
    ok = np.isfinite(got) & np.isfinite(ref)
    return float(np.max(np.abs(got - ref)[ok] / np.spacing(np.abs(ref[ok]).astype(np.float32))))


def log_prob_errors() -> None:
    """Print the float32 log_prob error of four heads, in ulps."""
    layers = kleros.layers
    worst = {"NegativeBinomial": 0.0, "Binomial": 0.0, "Poisson": 0.0, "Beta": 0.0}
    ks = np.arange(0, 80, dtype=float)
    for mu, r in [(10, 1), (1, 1), (10, 0.1), (3, 10), (100, 100), (0.5, 3)]:
        k = torch.tensor(ks, dtype=torch.float32)
        p = {"rate": torch.full_like(k, mu), "concentration": torch.full_like(k, r)}
        lp = layers.IndependentNegativeBinomial().log_prob(p, k).double().numpy()
        worst["NegativeBinomial"] = max(worst["NegativeBinomial"], ulps(lp, stats.nbinom(r, r / (r + mu)).logpmf(ks)))
    for n, pr in [(5, 0.3), (20, 0.5), (60, 0.1), (9, 0.9)]:
        k = torch.arange(0, n + 1, dtype=torch.float32)
        p = {"logits": torch.full_like(k, float(np.log(pr / (1 - pr)))), "total_count": torch.full_like(k, float(n))}
        lp = layers.IndependentBinomial(total_count=float(n)).log_prob(p, k).double().numpy()
        worst["Binomial"] = max(worst["Binomial"], ulps(lp, stats.binom(n, pr).logpmf(k.numpy())))
    for lam in [0.5, 3.0, 9.0, 40.0]:
        k = torch.arange(0, 60, dtype=torch.float32)
        lp = layers.IndependentPoisson().log_prob({"rate": torch.full_like(k, lam)}, k).double().numpy()
        worst["Poisson"] = max(worst["Poisson"], ulps(lp, stats.poisson(lam).logpmf(k.numpy())))
    for a, b in [(0.5, 0.5), (2, 5), (8, 3), (1.5, 9)]:
        y = torch.linspace(0.02, 0.98, 49)
        p = {"proportion": torch.full_like(y, a / (a + b)), "concentration": torch.full_like(y, a + b)}
        lp = layers.IndependentBeta().log_prob(p, y).double().numpy()
        worst["Beta"] = max(worst["Beta"], ulps(lp, stats.beta(a, b).logpdf(y.double().numpy())))
    for name, w in worst.items():
        print(f"{name:<17} float32 log_prob error: {w:.0f} ulps")


if __name__ == "__main__":
    remainder_errors()
    log_prob_errors()
