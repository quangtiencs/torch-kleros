"""Check the signed-root bounds of design 0024 numerically, in float64 with SciPy.

With ``G(x) = sgn(x - mean) sqrt(2 D(x))`` the signed root of twice the divergence, the
integer quantile ``k* = min{k : F(k) >= q}`` must be ``ceil(x) - 1`` or ``ceil(x)``, where

- binomial (Zubkov and Serov): ``x`` solves ``G(x) = z = Phi^-1(q)``, ``D = n KL(x/n || p)``;
- Poisson (Harremoes, Corollary 3): the same, ``D = x log(x/lam) - x + lam``;
- negative binomial (Harremoes, Theorem 7.1): ``G_NB(x) = G_Gamma(x_q)``, ``x_q`` the
  quantile of the gamma distribution with the same shape ``r`` and mean ``mu``.

``python bounds.py`` checks ``F(c - 2) < q <= F(c)`` with ``c = ceil(x)`` over a grid of
parameters and levels from 1e-30 to 1 - 1e-15, using the survival function above 1/2. A
case counts as a violation when an inequality fails by more than 1e-12 relative; SciPy's
own cdf is the limit below that. Roots are solved by 200 bisection steps on centred
divergences. Writes ``results/bounds.json``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import special

RESULTS = Path(__file__).parent / "results"
LEVELS = np.unique(
    np.concatenate(
        [np.logspace(-30, -1, 59), np.linspace(0.01, 0.99, 99), 1 - np.logspace(-1, -15, 43)]
    )
)


def psi(t: np.ndarray) -> np.ndarray:
    """``(1 + t) log1p(t) - t``: Poisson divergence per unit mean, series near 0."""
    s, p = np.zeros_like(t), t * t
    for n in range(2, 30):
        s, p = s + (-1) ** n * p / (n * (n - 1)), p * t
    with np.errstate(all="ignore"):
        direct = np.where(t <= -1, 1.0, (1 + t) * np.log1p(t) - t)
    return np.where(np.abs(t) < 0.1, s, direct)


def gamma_phi(t: np.ndarray) -> np.ndarray:
    """``u - 1 - log u`` at ``u = 1 + t``: gamma divergence per unit shape, series near 0."""
    s, p = np.zeros_like(t), t * t
    for n in range(2, 40):
        s, p = s + (-1) ** n * p / n, p * t
    with np.errstate(all="ignore"):
        direct = t - np.log1p(t)
    return np.where(np.abs(t) < 0.1, s, direct)


def bisect(f, lo: np.ndarray, hi: np.ndarray, steps: int = 200) -> np.ndarray:
    """Root of an increasing ``f`` in ``[lo, hi]``."""
    for _ in range(steps):
        mid = 0.5 * (lo + hi)
        up = f(mid) < 0
        lo, hi = np.where(up, mid, lo), np.where(up, hi, mid)
    return hi


def check(cdf, sf, x: np.ndarray, q: np.ndarray, valid: np.ndarray) -> tuple[int, int]:
    """Count ``(cases, violations)`` of ``F(c - 2) < q <= F(c)``, ``c = ceil(x)``."""
    c = np.ceil(np.maximum(x, -0.5))
    up = q > 0.5
    lo_gap = np.where(up, (sf(c - 2) - (1 - q)) / (1 - q), (q - cdf(c - 2)) / q)
    hi_gap = np.where(up, ((1 - q) - sf(c)) / (1 - q), (cdf(c) - q) / q)
    bad = valid & ((lo_gap < -1e-12) | (hi_gap < -1e-12))
    return int(valid.sum()), int(bad.sum())


def poisson() -> dict[str, int]:
    """Poisson, rates 1e-4 to 1e7."""
    lam = np.logspace(-4, 7, 1500)[:, None]
    q = LEVELS[None, :]
    z = special.ndtri(q)

    def g(x):
        return np.sign(x - lam) * np.sqrt(2 * lam * psi(x / lam - 1)) - z

    hi = np.broadcast_to(lam + 50 * np.sqrt(lam) + 2000, (lam.size, q.size)).copy()
    x = bisect(g, np.zeros_like(hi), hi)
    x = np.where(g(np.zeros_like(x)) >= 0, -0.5, x)

    def cdf(k):
        return np.where(k < 0, 0.0, special.pdtr(np.maximum(k, 0), lam))

    def sf(k):
        return np.where(k < 0, 1.0, special.pdtrc(np.maximum(k, 0), lam))

    # SciPy's pdtrc loses up to 2 % above a rate of about 2e6 in the upper tail (checked
    # against a direct sum in mpmath, design 0024), so the check stops at 1e6.
    cases, bad = check(cdf, sf, x, np.broadcast_to(q, x.shape), np.broadcast_to(lam < 1e6, x.shape))
    return {"cases": cases, "violations": bad}


def binomial() -> dict[str, int]:
    """Binomial, every n from 1 to 100 and some up to 1e5; p from 1e-6 to 1 - 1e-6."""
    cases = bad = 0
    p = np.concatenate([np.logspace(-6, -1, 20), np.linspace(0.1, 0.9, 17), 1 - np.logspace(-1, -6, 20)])
    p = p[:, None]
    q = LEVELS[None, :]
    z = special.ndtri(q)
    for n in [*range(1, 101), 150, 300, 1000, 10**4, 10**5]:

        def g(x, n=n):
            t = np.clip(x / n, 0, 1)
            kl = special.xlogy(t, t / p) + special.xlogy(1 - t, (1 - t) / (1 - p))
            return np.sign(t - p) * np.sqrt(2 * n * np.maximum(kl, 0)) - z

        shape = (p.size, q.size)
        x = bisect(g, np.zeros(shape), np.full(shape, float(n)))
        x = np.where(g(np.zeros(shape)) >= 0, -0.5, x)

        def cdf(k, n=n):
            return np.where(k < 0, 0.0, np.where(k >= n, 1.0, special.bdtr(np.clip(k, 0, n), n, p)))

        def sf(k, n=n):
            return np.where(k < 0, 1.0, np.where(k >= n, 0.0, special.bdtrc(np.clip(k, 0, n), n, p)))

        c, b = check(cdf, sf, x, np.broadcast_to(q, shape), np.ones(shape, dtype=bool))
        cases, bad = cases + c, bad + b
    return {"cases": cases, "violations": bad}


def negative_binomial() -> dict[str, int]:
    """Negative binomial against gamma, means 1e-3 to 1e7, shapes 1e-3 to 1e6."""
    cases = bad = beyond = 0
    r = np.logspace(-3, 6, 46)[:, None]
    q = LEVELS[None, :]
    for mu in np.logspace(-3, 7, 51):
        p, p1 = r / (r + mu), mu / (r + mu)
        with np.errstate(all="ignore"):
            u = np.where(q > 0.5, special.gammainccinv(r, 1 - q), special.gammaincinv(r, q))
        xq = u * mu / r
        gq = np.sign(xq - mu) * np.sqrt(2 * r * gamma_phi(xq / mu - 1))

        def g(m, mu=mu):
            d = mu * psi(m / mu - 1) - (mu + r) * psi((m - mu) / (mu + r))
            return np.sign(m - mu) * np.sqrt(2 * np.maximum(d, 0)) - gq

        x = bisect(g, np.zeros(xq.shape), np.maximum(4 * xq, 4 * mu) + 100)
        x = np.where(g(np.zeros_like(x)) >= 0, -0.5, x)

        def cdf(k, p=p):
            return np.where(k < 0, 0.0, special.betainc(r, np.maximum(k, 0) + 1, p))

        def sf(k, p1=p1):
            return np.where(k < 0, 1.0, special.betainc(np.maximum(k, 0) + 1, r, p1))

        # Counts beyond 2^24 are out of reach of float32 and of SciPy's betainc accuracy.
        valid = np.isfinite(xq) & (xq > 0) & (x < 2**24)
        c, b = check(cdf, sf, x, np.broadcast_to(q, x.shape), valid)
        cases, bad = cases + c, bad + b
        beyond += int((np.isfinite(xq) & (xq > 0) & (x >= 2**24)).sum())
    return {"cases": cases, "violations": bad, "beyond_2_24": beyond}


def main() -> None:
    """Run the three checks and write the results."""
    out = {"binomial": binomial(), "poisson": poisson(), "negative_binomial": negative_binomial()}
    for name, r in out.items():
        print(name, r)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "bounds.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
