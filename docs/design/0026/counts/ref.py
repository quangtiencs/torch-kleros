"""Independent references for draft design 0026 (float64 or better, no torch).

- ``brute_crps``: the definition for an integer variable, ``sum_k int_k^{k+1} (F(k) -
  1{x >= y})^2 dx``, with the mass function built by its recurrence in mpmath at 60 digits
  and summed over every count up to where ``1 - F`` is below 1e-28, beyond the target
  and the mean. No closed form enters.
- ``hp_crps``: the closed form evaluated at 60 digits: ``E|X - y| = (y - mu)(2F(n) - 1) +
  2 mu (1 + n/r) f(n)`` minus ``E|X - X'| / 2`` from mpmath's Bessel functions (Poisson)
  or ``nb_spread_quad`` (NB, 30 digits), with mpmath's incomplete gamma, and for the NB
  mpmath's incomplete beta, or scipy's (relative error about 1e-15) where mpmath's does
  not converge; for the NB with ``0 <= y < 1``, form B ``S0 + y (2 p^r - 1)``.
"""

from __future__ import annotations

import functools
import math

import mpmath as mp
from scipy import special as sc

mp.mp.dps = 60


def _pmf_iter(kind: str, mu, r=None):
    """Yield ``f(k)`` for k = 0, 1, ... in mpmath."""
    mu = mp.mpf(mu)
    if kind == "poisson":
        f = mp.e ** (-mu)
        k = 0
        while True:
            yield f
            k += 1
            f = f * mu / k
    else:
        r = mp.mpf(r)
        p, q = r / (r + mu), mu / (r + mu)
        f = p**r
        k = 0
        while True:
            yield f
            f = f * (k + r) / (k + 1) * q
            k += 1


def brute_crps(kind: str, y: float, mu: float, r: float | None = None, max_terms=2_000_000):
    y = mp.mpf(y)
    total = mp.mpf(0)
    if y < 0:
        total += -y  # F = 0 on [y, 0)
    big_f = mp.mpf(0)
    mean = mp.mpf(mu)
    k = 0
    for f in _pmf_iter(kind, mu, r):
        big_f += f
        lo, hi = mp.mpf(k), mp.mpf(k + 1)
        # Integral over [k, k + 1) of (F(k) - 1{x >= y})^2.
        if hi <= y:
            total += big_f**2
        elif lo >= y:
            total += (1 - big_f) ** 2
        else:
            total += (y - lo) * big_f**2 + (hi - y) * (1 - big_f) ** 2
        k += 1
        if k > y + 2 and k > mean and (1 - big_f) < mp.mpf(10) ** -28:
            break
        if k > max_terms:
            raise RuntimeError("too many terms")
    return total


def hp_crps(kind: str, y: float, mu: float, r: float | None = None) -> float:
    """The closed form at 60 digits (the NB cdf from scipy where mpmath fails)."""
    y = mp.mpf(y)
    n = int(math.floor(y))
    m = mp.mpf(mu)
    if kind == "poisson":
        d = m * mp.e ** (-2 * m) * (mp.besseli(0, 2 * m) + mp.besseli(1, 2 * m))
        if n < 0:
            return float(m - d - y)
        big_f = mp.gammainc(n + 1, m, mp.inf, regularized=True)
        f = mp.e ** (n * mp.log(m) - m - mp.loggamma(n + 1))
        fr = f
    else:
        rr = mp.mpf(r)
        p, q = rr / (rr + m), m / (rr + m)
        d, s0, _ = nb_spread_quad(float(mu), float(r))
        d, s0 = mp.mpf(d), mp.mpf(s0)
        if n < 0:
            return float(s0 - y)
        if n == 0:  # form B: S0 + y (2 p^r - 1), S0 at 30 digits
            return float(s0 + y * (2 * p**rr - 1))
        try:
            big_f = mp.betainc(rr, n + 1, 0, p, regularized=True, maxterms=10**5)
        except Exception:  # noqa: BLE001  (mpmath gives up for large shapes)
            big_f = mp.mpf(sc.betainc(float(r), n + 1.0, float(p)))
        logf = (
            mp.loggamma(n + rr) - mp.loggamma(n + 1) - mp.loggamma(rr)
            + rr * mp.log(p) + n * mp.log(q)
        )
        fr = mp.e**logf * (1 + n / rr)
    return float((y - m) * (2 * big_f - 1) + 2 * m * fr - d)


def half_mean_difference(kind: str, mu: float, r: float | None = None) -> float:
    m = mp.mpf(mu)
    if kind == "poisson":
        return float(m * mp.e ** (-2 * m) * (mp.besseli(0, 2 * m) + mp.besseli(1, 2 * m)))
    rr = mp.mpf(r)
    p, q = rr / (rr + m), m / (rr + m)
    return float(rr * q / p**2 * mp.hyp2f1(rr + 1, 0.5, 2, -4 * q / p**2))


@functools.cache
def nb_spread_quad(mu: float, r: float) -> tuple[float, float, str]:
    """``D`` and ``S0`` of the NB2 distribution at 30 digits.

    ``D`` from mpmath's ``2F1`` where its series converges within 1e5 terms; otherwise,
    and for ``S0`` where ``D > 0.99 mu`` (elsewhere ``mu - D``), mpmath's tanh-sinh quadrature of the Fourier integrals in
    ``tau`` (NOTES.md, 2.3), split at the scales ``1/sqrt(1 + kappa max(r, 1))``, ``1/mu``
    and 1. Returns which source gave ``D``.
    """
    with mp.workdps(30):
        m, rr = mp.mpf(mu), mp.mpf(r)
        mm = m / rr
        kappa = 4 * mm * (1 + mm)
        beta = 1 + 2 * mm

        def f_d(t):
            s = t * t / (1 + t * t)
            return -mp.expm1(-rr * mp.log1p(kappa * s)) / (t * t)

        def f_s(t):
            s = t * t / (1 + t * t)
            rl = rr * mp.log1p(kappa * s)
            th = mp.atan(2 * mm * t / (1 + beta * t * t))
            return (mp.expm1(-rl / 2) ** 2 + 4 * mp.e ** (-rl / 2) * mp.sin(rr * th / 2) ** 2) / (
                t * t
            )

        tc = 1 / mp.sqrt(1 + kappa * max(rr, 1))
        pts = sorted({mp.mpf(0), tc * mp.mpf("1e-3"), tc, tc * 1000, 1 / m if m > 0 else 1,
                      mp.mpf(1), mp.inf})
        pts = [p for p in pts if p >= 0]
        try:
            p, q = rr / (rr + m), m / (rr + m)
            d = rr * q / p**2 * mp.hyp2f1(rr + 1, 0.5, 2, -4 * q / p**2, maxterms=10**5)
            src = "2F1"
        except Exception:  # noqa: BLE001
            d = mp.quad(f_d, pts, maxdegree=10) / (2 * mp.pi)
            src = "quad"
        # S0 = mu - D at 30 digits where that loses less than 2 digits; else its integral.
        s0 = m - d if d < 0.99 * m else mp.quad(f_s, pts, maxdegree=10) / (2 * mp.pi)
        return float(d), float(s0), src
