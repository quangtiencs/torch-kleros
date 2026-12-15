"""Centred closed-form CRPS of IndependentBeta and IndependentZeroOneInflatedBeta (draft 0026).

Run: python beta.py [R P G A6 C Z]

With ``mu`` = proportion, ``phi`` = concentration, ``a = mu phi``, ``b = (1 - mu) phi``,
``F = I_y(a, b)`` and ``g = y^a (1 - y)^b / B(a, b)`` (``= y (1 - y) f(y)``):

    E|X - y|      = (y - mu)(2F - 1) + 2 g / phi                     (0 < y < 1)
    1/2 E|X - X'| = h / phi,    h = B(1/2, phi) / (B(1/2, a) B(1/2, b))
    CRPS          = (y - mu)(2F - 1) + (2 g - h) / phi

``E[(X - mu) 1{X < y}] = -g / phi`` follows from ``I_y(a + 1, b) = I_y(a, b) - y^a (1 - y)^b /
(a B(a, b))``; ``h`` from Legendre's duplication formula applied to the published
``2 B(2a, 2b) / B(a, b)^2``. ``log g`` is ``_math.log_beta_prefactor`` and ``log h`` three
calls of ``gamma.log_inverse_beta_half``, all centred.

Near a bound (``y <= 1/2`` and ``y phi <= (a + 1)/2``, mirrored near 1) the bulk form subtracts
terms of the size of ``mu`` to leave a score of the size of ``mu^2``; there

    CRPS = CRPS(0) - y + 2 A(y),    A(y) = E(y - X)_+ = (g y / a) sum_n m_n (1 + n (1 - mu)) / (a + 1 + n)

with ``m_0 = 1``, ``m_(n+1) = m_n y (phi + n) / (a + 1 + n)`` (positive terms, ratios <= 1/2), and
``CRPS(0) = E min(X, X') = mu - h/phi = -mu expm1(log(h / a))``, ``log(h / a)`` from functions
that are ``O(a)`` as ``a -> 0`` (see ``bound_scores``). Beyond the support: ``CRPS(0) - y``
below 0 and ``CRPS(1) + (y - 1)`` above 1.
"""

import math
import sys

import mpmath as mp
import numpy as np
import scipy.special as sc
import torch
import torch.nn.functional as F_
from torch import Tensor

from common import F32, F64, fmt, rel_err, time_ms
import kleros
from kleros import _math
from kleros.layers.heads.gamma import log_inverse_beta_half

# ------------------------------------------------------------------ the beta score


# Terms of the series of A(y) = E(y - X)_+ near a bound, by dtype. Its term ratios stay
# below 1/2 where it is used, and the factor (1 + n (1 - mu)) grows linearly.
SERIES_TERMS = {torch.float32: 40, torch.float64: 64}


# lgamma(1/2 + x) - lgamma(1/2) = sum_k c_k x^k, c_1 = digamma(1/2) = -gamma - 2 log 2,
# c_k = (-1)^k (2^k - 1) zeta(k) / k: radius 1/2, used below x = 1/4 (40 terms, 1e-12).
_HALF_SERIES = (-_math.EULER_GAMMA - 2 * math.log(2.0),) + tuple(
    (-1) ** k * (2**k - 1) * _math._zeta(k) / k for k in range(2, 41)
)
PSI_SERIES_UPTO = 0.25
# _lam_small from this b (the Bregman form of psi(phi) - psi(b)).
B_BREGMAN = 1.0


def _psi(x: Tensor) -> Tensor:
    """``log(x B(1/2, x))``, which tends to 0 as ``x -> 0`` (so small ``x`` keeps its digits).

    ``lgamma(1 + x) - (lgamma(x + 1/2) - lgamma(1/2))``: both differences from their
    Maclaurin series below 1/4, from torch's ``lgamma`` up to 1; above,
    ``log x - log(1 / B(1/2, x))`` (Stirling's formula from 10).
    """
    from common import lgamma1p

    tiny = x < PSI_SERIES_UPTO
    xt = torch.where(tiny, x, torch.full_like(x, PSI_SERIES_UPTO))
    poly = torch.zeros_like(xt)
    for c in reversed(_HALF_SERIES):
        poly = (poly + c) * xt
    series = lgamma1p(xt) - poly
    small = x < 1
    xs = torch.where(small, x, torch.ones_like(x))
    direct = lgamma1p(xs) - (torch.lgamma(xs + 0.5) - 0.5 * math.log(math.pi))
    xb = torch.where(small, torch.ones_like(x), x)
    large = torch.log(xb) - log_inverse_beta_half(xb)
    return torch.where(tiny, series, torch.where(small, direct, large))


def bound_scores(mu: Tensor, phi: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Return ``CRPS(0) = E min(X, X')``, ``CRPS(1) = E[1 - max(X, X')]`` and ``h``.

    ``CRPS(0) = mu - h/phi = -mu expm1(log(h / a))`` with ``log(h / a) = log(1 - mu) -
    psi(a) - psi(b) + psi(phi)``: relatively accurate where ``mu - h/phi`` cancels
    (``CRPS(0) -> mu^2`` as ``phi -> 0``). ``CRPS(1)`` the same with ``log mu``.
    """
    a, b = mu * phi, (1 - mu) * phi
    lb_a, lb_b, lb_phi = (log_inverse_beta_half(v) for v in (a, b, phi))
    h = torch.exp(lb_a + lb_b - lb_phi)
    # log(h / a) = log(1 - mu) - psi(a) - psi(b) + psi(phi): log(1/B(1/2, x)) = log x - psi(x),
    # and the logs of a, b and phi cancel exactly. Every psi is O(x) for small x.
    psi_a, psi_b, psi_phi = _psi(a), _psi(b), _psi(phi)
    lam0 = torch.log1p(-mu) - psi_a - psi_b + psi_phi
    lam1 = torch.log(mu) - psi_a - psi_b + psi_phi
    # For a < 1 <= b, psi(phi) - psi(b) is a difference of two values of order log(phi)
    # that differ by O(a / phi): with D(c, x) = lgamma(c) - lgamma(x) - (c - x) digamma(x),
    # lam0 = -psi(a) + a (digamma(b) - digamma(b + 1/2)) + D(phi, b) - D(phi + 1/2, b + 1/2),
    # where log(1 - mu) cancels exactly and every term is O(a).
    lam0 = torch.where((a < 1) & (b >= B_BREGMAN), _lam_small(a, b), lam0)
    lam1 = torch.where((b < 1) & (a >= B_BREGMAN), _lam_small(b, a), lam1)
    at0 = -mu * torch.expm1(lam0)
    at1 = -(1 - mu) * torch.expm1(lam1)
    return at0, at1, h


def _lam_small(a: Tensor, b: Tensor) -> Tensor:
    """``log(h / a)`` for ``a < 1 <= b`` (safe arguments elsewhere)."""
    ok = (a < 1) & (b >= B_BREGMAN)
    a = torch.where(ok, a, torch.full_like(a, 0.5))
    b = torch.where(ok, b, torch.full_like(b, 2.0))
    c = a + b
    return (
        -_psi(a)
        + a * (torch.digamma(b) - torch.digamma(b + 0.5))
        + _math.lgamma_bregman(c, b)
        - _math.lgamma_bregman(c + 0.5, b + 0.5)
    )


def lower_partial(a: Tensor, phi: Tensor, mu1: Tensor, y: Tensor, log_g: Tensor) -> Tensor:
    """``A(y) = E(y - X)_+ = (g y / a) sum_n m_n (1 + n mu1) / (a + 1 + n)``, positive terms.

    ``m_0 = 1``, ``m_(n+1) = m_n y (phi + n) / (a + 1 + n)`` (the terms of the series of
    ``I_y(a, b)``), ``mu1 = 1 - mu``. Used where ``y <= 1/2`` and ``y phi <= (a + 1)/2``, so
    that every ratio is at most 1/2. With ``b``, ``1 - mu``, ``1 - y`` swapped in, it is
    ``E(X - y)_+``.
    """
    m = torch.ones_like(y)
    total = torch.zeros_like(y)
    for n in range(SERIES_TERMS.get(y.dtype, 64)):
        total = total + m * (1 + n * mu1) / (a + 1 + n)
        m = m * y * (phi + n) / (a + 1 + n)
    return torch.exp(log_g) * y / a * total


def _pieces(mu: Tensor, phi: Tensor, y: Tensor, cdf=None):
    """Return ``inside, ys, F, g, h`` (``cdf`` overrides ``_math.betainc``, for tests)."""
    a, b = mu * phi, (1 - mu) * phi
    inside = (y > 0) & (y < 1)
    ys = torch.where(inside, y, mu)
    y1 = 1 - ys
    f = _math.betainc(a, b, ys, y1) if cdf is None else cdf(a, b, ys)
    g = torch.exp(_math.log_beta_prefactor(a, b, ys, y1))
    h = torch.exp(log_inverse_beta_half(a) + log_inverse_beta_half(b) - log_inverse_beta_half(phi))
    return inside, ys, f, g, h


def _normal_floor(y: Tensor) -> Tensor:
    """Raise a positive subnormal ``y`` to the smallest normal float, as ``_to_support`` does.

    ``d log y / dy = 1/y`` overflows below it in float32; the score moves by less than
    ``tiny``, and its derivative in ``y`` is taken at ``tiny``. Where a shape value is tiny
    the distribution has mass down there, which float32 cannot resolve (the head's
    quantiles have the same limit): ``2F(tiny) - 1`` then differs from ``2F(y) - 1``.
    """
    tiny = torch.finfo(y.dtype).tiny
    low = (y > 0) & (y < tiny)
    # The value tiny with the gradient of y (one), so d CRPS / dy is 2F(tiny) - 1 there.
    lifted = y + (torch.full_like(y, tiny) - y).detach()
    return torch.where(low, lifted, y)


def regions(mu: Tensor, phi: Tensor, y: Tensor):
    """The near-bound regions and the partial expectations A, B there (safe elsewhere)."""
    a, b = mu * phi, (1 - mu) * phi
    inside = (y > 0) & (y < 1)
    y1 = 1 - y
    lower = inside & (y <= 0.5) & (y * phi <= 0.5 * (a + 1))
    upper = inside & (y1 <= 0.5) & (y1 * phi <= 0.5 * (b + 1))
    safe_lo = 0.25 * torch.minimum(torch.full_like(a, 0.5), 0.5 * (a + 1) / phi)
    safe_hi = 0.25 * torch.minimum(torch.full_like(b, 0.5), 0.5 * (b + 1) / phi)
    yl = torch.where(lower, y, safe_lo)
    yu = torch.where(upper, y1, safe_hi)  # 1 - y on the upper side
    a_lo = lower_partial(a, phi, 1 - mu, yl, _math.log_beta_prefactor(a, b, yl, 1 - yl))
    b_up = lower_partial(b, phi, mu, yu, _math.log_beta_prefactor(b, a, yu, 1 - yu))
    return lower, upper, a_lo, b_up


def crps_beta(mu: Tensor, phi: Tensor, y: Tensor, cdf=None, near_bounds: bool = True) -> Tensor:
    """Centred CRPS of the beta head at ``y`` (training path; any ``y``).

    In the bulk ``(y - mu)(2F - 1) + (2g - h)/phi``. Near a bound, where the series of the
    incomplete beta function converges with ratios below 1/2, ``CRPS(0) - y + 2 A(y)``
    (``CRPS(1) - (1 - y) + 2 B(y)`` near 1) with ``A`` from its positive series: there the
    bulk form subtracts terms of the size of ``mu`` to leave a score of the size of ``mu^2``
    (small concentrations), and ``F`` is only accurate in absolute terms.
    """
    y = _normal_floor(y)
    inside, ys, f, g, h = _pieces(mu, phi, y, cdf)
    at0, at1, _ = bound_scores(mu, phi)
    inner = ((ys - mu) * (2 * f - 1) + (2 * g - h) / phi).clamp(min=0)
    if near_bounds:
        lower, upper, a_lo, b_up = regions(mu, phi, y)
        inner = torch.where(lower, (at0 - ys + 2 * a_lo).clamp(min=0), inner)
        inner = torch.where(upper, (at1 - (1 - ys) + 2 * b_up).clamp(min=0), inner)
    below = at0.clamp(min=0) - y  # the score at 0 plus the distance to it
    above = at1.clamp(min=0) + (y - 1)
    return torch.where(inside, inner, torch.where(y <= 0, below, above))


def crps_beta_published(mu: Tensor, phi: Tensor, y: Tensor) -> Tensor:
    """``y (2F - 1) + mu (1 - 2 I_y(a+1, b)) - 2 B(2a, 2b) / (phi B(a, b)^2)`` (scoringRules)."""
    a, b = mu * phi, (1 - mu) * phi
    x = y.clamp(0, 1)
    f = _math.betainc(a, b, x, 1 - x)
    f1 = _math.betainc(a + 1, b, x, 1 - x)
    lg = torch.lgamma
    log_r = lg(2 * a) + lg(2 * b) - lg(2 * phi) - 2 * (lg(a) + lg(b) - lg(phi))
    return y * (2 * f - 1) + mu * (1 - 2 * f1) - 2 * torch.exp(log_r) / phi


# ------------------------------------------------------------------ the inflated head


def crps_zoib(logits: Tensor, mu: Tensor, phi: Tensor, y: Tensor, form: str = "M2") -> Tensor:
    """CRPS of atoms at 0 and 1 (``p0``, ``p1``) plus ``pm`` times a beta.

    M1: ``E|Z - y| - 1/2 E|Z - Z'|`` over the three parts,
        ``p0|y| + p1|1 - y| + pm E|X - y| - pm^2 s - p0 pm mu - p1 pm (1 - mu) - p0 p1``.
    M2: the integral split by the parts of ``(F_Z - 1{x >= y})^2``, for ``0 <= y <= 1``
        ``pm^2 CRPS_beta(y) + p0^2 y + p1^2 (1 - y) + 2 p0 pm A(y) + 2 pm p1 B(y)``,
        ``A = E(y - X)_+ = (y - mu) F + g/phi``, ``B = E(X - y)_+ = (mu - y)(1 - F) + g/phi``:
        five non-negative terms. Beyond [0, 1], the value at the bound plus the distance.
    """
    y = _normal_floor(y)
    probs = F_.softmax(logits, dim=-1)
    p0, pm, p1 = probs[..., 0], probs[..., 1], probs[..., 2]
    inside, ys, f, g, h = _pieces(mu, phi, y)
    s = h / phi
    if form == "M1":
        e_abs = torch.where(
            inside, (ys - mu) * (2 * f - 1) + 2 * g / phi, torch.where(y <= 0, mu - y, y - mu)
        )
        return (
            p0 * y.abs()
            + p1 * (1 - y).abs()
            + pm * e_abs
            - pm * pm * s
            - p0 * pm * mu
            - p1 * pm * (1 - mu)
            - p0 * p1
        )
    beta = crps_beta(mu, phi, ys)  # at ys, inside or not: the bound values below
    a_part = (ys - mu) * f + g / phi
    b_part = (mu - ys) * (1 - f) + g / phi
    lower, upper, a_lo, b_up = regions(mu, phi, y)
    # B - A = mu - y: near a bound the other partial is the series one plus that.
    a_part = torch.where(lower, a_lo, torch.where(upper, b_up - (mu - ys), a_part)).clamp(min=0)
    b_part = torch.where(upper, b_up, torch.where(lower, a_lo + (mu - ys), b_part)).clamp(min=0)
    inner = pm * pm * beta + p0 * p0 * ys + p1 * p1 * (1 - ys) + 2 * pm * (p0 * a_part + p1 * b_part)
    c0, c1, _ = bound_scores(mu, phi)
    at0 = pm * pm * c0.clamp(min=0) + p1 * p1 + 2 * pm * p1 * mu
    at1 = pm * pm * c1.clamp(min=0) + p0 * p0 + 2 * pm * p0 * (1 - mu)
    return torch.where(inside, inner, torch.where(y <= 0, at0 - y, at1 + (y - 1)))


# ------------------------------------------------------------------ references

mp.mp.dps = 50


def _betacf_mp(a, b, x, steps: int = 200000):
    """Numerical Recipes' continued fraction for I_x(a, b), x < (a + 1)/(a + b + 2)."""
    tiny = mp.mpf(10) ** -300
    qab, qap, qam = a + b, a + 1, a - 1
    c = mp.mpf(1)
    d = 1 - qab * x / qap
    d = 1 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, steps):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1 + aa * d
        d = 1 / (d if abs(d) > tiny else tiny)
        c = 1 + aa / c
        c = c if abs(c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1 + aa * d
        d = 1 / (d if abs(d) > tiny else tiny)
        c = 1 + aa / c
        c = c if abs(c) > tiny else tiny
        delta = d * c
        h *= delta
        if abs(delta - 1) < mp.mpf(10) ** (-mp.mp.dps + 5):
            return h
    raise RuntimeError("betacf did not converge")


def betainc_mp(a, b, x):
    a, b, x = mp.mpf(a), mp.mpf(b), mp.mpf(x)
    if x <= 0:
        return mp.mpf(0)
    if x >= 1:
        return mp.mpf(1)
    lpre = a * mp.log(x) + b * mp.log1p(-x) - mp.log(a) - (mp.loggamma(a) + mp.loggamma(b) - mp.loggamma(a + b))
    if x < (a + 1) / (a + b + 2):
        return mp.exp(lpre) * _betacf_mp(a, b, x)
    lpre2 = b * mp.log1p(-x) + a * mp.log(x) - mp.log(b) - (mp.loggamma(a) + mp.loggamma(b) - mp.loggamma(a + b))
    return 1 - mp.exp(lpre2) * _betacf_mp(b, a, 1 - x)


def ref_beta_mp(mu: float, phi: float, y: float) -> mp.mpf:
    """The published form at 50 digits, both cdfs from the continued fraction."""
    mu, phi, y = mp.mpf(mu), mp.mpf(phi), mp.mpf(y)
    a, b = mu * phi, (1 - mu) * phi
    half = 2 * mp.exp(mp.loggamma(2 * a) + mp.loggamma(2 * b) - mp.loggamma(2 * phi) - 2 * (mp.loggamma(a) + mp.loggamma(b) - mp.loggamma(phi))) / phi
    yc = min(max(y, mp.mpf(0)), mp.mpf(1))
    f = betainc_mp(a, b, yc)
    f1 = betainc_mp(a + 1, b, yc)
    return y * (2 * f - 1) + mu * (1 - 2 * f1) - half


def ref_zoib_mp(p: tuple[float, float, float], mu: float, phi: float, y: float) -> mp.mpf:
    """M1 at 50 digits with the published beta pieces."""
    p0, pm, p1 = (mp.mpf(v) for v in p)
    mu, phi, y = mp.mpf(mu), mp.mpf(phi), mp.mpf(y)
    a, b = mu * phi, (1 - mu) * phi
    s = 2 * mp.exp(mp.loggamma(2 * a) + mp.loggamma(2 * b) - mp.loggamma(2 * phi) - 2 * (mp.loggamma(a) + mp.loggamma(b) - mp.loggamma(phi))) / phi
    yc = min(max(y, mp.mpf(0)), mp.mpf(1))
    e_abs = y * (2 * betainc_mp(a, b, yc) - 1) + mu * (1 - 2 * betainc_mp(a + 1, b, yc))
    return p0 * abs(y) + p1 * abs(1 - y) + pm * e_abs - pm * pm * s - p0 * pm * mu - p1 * pm * (1 - mu) - p0 * p1


def quad_beta_mp(mu: float, phi: float, y: float) -> mp.mpf:
    """The integral definition (small concentrations only: mpmath's betainc)."""
    with mp.workdps(25):
        a, b = mp.mpf(mu) * phi, (1 - mp.mpf(mu)) * phi
        cdf = lambda x: mp.betainc(a, b, 0, x, regularized=True)  # noqa: E731
        y = mp.mpf(y)
        lo, hi = min(max(y, 0), 1), min(max(y, 0), 1)
        val = mp.quad(lambda x: cdf(x) ** 2, [0, lo]) if lo > 0 else 0
        val += mp.quad(lambda x: (1 - cdf(x)) ** 2, [hi, 1]) if hi < 1 else 0
        return val + max(-y, 0) + max(y - 1, 0)


def betainc_scipy(a: Tensor, b: Tensor, x: Tensor) -> Tensor:
    """scipy's (Boost) betainc in float64, as an accurate cdf for the float64 reference."""
    return torch.tensor(sc.betainc(a.double().numpy(), b.double().numpy(), x.double().numpy()))


# ------------------------------------------------------------------ the grid

PHI_LIST = [1e-2, 0.1, 1.0, 10.0, 100.0, 1e3, 1e4, 1e5, 1e6]
MU_LIST = [0.5, 0.1, 0.9, 1e-3]
KINDS = ["bulk", "tail 1e-6", "+10 sd", "-10 sd", "y -> 0", "y -> 1", "y = 0, 1", "outside"]
ROWS = 200


def make_rows(mu0: float, phi0: float, kind: str, seed: int, rows: int = ROWS):
    rng = np.random.default_rng(seed)
    mu = np.clip(mu0 * np.exp(rng.uniform(-0.05, 0.05, rows)), 1e-6, 1 - 1e-6)
    if mu0 > 0.5:
        mu = 1 - (1 - mu0) * np.exp(rng.uniform(-0.05, 0.05, rows))
    phi = phi0 * np.exp(rng.uniform(-0.05, 0.05, rows))
    # Rounded to float32 first: the targets are drawn for the rounded parameters.
    mu = mu.astype(np.float32).astype(np.float64)
    phi = phi.astype(np.float32).astype(np.float64)
    a, b = mu * phi, (1 - mu) * phi
    sd = np.sqrt(mu * (1 - mu) / (1 + phi))
    if kind == "bulk":
        y = sc.betaincinv(a, b, rng.uniform(1e-3, 0.999, rows))
    elif kind == "tail 1e-6":
        y = sc.betaincinv(a, b, np.where(rng.uniform(size=rows) < 0.5, 1e-6, 1 - 1e-6))
    elif kind == "+10 sd":
        y = mu + 10 * sd
    elif kind == "-10 sd":
        y = mu - 10 * sd
    elif kind == "y -> 0":
        y = 10.0 ** rng.uniform(-30, -3, rows)
    elif kind == "y -> 1":
        y = 1 - 10.0 ** rng.uniform(-7, -2, rows)
    elif kind == "y = 0, 1":
        y = np.where(rng.uniform(size=rows) < 0.5, 0.0, 1.0)
    elif kind == "outside":
        y = np.where(rng.uniform(size=rows) < 0.5, -rng.uniform(0, 1, rows), 1 + rng.uniform(0, 1, rows))
    else:
        raise ValueError(kind)
    return tuple(torch.tensor(v, dtype=F32) for v in (mu, phi, y))


def sd_of(mu: Tensor, phi: Tensor) -> Tensor:
    mu, phi = mu.double(), phi.double()
    return torch.sqrt(mu * (1 - mu) / (1 + phi))


def table_r() -> list[str]:
    out = [
        "R - float64 against the published form at 50 digits (cdfs by continued fraction),",
        "    6 rows per (concentration, proportion, target kind); 'scipy cdf': the centred",
        "    form with scipy's betainc in place of _math.betainc; 'quad': mpmath's",
        "    integral of the definition against the 50-digit reference (2 rows, phi <= 100)",
        "",
        "| phi | rows | centred, _math.betainc | centred, scipy cdf | published f64 | quad vs reference |",
        "|---|---|---|---|---|---|",
    ]
    for phi0 in PHI_LIST:
        worst = {"lib": 0.0, "sci": 0.0, "pub": 0.0, "quad": 0.0}
        n = 0
        for mi, mu0 in enumerate(MU_LIST):
            for j, kind in enumerate(KINDS):
                mu, phi, y = make_rows(mu0, phi0, kind, 300 + 10 * mi + j, rows=6)
                m64, p64, y64 = mu.double(), phi.double(), y.double()
                got = crps_beta(m64, p64, y64)
                got_s = crps_beta(m64, p64, y64, cdf=betainc_scipy)
                pub = crps_beta_published(m64, p64, y64)
                for i in range(len(y)):
                    ref = ref_beta_mp(mu[i].item(), phi[i].item(), y[i].item())
                    den = max(abs(float(ref)), 1e-3 * float(sd_of(mu[i], phi[i])))
                    worst["lib"] = max(worst["lib"], abs(got[i].item() - float(ref)) / den)
                    worst["sci"] = max(worst["sci"], abs(got_s[i].item() - float(ref)) / den)
                    worst["pub"] = max(worst["pub"], abs(pub[i].item() - float(ref)) / den)
                    n += 1
                    if i == 0 and phi0 <= 100 and kind in ("bulk", "outside") and mi < 2:
                        q = quad_beta_mp(mu[i].item(), phi[i].item(), y[i].item())
                        worst["quad"] = max(worst["quad"], float(abs(q - ref)) / den)
        quad = fmt(worst["quad"]) if phi0 <= 100 else "-"
        out.append(f"| {phi0:g} | {n} | {fmt(worst['lib'])} | {fmt(worst['sci'])} | {fmt(worst['pub'])} | {quad} |")
    return out


def table_p() -> list[str]:
    head = kleros.layers.IndependentBeta()
    out = [
        "P - float32 against float64 on the same inputs (same code, _math.betainc), relative",
        "    to max(score, 1e-3 sd), worst over the 4 proportions; 'truth': float32 against",
        "    the float64 centred form with scipy's cdf; published form in float32 against the",
        "    float64 centred form; log_prob: |lp32 - lp64| / (1 + |lp64|), inside (0, 1)",
        "",
        "| phi | target | centred f32 | centred f32 vs truth | published f32 | log_prob | neg / non-finite (centred) | neg (published) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for phi0 in PHI_LIST:
        for j, kind in enumerate(KINDS):
            w = {"c": 0.0, "t": 0.0, "p": 0.0, "lp": 0.0, "neg": 0, "nf": 0, "negp": 0}
            for mi, mu0 in enumerate(MU_LIST):
                mu, phi, y = make_rows(mu0, phi0, kind, 5000 + 100 * mi + j + int(math.log10(phi0) * 7))
                ref = crps_beta(mu.double(), phi.double(), y.double())
                truth = crps_beta(mu.double(), phi.double(), y.double(), cdf=betainc_scipy)
                got = crps_beta(mu, phi, y)
                pub = crps_beta_published(mu, phi, y)
                floor = 1e-3 * sd_of(mu, phi)
                w["c"] = max(w["c"], float(rel_err(got, ref, floor).max()))
                w["t"] = max(w["t"], float(rel_err(got, truth, floor).max()))
                w["p"] = max(w["p"], float(rel_err(pub, ref, floor).nan_to_num(1e30).max()))
                w["neg"] += int((got < 0).sum())
                w["nf"] += int((~torch.isfinite(got)).sum())
                w["negp"] += int((pub < 0).sum())
                inside = (y > 0) & (y < 1)
                if bool(inside.any()):
                    p32 = {"proportion": mu, "concentration": phi}
                    p64 = {"proportion": mu.double(), "concentration": phi.double()}
                    lp64 = head.log_prob(p64, y.double())
                    lp32 = head.log_prob(p32, y)
                    ok = inside & torch.isfinite(lp64)
                    if bool(ok.any()):
                        w["lp"] = max(w["lp"], float(((lp32.double() - lp64).abs() / (1 + lp64.abs()))[ok].max()))
            out.append(
                f"| {phi0:g} | {kind} | {fmt(w['c'])} | {fmt(w['t'])} | {fmt(w['p'])} | {fmt(w['lp'])} | "
                f"{w['neg']} / {w['nf']} | {w['negp']} |"
            )
    return out


def table_g() -> list[str]:
    out = [
        "G - gradients: non-finite (float32); mu d/dmu and phi d/dphi, float32 against",
        "    float64, relative to max(|.|, 1e-3 sd); d/dy against 2F - 1 with scipy's F,",
        "    float32 split into targets that are normal floats and subnormal ones (< 1.2e-38)",
        "",
        "| phi | non-finite | d/dmu f32 | d/dphi f32 | dy f32 (normal y) | dy f32 (subnormal y) | dy f64 |",
        "|---|---|---|---|---|---|---|",
    ]
    for phi0 in PHI_LIST:
        w = {"nf": 0, "dm": 0.0, "dp": 0.0, "dy32": 0.0, "dy32s": 0.0, "dy64": 0.0}
        for mi, mu0 in enumerate(MU_LIST):
            for j, kind in enumerate(KINDS):
                mu, phi, y = make_rows(mu0, phi0, kind, 9000 + 100 * mi + j)
                grads = {}
                for dt in (F32, F64):
                    m, p, yy = (v.to(dt).clone().requires_grad_() for v in (mu, phi, y))
                    grads[dt] = torch.autograd.grad(crps_beta(m, p, yy).sum(), (m, p, yy))
                w["nf"] += sum(int((~torch.isfinite(g)).sum()) for g in grads[F32])
                sd = sd_of(mu, phi)
                for idx, key, par in ((0, "dm", mu.double()), (1, "dp", phi.double())):
                    e = rel_err(grads[F32][idx].double() * par, grads[F64][idx] * par, 1e-3 * sd)
                    w[key] = max(w[key], float(e.nan_to_num(1e30).max()))
                a, b = (mu * phi).double().numpy(), ((1 - mu) * phi).double().numpy()
                f = torch.tensor(sc.betainc(a, b, np.clip(y.double().numpy(), 0, 1)))
                exact = 2 * f - 1
                e32 = (grads[F32][2].double() - exact).abs()
                sub = (y > 0) & (y < torch.finfo(F32).tiny)
                w["dy32"] = max(w["dy32"], float(torch.where(sub, 0.0, e32).max()))
                w["dy32s"] = max(w["dy32s"], float(torch.where(sub, e32, 0.0).max()))
                w["dy64"] = max(w["dy64"], float((grads[F64][2] - exact).abs().max()))
        out.append(
            f"| {phi0:g} | {w['nf']} | {fmt(w['dm'])} | {fmt(w['dp'])} | {fmt(w['dy32'])} | {fmt(w['dy32s'])} | {fmt(w['dy64'])} |"
        )
    return out


def table_a6() -> list[str]:
    out = [
        "G' - gradient in the raw values (design 0011 A6): raw ~ N(0, s^2), y drawn from the",
        "    head, |g32 - g64| / (1 + |g64|), 20000 rows",
        "",
        "| raw scale s | beta | non-finite (f32) | zero-one inflated (M2) | non-finite (f32) |",
        "|---|---|---|---|---|",
    ]
    for spread in (1.0, 3.0):
        row = [f"{spread:g}"]
        for name in ("IndependentBeta", "IndependentZeroOneInflatedBeta"):
            g = torch.Generator().manual_seed(5)
            head = getattr(kleros.layers, name)()
            raw32 = spread * torch.randn(20000, head.input_size, generator=g)
            grads, y32 = [], None
            for dt in (F32, F64):
                h = getattr(kleros.layers, name)().to(dt)
                raw = raw32.to(dt).clone().requires_grad_()
                p = h(raw)
                if y32 is None:
                    y32 = h.sample(p, generator=g)
                if name == "IndependentBeta":
                    c = crps_beta(p["proportion"], p["concentration"], y32.to(dt))
                else:
                    c = crps_zoib(p["gate_logits"], p["proportion"], p["concentration"], y32.to(dt))
                c.sum().backward()
                grads.append(raw.grad.double())
            e = (grads[0] - grads[1]).abs() / (1 + grads[1].abs())
            row += [fmt(float(e.nan_to_num(1e30).max())), str(int((~torch.isfinite(grads[0])).sum()))]
        out.append("| " + " | ".join(row) + " |")
    return out


# ------------------------------------------------------------------ zero-one inflated

GATES = {  # (p0, pm, p1)
    "beta-dominated (0.05, 0.9, 0.05)": (0.05, 0.9, 0.05),
    "balanced (0.3, 0.4, 0.3)": (0.3, 0.4, 0.3),
    "atom at 0 dominates (0.98, 0.01, 0.01)": (0.98, 0.01, 0.01),
    "tiny beta (0.4999, 2e-4, 0.4999)": (0.4999, 2e-4, 0.4999),
    "tiny atoms (1e-6, 1 - 2e-6, 1e-6)": (1e-6, 1 - 2e-6, 1e-6),
}
Z_PHI = [0.1, 10.0, 1e3, 1e6]


def table_z() -> list[str]:
    out = [
        "Z - zero-one inflated beta: M1 (E-form) and M2 (integral split) in float32 against",
        "    float64 M2 on the same inputs, relative to max(score, 1e-3 sd_Z), sd_Z the sd of",
        "    the mixture; worst over proportions 0.5, 0.1, 1e-3 and all target kinds;",
        "    R: float64 M2 against M1 at 50 digits (3 rows per cell)",
        "",
        "| gate | phi | M2 f32 | M1 f32 | negative M2 / M1 | R: M2 f64 vs mp |",
        "|---|---|---|---|---|---|",
    ]
    for gname, gate in GATES.items():
        logits = torch.log(torch.tensor(gate, dtype=F64))
        for phi0 in Z_PHI:
            w = {"m2": 0.0, "m1": 0.0, "n2": 0, "n1": 0, "r": 0.0}
            for mi, mu0 in enumerate([0.5, 0.1, 1e-3]):
                for j, kind in enumerate(KINDS):
                    mu, phi, y = make_rows(mu0, phi0, kind, 11000 + 100 * mi + j)
                    lg32 = logits.to(F32).expand(len(y), 3)
                    lg64 = lg32.double()
                    ref = crps_zoib(lg64, mu.double(), phi.double(), y.double(), "M2")
                    probs = F_.softmax(lg64, -1)
                    p0, pm, p1 = probs[:, 0], probs[:, 1], probs[:, 2]
                    m = mu.double()
                    mean = pm * m + p1
                    var = p0 * mean**2 + p1 * (1 - mean) ** 2 + pm * (m * (1 - m) / (1 + phi.double()) + (m - mean) ** 2)
                    floor = 1e-3 * torch.sqrt(var)
                    for form in ("M2", "M1"):
                        got = crps_zoib(lg32, mu, phi, y, form)
                        key = form.lower()
                        w[key] = max(w[key], float(rel_err(got, ref, floor).nan_to_num(1e30).max()))
                        w["n" + form[1]] += int((got < 0).sum())
                    if j in (0, 4, 6):
                        for i in range(3):
                            r = ref_zoib_mp(tuple(probs[i].tolist()), mu[i].item(), phi[i].item(), y[i].item())
                            w["r"] = max(w["r"], abs(ref[i].item() - float(r)) / max(abs(float(r)), floor[i].item()))
            out.append(
                f"| {gname} | {phi0:g} | {fmt(w['m2'])} | {fmt(w['m1'])} | {w['n2']} / {w['n1']} | {fmt(w['r'])} |"
            )
    return out


def table_c() -> list[str]:
    torch.set_num_threads(1)
    n = 4000
    out = [
        "C - cost, 4000 elements, float32, one thread, forward + backward, median of 50",
        "",
        "| head | nll | centred CRPS | published CRPS |",
        "|---|---|---|---|",
    ]
    for name in ("IndependentBeta", "IndependentZeroOneInflatedBeta"):
        head = getattr(kleros.layers, name)()
        g = torch.Generator().manual_seed(0)
        raw = torch.randn(n, head.input_size, generator=g)
        p = {k: v.detach().clone().requires_grad_() for k, v in head(raw).items()}
        with torch.no_grad():
            y = head.sample(p, generator=g)
        params = list(p.values())
        t_nll = time_ms(lambda: head.nll(p, y), params)
        if name == "IndependentBeta":
            t_c = time_ms(lambda: crps_beta(p["proportion"], p["concentration"], y), params)
            t_p = time_ms(lambda: crps_beta_published(p["proportion"], p["concentration"], y), params[:2])
            out.append(f"| {name} | {t_nll:.3f} ms | {t_c:.2f} ms ({t_c / t_nll:.0f}x) | {t_p:.2f} ms ({t_p / t_nll:.0f}x) |")
        else:
            t_c = time_ms(lambda: crps_zoib(p["gate_logits"], p["proportion"], p["concentration"], y), params)
            t_1 = time_ms(lambda: crps_zoib(p["gate_logits"], p["proportion"], p["concentration"], y, "M1"), params)
            out.append(f"| {name} | {t_nll:.3f} ms | M2 {t_c:.2f} ms ({t_c / t_nll:.0f}x) | M1 {t_1:.2f} ms ({t_1 / t_nll:.0f}x) |")
    return out


def main() -> None:
    parts = sys.argv[1:] or ["R", "P", "G", "A6", "Z", "C"]
    tables = {"R": table_r, "P": table_p, "G": table_g, "A6": table_a6, "Z": table_z, "C": table_c}
    lines: list[str] = []
    for part in parts:
        lines += tables[part]() + [""]
    print("\n".join(lines))


if __name__ == "__main__":
    main()
