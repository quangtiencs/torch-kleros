"""Draft design 0026: centred CRPS of the Poisson and negative binomial heads.

Research prototype, not library code. Every function takes the distribution parameters of
the head (``rate`` for ``IndependentPoisson``; ``rate`` = mean and ``concentration`` = r
for ``IndependentNegativeBinomial``, NB2) and a real target ``y``, and returns the score
per element in the dtype of its inputs.

Notation: ``n = floor(y)``, ``F(n) = P(X <= n)``, ``Q(n) = 1 - F(n)``, ``f(n) = P(X = n)``,
``mu = E X``, ``D = E|X - X'| / 2`` and ``S0 = E min(X, X') = mu - D``; ``S0`` is also the
score at ``y = 0``. Two exact forms of the score (NOTES.md, section 2):

- form A, around the mean: ``(y - mu)(2F(n) - 1) + 2 mu fr(n) - D``,
- form B, around 0:        ``S0 - y + 2 y F(n) - 2 mu G(n)``,

with ``fr(n) = (1 + n/r) f(n)`` (``f(n)`` for the Poisson) and
``G(n) = F_{r+1}(n - 1) = F(n) - fr(n)``, the cdf of the NB with shape ``r + 1`` at
``n - 1`` (``F(n - 1)`` for the Poisson). ``G`` is what the incomplete gamma or beta function
returns; ``F = G + fr`` and ``Q = Gc - fr`` with ``Gc = 1 - G`` follow without
cancellation on the side that matters.
"""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
import torch
from scipy import special as sc
from torch import Tensor

import kleros
from kleros import _math


def _set_math(name, value):
    """Bind ``kleros._math.<name>`` to ``value`` wherever ``kleros._math`` binds it.

    ``_math`` was one file when this prototype ran; it is a package since design 0044,
    and its modules import names from one another, so setting the package's attribute
    alone would not reach them. This binds the name in the package and in every module of
    it that holds the name, as one assignment did in the single file.
    """
    import importlib

    from kleros import _math as package

    setattr(package, name, value)
    for module in sorted(set(package._WHERE.values())):
        module = importlib.import_module(module)
        if name in vars(module):
            setattr(module, name, value)

F64 = torch.float64
INV_2PI = 1 / (2 * math.pi)

# ------------------------------------------------------------------------------ cdf parts


def _poisson_g(lam: Tensor, n: Tensor, cdf: str) -> tuple[Tensor, Tensor]:
    """Return ``G = F(n - 1)`` and ``Gc = P(X >= n)`` of the Poisson distribution.

    ``F(n - 1) = Q_gamma(n, lam)`` and ``P(X >= n) = P_gamma(n, lam)``. ``n <= 0``: 0 and 1.
    ``cdf``: ``"kleros"`` (``_math.log_gammainc_pair`` in the input dtype), ``"kleros64"``
    (the same in float64, cast back), ``"kleros1"`` (one ``_math.gammainc``), ``"torch"``
    (``torch.special.gammainc``/``gammaincc``), ``"exact"`` (scipy, float64, no gradient in
    ``lam``; only to isolate the error of the formula).
    """
    pos = n >= 1
    a = torch.where(pos, n, torch.ones_like(n))
    if cdf == "exact":
        av, lv = a.double().numpy(), lam.detach().double().numpy()
        g = torch.as_tensor(sc.gammaincc(av, lv), dtype=lam.dtype)
        gc = torch.as_tensor(sc.gammainc(av, lv), dtype=lam.dtype)
    elif cdf == "torch":  # torch.special: gradient in lam only, which is all we need
        a = a.detach()  # torch has no derivative in the shape; n is data
        g, gc = torch.special.gammaincc(a, lam), torch.special.gammainc(a, lam)
    elif cdf == "kleros1":  # one call of the ONNX-safe series, absolute accuracy
        gc = _math.gammainc(a, lam)
        g = 1 - gc
    else:
        dt = F64 if cdf == "kleros64" else lam.dtype
        log_p, log_q = _math.log_gammainc_pair(a.to(dt), lam.to(dt))
        g, gc = torch.exp(log_q).to(lam.dtype), torch.exp(log_p).to(lam.dtype)
    return torch.where(pos, g, torch.zeros_like(g)), torch.where(pos, gc, torch.ones_like(gc))


def _nb_g(mu: Tensor, r: Tensor, n: Tensor, cdf: str) -> tuple[Tensor, Tensor]:
    """Return ``G = I_p(r + 1, n)`` and ``Gc = 1 - G`` (``n <= 0``: 0 and 1)."""
    pos = n >= 1
    b = torch.where(pos, n, torch.ones_like(n))
    if cdf == "exact":
        rv, bv = r.detach().double().numpy(), b.double().numpy()
        mv = mu.detach().double().numpy()
        pv, qv = rv / (rv + mv), mv / (rv + mv)
        g = torch.as_tensor(sc.betainc(rv + 1, bv, pv), dtype=mu.dtype)
        gc = torch.as_tensor(sc.betainc(bv, rv + 1, qv), dtype=mu.dtype)
    else:
        dt = F64 if cdf == "kleros64" else mu.dtype
        m, rr = mu.to(dt), r.to(dt)
        p, q = rr / (rr + m), m / (rr + m)
        g = _math.betainc(rr + 1, b.to(dt), p, q).to(mu.dtype)
        gc = 1 - g
    return torch.where(pos, g, torch.zeros_like(g)), torch.where(pos, gc, torch.ones_like(gc))


_POISSON = kleros.layers.IndependentPoisson()
_NB = kleros.layers.IndependentNegativeBinomial()


def head_log_pmf(kind: str, params: dict[str, Tensor], n: Tensor) -> Tensor:
    """The head's own ``log_prob`` (for comparison)."""
    head = _POISSON if kind == "poisson" else _NB
    return head._log_prob(params, n)


def _poisson_pmf(lam: Tensor, n: Tensor) -> Tensor:
    """``f(n)`` for counts ``n >= 0``, with the divergence in the difference ``n - lam``.

    ``f(n) = exp(-lam psi((n - lam)/lam) - rem(n)) / sqrt(2 pi n)``, ``psi(t) = (1 + t)
    log1p(t) - t`` (``_math.log1p_bregman``, a series below ``|t| = 0.1``), ``rem`` the
    Stirling remainder. ``n - lam`` of two float32 numbers is exact within a factor 2 of
    each other, so ``lam psi`` keeps its relative accuracy; the head's ``log_prob`` forms
    ``lam / n - 1`` instead, which carries an absolute error of about ``eps |n - lam|``
    (1e-5 at a mean of 1e6, NOTES.md, 4). The prefactor is a square root, not the log of
    ``2 pi n`` (of size 15 at 1e6) inside the exponent.
    """
    k = n.clamp(min=1.0)
    t = (k - lam) / lam
    f = torch.exp(-lam * _math.log1p_bregman(t) - _math.stirling_rem(k)) * torch.rsqrt(
        2 * math.pi * k
    )
    return torch.where(n == 0, torch.exp(-lam), f)


NB_SERIES_T = 0.5
NB_SERIES_TERMS = {torch.float32: 30, torch.float64: 56}


def _nb_divergence(mu: Tensor, r: Tensor, n: Tensor) -> Tensor:
    """``D(n) = n log(n / mu) - (n + r) log((n + r) / (mu + r)) >= 0``, centred, ``n >= 1``.

    With ``t = (n - mu) / mu`` from the difference and ``q = mu / (mu + r)``: below
    ``|t| = 0.5`` the series (30 terms in float32, 56 in float64) ``mu sum_k (-1)^k t^k (1 - q^(k-1)) / (k (k - 1))``, whose
    leading term is ``mu r t^2 / (2 (mu + r))`` and whose terms fall by ``|t|``;
    elsewhere whichever of ``-r log1p(t) - (n + r) log1p(beta)``,
    ``beta = -r (n - mu) / ((mu + r) n)``, and ``mu psi(t) - (mu + r) psi(mu t / (mu + r))``
    has the smaller terms (the first suits ``r`` below the spread, the second above).
    """
    delta = n - mu
    t = delta / mu
    log_q = -torch.log1p(r / mu)
    ts = torch.where(t.abs() < NB_SERIES_T, t, torch.zeros_like(t))
    acc = torch.zeros_like(ts)
    for k in range(NB_SERIES_TERMS.get(mu.dtype, 10), 1, -1):
        coef = -torch.expm1((k - 1) * log_q) / (k * (k - 1))
        acc = (acc + (-1) ** k * coef) * ts
    series = mu * acc * ts
    # log1p(t) = log(n / mu); below t = -1/2 as a difference of logs, which stays finite
    # where t rounds to -1 (mu above 2^24 n in float32).
    far = t < -0.5
    lt = torch.where(far, torch.log(n) - torch.log(mu), torch.log1p(torch.where(far, 0 * t, t)))
    beta = -r * delta / ((mu + r) * n)
    # 1 + beta = mu (n + r) / ((mu + r) n): below beta = -1/2 as a difference of logs,
    # finite where beta rounds to -1 (mu far below n and r).
    low = beta < -0.5
    lb = torch.where(
        low,
        torch.log(mu) + torch.log(n + r) - torch.log(mu + r) - torch.log(n),
        torch.log1p(torch.where(low, 0 * beta, beta)),
    )
    small_r = -r * lt - (n + r) * lb
    b = delta / (mu + r)
    pa, pb = mu * _math.log1p_bregman(t), (mu + r) * _math.log1p_bregman(b)
    large_r = pa - pb
    use_small = r * lt.abs() + (n + r) * lb.abs() < pa + pb
    direct = torch.where(use_small, small_r, large_r)
    return torch.where(t.abs() < NB_SERIES_T, series, direct).clamp(min=0.0)


def _nb_log_pmf(mu: Tensor, r: Tensor, n: Tensor) -> Tensor:
    """``log f(n)``: ``-D(n) + (log r - log n - log(n + r))/2 - log(2 pi)/2 + rem(n + r)
    - rem(n) - rem(r)`` for ``n >= 1`` (Stirling's formula for the three ``lgamma``);
    ``-r log1p(mu / r)`` at 0."""
    k = n.clamp(min=1.0)
    lp = (
        -_nb_divergence(mu, r, k)
        + 0.5 * (torch.log(r) - torch.log(k) - torch.log(k + r))
        - _math.LOG_SQRT_2PI
        + (_math.stirling_rem(k + r) - _math.stirling_rem(k) - _math.stirling_rem(r))
    )
    return torch.where(n == 0, -r * torch.log1p(mu / r), lp)


def _nb_fr(mu: Tensor, r: Tensor, n: Tensor) -> Tensor:
    """``fr(n) = (1 + n/r) f(n) = f_{r+1}(n) / p`` for counts ``n >= 0``.

    ``r >= 1``: ``exp(-D(n) + rem(n + r) - rem(n) - rem(r)) sqrt((n + r) / (2 pi n r))``,
    the prefactor as a square root rather than logs of size ``log n`` in the exponent.
    ``r < 1``: ``fr`` is of order 1 in a heavy tail where ``f(n)`` is not, and is
    ``p^r q^n Gamma(n + 1 + r) / (Gamma(1 + r) n!)``, written with Stirling's formula for
    ``lgamma(n + 1 + r) - lgamma(n + 1)`` as
    ``exp(r log((n + 1 + r) p) + (n + 1/2) log1p(r / (n + 1)) - r - n log1p(r / mu)
    + rem(n + 1 + r) - rem(n + 1) - lgamma(1 + r))``: every term is of order
    ``r log(n r / mu)``, ``r`` or ``n r / mu``, none of order ``log n``. ``n = 0``: ``p^r``.
    """
    k = n.clamp(min=1.0)
    big = r >= 1
    rb = torch.where(big, r, torch.ones_like(r))
    rem = _math.stirling_rem(k + rb) - _math.stirling_rem(k) - _math.stirling_rem(rb)
    fr_big = torch.exp(-_nb_divergence(mu, rb, k) + rem) * torch.sqrt(
        (k + rb) / (2 * math.pi * k * rb)
    )
    rs = torch.where(big, torch.full_like(r, 0.5), r)
    k1 = n + 1
    # -r log1p(mu / r) + r log(n + 1 + r) = r log((n + 1 + r) p): one log, of size
    # r log(n r / mu), instead of two of size r log(mu / r) that cancel.
    ps = rs / (rs + mu)
    fr_small = torch.exp(
        rs * torch.log((k1 + rs) * ps)
        + (n + 0.5) * torch.log1p(rs / k1)
        - rs
        - n * torch.log1p(rs / mu)
        + (_math.stirling_rem(k1 + rs) - _math.stirling_rem(k1))
        - torch.lgamma(1 + rs)
    )
    at0 = torch.exp(-r * torch.log1p(mu / r))
    return torch.where(n == 0, at0, torch.where(big, fr_big, fr_small))


# ------------------------------------------------------------------- Poisson: D and S0

# t = 2 lam <= POISSON_SERIES_T: S0 from the positive series; above, S0 = lam - D.
POISSON_SERIES_T = 2.0
POISSON_SERIES_TERMS = {torch.float32: 16, torch.float64: 28}


def _poisson_g_coeffs(terms: int) -> tuple[float, ...]:
    """``a_m = (1 - C(m, floor(m/2)) / 2^m) / m!`` for ``m = 1 .. terms``, all >= 0."""
    return tuple(
        (1 - math.comb(m, m // 2) / 2.0**m) / math.factorial(m) for m in range(1, terms + 1)
    )


# From t = 2 lam >= POISSON_ASYMPTOTIC_T, D from the asymptotic series of i0e + i1e; the
# first omitted term is below 3e-11 (float32, 8 terms at t = 20) and 1e-23 (float64, 16
# terms at t = 60) of the sum.
POISSON_ASYMPTOTIC = {torch.float32: (20.0, 8), torch.float64: (60.0, 16)}


def _bessel_sum_coeffs(terms: int) -> tuple[float, ...]:
    """``s_k`` with ``sqrt(2 pi t) (i0e(t) + i1e(t)) ~ sum_k s_k t^-k`` (Hankel's series)."""

    def c(nu: int, k: int) -> Fraction:
        num = Fraction(1)
        for j in range(1, k + 1):
            num *= 4 * nu * nu - (2 * j - 1) ** 2
        return (-1) ** k * num / (math.factorial(k) * 8**k)

    return tuple(float(c(0, k) + c(1, k)) for k in range(terms))


def poisson_spread(lam: Tensor) -> tuple[Tensor, Tensor]:
    """Return ``D = E|X - X'| / 2`` and ``S0 = E min(X, X')`` of the Poisson distribution.

    ``D = lam e^{-2 lam} (I0(2 lam) + I1(2 lam)) = lam (i0e(t) + i1e(t))``, ``t = 2 lam``,
    a product of positive factors, with ``dD/dlam = i0e(t)``. From ``t = 20`` (float32)
    or 60 (float64), ``D = sqrt(lam / (4 pi)) sum_k s_k t^-k`` (Hankel's asymptotic
    series): torch's backward of ``i0e`` and ``i1e`` forms ``i1e - i0e``, which cancels to
    a relative error of about ``eps t`` (3 % at ``lam = 1e6`` in float32), while the
    gradient of the series keeps its digits. ``S0 = lam g(t)`` with
    ``g(t) = 1 - e^{-t}(I0(t) + I1(t)) = e^{-t} sum_{m>=1} a_m t^m``, every ``a_m >= 0``
    (``C(m, floor(m/2)) <= 2^m``): for ``t <= 2`` the series, which keeps ``S0 ~ lam^2``
    accurate as ``lam -> 0`` where ``lam - D`` cancels; above, ``lam - D``, which loses at
    most one bit (``g(2) = 0.476``).
    """
    t = 2 * lam
    t_asym, terms = POISSON_ASYMPTOTIC.get(lam.dtype, POISSON_ASYMPTOTIC[torch.float32])
    large = t >= t_asym
    tb = torch.where(large, t, torch.full_like(t, t_asym))
    inv = 1 / tb
    acc = torch.zeros_like(tb)
    for c in reversed(_bessel_sum_coeffs(terms)):
        acc = acc * inv + c
    lb = torch.where(large, lam, torch.full_like(lam, t_asym / 2))
    d_asym = torch.sqrt(lb / (4 * math.pi)) * acc
    tm = torch.where(large, torch.ones_like(t), t)
    d_bessel = lam * (torch.special.i0e(tm) + torch.special.i1e(tm))
    d_direct = torch.where(large, d_asym, d_bessel)
    small = t <= POISSON_SERIES_T
    ts = torch.where(small, t, torch.ones_like(t))
    acc = torch.zeros_like(ts)
    for c in reversed(_poisson_g_coeffs(POISSON_SERIES_TERMS.get(lam.dtype, 16))):
        acc = (acc + c) * ts
    g_small = torch.exp(-ts) * acc
    s0 = torch.where(small, lam * g_small, lam - d_direct)
    d = torch.where(small, lam - lam * g_small, d_direct)  # lam (1 - g): no cancellation
    return d, s0


# ---------------------------------------------------- negative binomial: D and S0 by quadrature

# D: trapezoidal rule in v on [0, D_V] with step D_H, u = w sinh(v), w the peak width.
# S0: trapezoidal rule in x = log(tau) on [xc - S_LOW, xc + S_HIGH] with step S_H,
# xc = -log(1 + kappa max(r, 1)) / 2. By dtype (NOTES.md, 2.3).
NB_QUAD = {
    torch.float32: dict(d_v=16.0, d_h=0.27, s_low=17.0, s_high=20.0, s_h=0.5),
    torch.float64: dict(d_v=32.0, d_h=0.135, s_low=37.0, s_high=42.0, s_h=0.25),
}


def nb_spread(mu: Tensor, r: Tensor, quad: dict | None = None) -> tuple[Tensor, Tensor]:
    """Return ``D = E|X - X'| / 2`` and ``S0 = E min(X, X')`` of the NB2 distribution.

    With ``beta = 1 + 2 mu / r`` and ``kappa = beta^2 - 1 = 4 m (1 + m)``, ``m = mu / r``
    (NOTES.md, 2.3):

    ``D = (r kappa / (pi beta)) int_0^inf (1 + u^2)^-(r + 1) (1 + u^2 / beta^2)^(r - 1) du``

    (the Fourier formula integrated by parts), with ``log g = -2 log1p(u^2) - (r - 1)
    log1p(kappa u^2 / (beta^2 + u^2))``, on ``u = w sinh(v)``,
    ``w = 1/sqrt(1 + r kappa / beta^2)`` the width of the peak, which puts the
    near-Gaussian peak of large ``r kappa`` in the linear part of the map and the
    algebraic tail of small ``r`` in its exponential part; the integrand is even in ``v``.

    ``S0 = 1/(2 pi) int_0^inf |1 - phi|^2 / tau^2 dtau``, ``phi = ((1 - i tau)/(1 - i beta
    tau))^r``, ``|1 - phi|^2 = expm1(-rL/2)^2 + 4 exp(-rL/2) sin^2(r theta / 2)``,
    ``L = log1p(kappa tau^2 / (1 + tau^2))``, ``theta = atan(2 m tau / (1 + beta tau^2))``,
    on ``x = log tau``; used where ``D >= mu / 2``, elsewhere ``S0 = mu - D``.
    """
    qd = quad or NB_QUAD.get(mu.dtype, NB_QUAD[torch.float32])
    m = mu / r
    kappa = 4 * m * (1 + m)
    beta = 1 + 2 * m
    # D.
    h = qd["d_h"]
    v = torch.arange(0.0, qd["d_v"] + h / 2, h, dtype=mu.dtype, device=mu.device)
    wts = torch.full_like(v, h)
    wts[0] = h / 2
    rr, bb = r[..., None], beta[..., None]
    kk = kappa[..., None]
    with torch.no_grad():  # the width of the peak in u; the integral does not depend on it
        w = torch.rsqrt(1 + rr * kk / (bb * bb))
    u = w * torch.sinh(v)
    u2 = u * u
    # log((1 + u^2) / (1 + u^2 / beta^2)) = log1p(kappa u^2 / (beta^2 + u^2)): the two
    # powers of size r never cancel.
    log_g = -2 * torch.log1p(u2) - (rr - 1) * torch.log1p(kk * u2 / (bb * bb + u2))
    integral = (torch.exp(log_g) * torch.cosh(v) * wts).sum(-1) * w[..., 0]
    d = r * kappa / (math.pi * beta) * integral
    # S0.
    h = qd["s_h"]
    with torch.no_grad():  # where the nodes sit; the integral does not depend on it
        xc = -0.5 * torch.log1p(kappa * torch.clamp(r, min=1.0))
    k = torch.arange(-qd["s_low"], qd["s_high"] + h / 2, h, dtype=mu.dtype, device=mu.device)
    x = xc[..., None] + k
    tau = torch.exp(x)
    s = torch.sigmoid(2 * x)
    mm = m[..., None]
    rl = rr * torch.log1p(kk * s)
    theta = torch.atan(2 * mm * tau / (1 + bb * tau * tau))
    s0_int = torch.expm1(-0.5 * rl) ** 2 + 4 * torch.exp(-0.5 * rl) * torch.sin(0.5 * rr * theta) ** 2
    s0_quad = h / (2 * math.pi) * (s0_int * torch.exp(-x)).sum(-1)
    s0 = torch.where(d >= 0.5 * mu, s0_quad, mu - d)
    return d, s0


# --------------------------------------------------------------------------- the scores


def _combine(mu, d, s0, y, n, f_r, g, gc, form_b):
    """Forms A and B from the pieces; ``F = G + fr``, ``Q = Gc - fr``.

    Returns the score and the two remainders ``e_abs = E|X - y|`` (form A without ``- D``)
    and ``r_b = -y + 2 y F(n) - 2 mu G(n)`` (form B without ``S0``), for compositions.
    """
    big_f = g + f_r
    big_q = gc - f_r
    odd = torch.where(big_f <= 0.5, 2 * big_f - 1, 1 - 2 * big_q)  # 2F(n) - 1
    neg = n < 0
    odd = torch.where(neg, -torch.ones_like(odd), odd)
    big_f = torch.where(neg, torch.zeros_like(big_f), big_f)
    f_r = torch.where(neg, torch.zeros_like(f_r), f_r)
    e_abs = (y - mu) * odd + 2 * mu * f_r
    r_b = -y + 2 * y * big_f - 2 * mu * g
    score = torch.where(form_b, s0 + r_b, e_abs - d).clamp(min=0.0)
    return score, e_abs, r_b


def poisson_pieces(lam: Tensor, y: Tensor, cdf: str = "kleros") -> dict[str, Tensor]:
    """mu, D, S0, the score, ``E|X - y|``, ``r_b`` and the form used, for the Poisson."""
    n = torch.floor(y)
    d, s0 = poisson_spread(lam)
    g, gc = _poisson_g(lam, n, cdf)
    f = _poisson_pmf(lam, n.clamp(min=0.0))
    form_b = 2 * lam <= POISSON_SERIES_T
    score, e_abs, r_b = _combine(lam, d, s0, y, n, f, g, gc, form_b)
    return dict(mu=lam, d=d, s0=s0, crps=score, e_abs=e_abs, r_b=r_b, form_b=form_b)


def nb_pieces(mu: Tensor, r: Tensor, y: Tensor, cdf: str = "kleros", quad=None):
    """The same pieces for the NB2 distribution (mean ``mu``, shape ``r``)."""
    n = torch.floor(y)
    d, s0 = nb_spread(mu, r, quad)
    g, gc = _nb_g(mu, r, n, cdf)
    nn = n.clamp(min=0.0)
    f_r = _nb_fr(mu, r, nn)
    form_b = d >= 0.5 * mu
    score, e_abs, r_b = _combine(mu, d, s0, y, n, f_r, g, gc, form_b)
    return dict(mu=mu, d=d, s0=s0, crps=score, e_abs=e_abs, r_b=r_b, form_b=form_b)


def crps_poisson(lam: Tensor, y: Tensor, cdf: str = "kleros") -> Tensor:
    """Centred CRPS of the Poisson distribution with mean ``lam`` at a real target ``y``."""
    return poisson_pieces(lam, y, cdf)["crps"]


def crps_nb(mu: Tensor, r: Tensor, y: Tensor, cdf: str = "kleros", quad=None) -> Tensor:
    """Centred CRPS of the NB2 distribution (mean ``mu``, shape ``r``) at a real ``y``."""
    return nb_pieces(mu, r, y, cdf, quad)["crps"]


# ------------------------------------------------------------------ the published forms


def crps_poisson_published(lam: Tensor, y: Tensor) -> Tensor:
    """Wei and Held (2014): ``(y - lam)(2F(y) - 1) + 2 lam f(floor y) - lam e^{-2lam}(I0 + I1)``.

    As printed, with torch's special functions in the input dtype: ``F`` from
    ``torch.special.gammaincc``, ``f`` from ``exp(n log lam - lam - lgamma(n + 1))``, and
    ``e^{-2 lam} I_k(2 lam)`` from ``i0e``/``i1e`` (the unscaled product overflows).
    """
    n = torch.floor(y).clamp(min=0.0)
    big_f = torch.where(y >= 0, torch.special.gammaincc(n + 1, lam), torch.zeros_like(lam))
    f = torch.where(y >= 0, torch.exp(n * torch.log(lam) - lam - torch.lgamma(n + 1)), 0 * lam)
    t = 2 * lam
    return (y - lam) * (2 * big_f - 1) + 2 * lam * f - lam * (
        torch.special.i0e(t) + torch.special.i1e(t)
    )


def crps_nb_published(mu: Tensor, r: Tensor, y: Tensor) -> Tensor:
    """Wei and Held (2014), as collected by Jordan et al. (2019), with ``p = r / (r + mu)``.

    ``y(2F(y) - 1) - r (1 - p)/p^2 [p (2 F_{r+1}(y - 1) - 1) + 2F1(r + 1, 1/2; 2; -4(1 - p)/p^2)]``.
    Torch has neither the incomplete beta nor ``2F1``: both come from scipy in float64 and
    are rounded to the input dtype (the most favourable reading); the arithmetic is in the
    input dtype. No gradient.
    """
    dt = mu.dtype
    p = r / (r + mu)
    n = torch.floor(y)
    rv, mv, nv = r.double().numpy(), mu.double().numpy(), n.double().numpy()
    pv = rv / (rv + mv)
    big_f = np.where(nv >= 0, sc.betainc(rv, np.maximum(nv, 0) + 1, pv), 0.0)
    f1 = np.where(nv >= 1, sc.betainc(rv + 1, np.maximum(nv, 1), pv), 0.0)
    qv = mv / (rv + mv)
    hyp = sc.hyp2f1(rv + 1, 0.5, 2.0, -4 * qv / pv**2)
    big_f, f1, hyp = (torch.as_tensor(v, dtype=dt) for v in (big_f, f1, hyp))
    q = 1 - p
    return y * (2 * big_f - 1) - r * q / (p * p) * (p * (2 * f1 - 1) + hyp)


# --------------------------------------------------------------- zero-inflated compositions


def crps_zi_brief(pi: Tensor, y: Tensor, parts: dict[str, Tensor]) -> Tensor:
    """``pi|y| + (1 - pi) E|B - y| - pi (1 - pi) E|B| - (1 - pi)^2 E|B - B'| / 2``.

    The composition as proposed, with the centred pieces of the base: ``E|B| = mu``,
    ``E|B - B'| / 2 = D``, ``E|B - y| = CRPS_B + D``.
    """
    e_abs = parts["crps"] + parts["d"]
    one = 1 - pi
    return pi * y.abs() + one * e_abs - pi * one * parts["mu"] - one * one * parts["d"]


def crps_zi_centred(pi: Tensor, y: Tensor, parts: dict[str, Tensor]) -> Tensor:
    """The zero-inflated score from the base's pieces, without cancellation (NOTES.md, 5).

    ``CRPS_ZI = pi y + (1 - pi) CRPS_B - pi (1 - pi) S0`` (``y >= 0``), written as

    - form B: ``(1 - pi)^2 S0 + pi y + (1 - pi) r_b``, ``r_b = CRPS_B - S0 = 2E(y - B)+ - y``
      taken from the base's form B, not as a difference; every term is non-negative
      except ``r_b >= -y``, and for ``pi >= 1/2`` the sum ``pi y + (1 - pi) r_b`` is too;
    - form A: ``(1 - pi) CRPS_B + pi (y - mu) + pi^2 mu + pi (1 - pi) D``, where
      ``y - mu`` is the only signed term and is of the size of ``CRPS_B`` near the mean.

    Form B where ``pi >= 1/2`` or where the base uses form B; ``y < 0``: the score at 0,
    ``(1 - pi)^2 S0``, plus ``-y``.
    """
    mu, d, s0, cb, r_b = parts["mu"], parts["d"], parts["s0"], parts["crps"], parts["r_b"]
    one = 1 - pi
    b = one * one * s0 + pi * y + one * r_b
    a = one * cb + pi * (y - mu) + pi * pi * mu + pi * one * d
    use_b = (pi >= 0.5) | parts["form_b"]
    out = torch.where(use_b, b, a)
    return torch.where(y < 0, one * one * s0 - y, out).clamp(min=0.0)


# ------------------------------------------------------- a library gradient bug, for G


def phi_ratio_where(num: Tensor, den: Tensor) -> Tensor:
    """``_math.phi_ratio`` with its switch at ``r = 1/2`` selected by ``where``.

    The library computes ``u - log1p(u.clamp(min=-0.5))``: at ``r = num / den = 1/2``
    exactly the clamp sits on its bound, passes a zero gradient, and the derivative of
    the ``log1p`` term is lost (the gradient in ``num`` is ``+1/2 / den`` instead of
    ``-1/2 / den``). It is reached by ``log_gammainc_pair(2, 1)``, the Poisson cdf at
    ``n = 1``, rate 1, and by any incomplete gamma or beta function with ``x = a / 2``.
    Values are unchanged.
    """
    r = num / den
    u = r - 1
    safe = torch.where(r < 0.5, torch.full_like(u, -0.5), u)
    centred = u - torch.log1p(safe)
    direct = u - (torch.log(num) - torch.log(den))
    us = u.clamp(-0.01, 0.01)
    poly = torch.zeros_like(us)
    for m in range(8, -1, -1):
        poly = (-1) ** m / (m + 2) + us * poly
    series = us * us * poly
    out = torch.where(r < 0.5, direct, centred)
    return torch.where(u.abs() < 0.01, series, out)


class patched_phi_ratio:
    """Context manager: replace ``kleros._math.phi_ratio`` by :func:`phi_ratio_where`."""

    def __enter__(self):
        self._old = _math.phi_ratio
        _set_math("phi_ratio", phi_ratio_where)

    def __exit__(self, *exc):
        _set_math("phi_ratio", self._old)
