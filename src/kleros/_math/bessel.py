"""The modified Bessel function of the first kind, of any order."""

import math

import torch
from torch import Tensor

from kleros._math.basic import log1p, log_sum_exp_series

# Design 0005, P1: for s = sqrt(nu^2 + k^2) >= 15 Debye's uniform expansion with 8 terms
# (truncation 24.4 / s^9 <= 7e-10), below it the power series with 40 terms.
BESSEL_SWITCH = 15.0


BESSEL_SERIES_TERMS = 40


BESSEL_DEBYE_TERMS = 8


def _debye_polynomials() -> tuple[tuple[float, ...], ...]:
    """Return ``p_k(t) = u_k(t) / t^k`` for ``k = 1..8``, coefficients ascending in ``t``.

    ``u_k`` are Debye's polynomials (DLMF 10.41.10), from the recurrence
    ``u_{k+1} = t^2 (1 - t^2) u_k' / 2 + (1/8) int_0^t (1 - 5 s^2) u_k(s) ds`` in exact
    rationals. Each ``u_k`` has the factor ``t^k``, so ``p_k`` is a polynomial: written in
    ``t = nu / s`` and ``1 / s``, the expansion is regular at ``nu = 0``.
    """
    from fractions import Fraction

    u = [Fraction(1)]
    out = []
    for k in range(1, BESSEL_DEBYE_TERMS + 1):
        nxt = [Fraction(0)] * (len(u) + 3)
        for i in range(1, len(u)):  # t^2 (1 - t^2) u' / 2
            nxt[i + 1] += i * u[i] / 2
            nxt[i + 3] -= i * u[i] / 2
        for i, c in enumerate(u):  # (1/8) int_0^t (1 - 5 s^2) c s^i ds
            nxt[i + 1] += c / (8 * (i + 1))
            nxt[i + 3] -= 5 * c / (8 * (i + 3))
        u = nxt
        assert not any(u[:k]), "u_k has the factor t^k"
        out.append(tuple(float(c) for c in u[k:]))
    return tuple(out)


# A module constant, not a cached call: torch.compile traces through cache wrappers.
_DEBYE_POLYNOMIALS = _debye_polynomials()


def _polyval(coeffs: tuple[float, ...], x: Tensor) -> Tensor:
    """Evaluate a polynomial with ascending coefficients (Horner)."""
    out = torch.zeros_like(x)
    for c in reversed(coeffs):
        out = c + x * out
    return out


def _debye_parts(nu: float, s: Tensor) -> tuple[Tensor, Tensor]:
    """Return ``c = sum_k p_k(nu / s) / s^k`` and ``dc / ds``, by Horner in ``r = 1 / s``.

    Powers of ``s`` would overflow float32 (``s^8`` above ``s = 6e4``) and turn the gradient
    into NaN; powers of ``r`` only underflow. ``dc/ds = -r sum_k r^k (t p_k'(t) + k p_k(t))``.
    """
    r = 1 / s
    t = nu * r
    c, dc = torch.zeros_like(s), torch.zeros_like(s)
    for j in range(len(_DEBYE_POLYNOMIALS), 0, -1):
        p = _DEBYE_POLYNOMIALS[j - 1]
        value = _polyval(p, t)
        slope = _polyval(tuple(i * a for i, a in enumerate(p))[1:] or (0.0,), t)
        c = r * (value + c)
        dc = r * (t * slope + j * value + dc)
    return c, -r * dc


def _hypot(nu: float, k: Tensor) -> Tensor:
    """Return ``sqrt(nu^2 + k^2)`` without overflow: ``k^2`` is infinite above 1.8e19 in float32."""
    m = k.clamp(min=nu) if nu > 0 else k
    a, b = nu / m, k / m
    return m * torch.sqrt(a * a + b * b)


def _bessel_split(nu: float, k: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Mask of Debye's branch and ``k`` made harmless for each branch."""
    big = nu * nu + k * k >= BESSEL_SWITCH**2
    return (
        big,
        torch.where(big, torch.ones_like(k), k),
        torch.where(big, k, torch.full_like(k, BESSEL_SWITCH)),
    )


def _bessel_series_log_terms(v: float, k: Tensor) -> Tensor:
    """Return the cumulative ``log`` of ``(k^2/4)^n / (n! (v + 1)_n)``, ``n = 1..TERMS - 1``."""
    n = torch.arange(1, BESSEL_SERIES_TERMS, dtype=k.dtype, device=k.device)
    x = k * k / 4
    return torch.cumsum(torch.log(x[..., None] / (n * (n + v))), -1)


def log_bessel_iv_scaled(nu: float, k: Tensor) -> Tensor:
    """Return ``log I_nu(k) - nu log k - k`` for ``k >= 0`` and a Python float ``nu >= 0``.

    The power series below ``s = sqrt(nu^2 + k^2) = 15``, Debye's uniform expansion above:
    ``nu^2 / (s + k) - nu log(nu + s) - log(2 pi s) / 2 + log1p(c)``. No term grows with
    ``k`` and none cancels, so the error stays below ``3.5e-7 * max(1, |value|)`` in
    float32 and ``1e-9 * max(1, |value|)`` in float64 for every order and ``k`` up to 1e6
    (design 0005, P1); near ``k = 0``, where the value of order 0 vanishes, that bound is
    absolute. The value is finite at ``k = 0``.
    """
    big, ks, kb = _bessel_split(nu, k)
    s = _hypot(nu, kb)
    corr, _ = _debye_parts(nu, s)
    debye = nu * nu / (s + kb) - nu * torch.log(nu + s) - 0.5 * torch.log(2 * math.pi * s)
    debye = debye + torch.log1p(corr)
    log_sum = log_sum_exp_series(_bessel_series_log_terms(nu, ks))
    series = -nu * math.log(2.0) - math.lgamma(nu + 1) + log_sum - ks
    return torch.where(big, debye, series)


def bessel_ratio_moments(nu: float, k: Tensor) -> tuple[Tensor, Tensor]:
    """Return ``log A`` and ``dA/dk`` for ``A = I_{nu+1}(k) / I_nu(k)``, ONNX-safe.

    ``A`` is the mean resultant length of a von Mises-Fisher distribution on the sphere of
    dimension ``2 nu + 2`` and ``dA/dk`` the variance of ``mu^T y``. Above the switch both
    come from the difference of two Debye expansions, term by term so that nothing cancels,
    and its derivative: the textbook ``1 - A^2 - (2 nu + 1) A / k`` loses every float32
    digit for ``k >= 100`` (design 0005, P3). Below, from the ratio of the power series.
    """
    big, ks, kb = _bessel_split(nu, k)
    nu1 = nu + 1
    s0, s1 = _hypot(nu, kb), _hypot(nu1, kb)
    total = s1 + s0
    ds = (2 * nu + 1) / total  # s1 - s0
    # Products of large factors are divided one at a time: they overflow float32 above 1e19.
    d_ds = -(2 * nu + 1) * (kb / s1 + kb / s0) / total / total
    w = (nu1 + nu1 * nu1 / (s1 + kb)) / kb  # (nu1 + s1) / k - 1
    dw = -(nu1 / kb) * (nu1 / s1) / (s1 + kb) - w / kb
    v = (1 + ds) / (nu + s0)  # (nu1 + s1) / (nu + s0) - 1
    dv = d_ds / (nu + s0) - (1 + ds) * (kb / s0) / (nu + s0) / (nu + s0)
    u = ds / s0  # s1 / s0 - 1
    du = d_ds / s0 - ds * (kb / s0) / s0 / s0
    c1, dc1 = _debye_parts(nu1, s1)
    c0, dc0 = _debye_parts(nu, s0)
    debye = ds - log1p(w) - nu * log1p(v) - 0.5 * log1p(u) + log1p(c1) - log1p(c0)
    d_debye = (
        d_ds
        - dw / (1 + w)
        - nu * dv / (1 + v)
        - 0.5 * du / (1 + u)
        + dc1 * (kb / s1) / (1 + c1)
        - dc0 * (kb / s0) / (1 + c0)
    )
    # A = k / (2 nu + 2) * S(nu + 1) / S(nu), S(v) = sum_n (k^2/4)^n / (n! (v + 1)_n).
    t1, t0 = _bessel_series_log_terms(nu1, ks), _bessel_series_log_terms(nu, ks)
    e1, e0 = torch.exp(t1), torch.exp(t0)
    n = torch.arange(1, BESSEL_SERIES_TERMS, dtype=k.dtype, device=k.device)
    s_1, s_0 = 1 + e1.sum(-1), 1 + e0.sum(-1)
    # d log S / dk = (2 / k) sum_n n e_n / S
    g1, g0 = (2 * n * e1).sum(-1) / s_1, (2 * n * e0).sum(-1) / s_0
    series = torch.log(ks / (2 * nu1)) + torch.log(s_1) - torch.log(s_0)
    d_series = (1 + g1 - g0) / ks
    log_a = torch.where(big, debye, series)
    return log_a, torch.exp(log_a) * torch.where(big, d_debye, d_series)
