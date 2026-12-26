"""Count distributions: signed roots, integer bisection, picks of quantiles."""

from collections.abc import Callable

import torch
from torch import Tensor
from torch.nn import functional as F

from kleros._math.basic import log1p, phi_ratio
from kleros._math.roots import newton_bisect


def integer_bisect(
    cdf: Callable[[Tensor], Tensor], lo: Tensor, hi: Tensor, levels: Tensor, steps: int
) -> Tensor:
    """Return ``min{k : cdf(k) >= levels}`` for integers ``k`` in ``(lo, hi]``.

    Needs ``cdf(lo) < levels <= cdf(hi)``; ``steps`` halvings cover ranges up to
    ``2**steps``. Unrolled into ONNX-safe operations (``floor``, ``where``).
    """
    for _ in range(steps):
        mid = torch.floor((lo + hi) / 2)
        above = cdf(mid) >= levels
        hi = torch.where(above, mid, hi)
        lo = torch.where(above, lo, mid)
    return hi


# Terms of the series of (1 + t) log1p(t) - t below |t| = 0.1; the next is below 1e-14 of
# the sum.
_LOG1P_BREGMAN_TERMS = 12


# Safeguarded Newton steps in sqrt(x) of the Poisson signed root (design 0024, D1).
POISSON_ROOT_STEPS = 4


# The same for the binomial signed root (design 0024, D2).
BINOMIAL_ROOT_STEPS = 6


# The same for the negative binomial signed root, from the gamma quantile (design 0024, D3).
NEGATIVE_BINOMIAL_ROOT_STEPS = 4


# Integer bisection steps of count_quantile_pick: its bracket holds three integers.
PICK_STEPS = 2


def log1p_bregman(t: Tensor) -> Tensor:
    """Return ``(1 + t) log1p(t) - t >= 0`` for ``t >= -1``, without cancellation near 0.

    The divergence of a Poisson distribution with mean ``rate * (1 + t)`` from one with
    mean ``rate`` is ``rate * log1p_bregman(t)``. Below ``|t| = 0.1``, the series
    ``sum_k (-1)^k t^k / (k (k - 1))`` from ``k = 2``; at ``t = -1``, 1.
    """
    ts = t.clamp(-0.1, 0.1)
    poly = torch.zeros_like(ts)
    for k in range(_LOG1P_BREGMAN_TERMS + 1, 1, -1):
        poly = (-1) ** k / (k * (k - 1)) + ts * poly
    series = ts * ts * poly
    one = 1 + t.clamp(min=-1.0)
    positive = one > 0
    log_one = torch.log(torch.where(positive, one, torch.ones_like(one)))
    direct = torch.where(positive, one * log_one, torch.zeros_like(one)) - (one - 1)
    return torch.where(t.abs() < 0.1, series, direct)


def _poisson_signed_root_at(rate: Tensor, w: Tensor) -> tuple[Tensor, Tensor]:
    """Return ``G`` at ``x = rate + w`` and its slope in ``w``, ``log1p(t) / G``."""
    t = w / rate
    g = torch.sign(t) * torch.sqrt(2 * rate * log1p_bregman(t))
    log_ratio = log1p(t.clamp(min=-1.0))
    slope = log_ratio / torch.where(g == 0, torch.ones_like(g), g)
    return g, torch.where(t.abs() < 1e-4, torch.rsqrt(rate), slope)


def poisson_signed_root(rate: Tensor, z: Tensor) -> Tensor:
    """Return ``x >= 0`` with ``G(x) = z``, or 0 where ``G(0) >= z``.

    ``G(x) = sgn(x - rate) sqrt(2 D(x))`` is the signed root of twice the divergence
    ``D(x) = x log(x / rate) - x + rate``. With ``z = Phi^-1(q)``, the quantile
    ``min{k : F(k) >= q}`` of the Poisson distribution is ``ceil(x) - 1`` or ``ceil(x)``,
    since ``F(k - 1) <= Phi(G(k)) <= F(k)`` for every integer ``k`` (Harremoës, 2016,
    Corollary 3; design 0024, D1).

    Safeguarded Newton in ``v = sqrt(x)``, where ``G`` is nearly linear, from ``sqrt(rate)``
    inside ``[sqrt(max(rate + z sqrt(rate), 0)), (z + sqrt(z^2 + 4 rate)) / 2]``, with
    the divergence in the offset ``t = x / rate - 1`` so that nothing cancels; then one
    Newton step in ``w = x - rate``, which restores the digits that the square loses in
    float32 at large counts. ``rate`` and ``z`` broadcast. No gradient.
    """
    rate, z = torch.broadcast_tensors(rate, z)  # type: ignore[no-untyped-call]
    s = torch.sqrt(rate)

    def fn(v: Tensor) -> tuple[Tensor, Tensor]:
        g, slope = _poisson_signed_root_at(rate, (v - s) * (v + s))
        return g - z, 2 * v * slope

    lo = torch.sqrt((rate + z * s).clamp(min=0.0))
    hi = (z + torch.sqrt(z * z + 4 * rate)) / 2
    v = newton_bisect(fn, torch.minimum(lo, hi), hi, s, POISSON_ROOT_STEPS)
    none = (z < 0) & (z * z >= 2 * rate)
    x = torch.where(none, torch.zeros_like(v), v * v)
    w = x - rate
    g, slope = _poisson_signed_root_at(rate, w)
    polished = w - (g - z) / slope
    ok = (x > 0) & torch.isfinite(polished) & ((polished - w).abs() <= 1 + 1e-3 * w.abs())
    return torch.where(ok, rate + polished, x)


def _binomial_signed_root_at(
    m: Tensor, rest: Tensor, sd: Tensor, w: Tensor
) -> tuple[Tensor, Tensor]:
    """Return ``G <= 0`` at ``x = m + w <= m`` and its slope in ``w``.

    ``m`` is the mean, ``rest = n - m`` and ``sd`` the standard deviation; the divergence
    ``m psi(w / m) + rest psi(-w / rest)`` is ``n KL(x / n || m / n)``.
    """
    t, u = w / m, -w / rest
    d = m * log1p_bregman(t) + rest * log1p_bregman(u)
    g = -torch.sqrt(2 * d.clamp(min=0.0))
    log_ratio = log1p(t.clamp(min=-1.0)) - log1p(u.clamp(min=-1.0))
    slope = log_ratio / torch.where(g == 0, -torch.ones_like(g), g)
    return g, torch.where((w / sd).abs() < 1e-4, 1 / sd, slope)


def binomial_signed_root(n: Tensor, logits: Tensor, z: Tensor) -> Tensor:
    """Return ``x`` in ``[0, n]`` with ``G(x) = z`` for the binomial ``(n, sigmoid(logits))``.

    ``G(x) = sgn(x - np) sqrt(2 n KL(x / n || p))``, the signed root of twice the
    divergence; ``F(k - 1) <= Phi(G(k)) <= F(k)`` for every integer ``k`` (Zubkov and
    Serov, 2013), so with ``z = Phi^-1(q)`` the quantile is ``ceil(x) - 1`` or ``ceil(x)``
    (design 0024, D2). Where ``G(0) >= z`` the result is 0, and ``n`` where
    ``G(n) <= z``.

    The root is solved below the mean, mirrored through ``G_{n,p}(x) = -G_{n,1-p}(n - x)``
    for ``z > 0``: safeguarded Newton in ``v = sqrt(x)`` from the mean inside
    ``[sqrt(max(m + z sqrt(m), 0)), sqrt(m)]``, then one Newton step in ``w = x - m``.
    ``n``, ``logits`` and ``z`` broadcast. No gradient.
    """
    n, logits, z = torch.broadcast_tensors(n, logits, z)  # type: ignore[no-untyped-call]
    up = z > 0
    e = torch.where(up, -logits, logits)
    zz = -z.abs()
    some = n > 0
    nn = torch.where(some, n, torch.ones_like(n))
    m = nn * torch.exp(-F.softplus(-e))  # the mean, mirrored
    rest = nn * torch.exp(-F.softplus(e))  # nn - m, without cancellation
    sd = torch.sqrt(m * torch.exp(-F.softplus(e)))
    sm = torch.sqrt(m)

    def fn(v: Tensor) -> tuple[Tensor, Tensor]:
        g, slope = _binomial_signed_root_at(m, rest, sd, (v - sm) * (v + sm))
        return g - zz, 2 * v * slope

    lo = torch.sqrt((m + zz * sm).clamp(min=0.0))
    v = newton_bisect(fn, torch.minimum(lo, sm), sm, sm, BINOMIAL_ROOT_STEPS)
    g0 = -torch.sqrt(-2 * nn * F.logsigmoid(-e))  # G(0)
    x = torch.where(zz <= g0, torch.zeros_like(v), v * v)
    w = x - m
    g, slope = _binomial_signed_root_at(m, rest, sd, w)
    polished = w - (g - zz) / slope
    ok = (x > 0) & torch.isfinite(polished) & ((polished - w).abs() <= 1 + 1e-3 * w.abs())
    x = torch.where(ok, m + polished, x).clamp(min=0.0)
    x = torch.where(up, nn - x, x)
    return torch.where(some, x, torch.zeros_like(x))


def _negative_binomial_divergence(mu: Tensor, r: Tensor, m: Tensor) -> Tensor:
    """Return ``D(m) = m log(m / mu) - (m + r) log((m + r) / (mu + r)) >= 0``, centred.

    With ``t = m / mu - 1``: ``-r log1p(t) - (m + r) log1p(beta)``,
    ``beta = -(r / (mu + r)) t / (1 + t)``, where ``r <= mu``, and
    ``mu psi(t) - (mu + r) psi(mu t / (mu + r))`` with ``psi`` :func:`log1p_bregman`
    where ``r > mu``: each form avoids the cancellation of the other.
    """
    t = m / mu - 1
    beta = -(r / (mu + r)) * t / (1 + t)
    small_r = -r * log1p(t) - (m + r) * log1p(beta)
    large_r = mu * log1p_bregman(t) - (mu + r) * log1p_bregman(mu / (mu + r) * t)
    return torch.where(r <= mu, small_r, large_r).clamp(min=0.0)


def negative_binomial_signed_root(mu: Tensor, r: Tensor, x_gamma: Tensor) -> Tensor:
    """Return ``m >= 0`` with ``G(m) = G_gamma(x_gamma)``, or 0 where ``G(0)`` is above it.

    ``G(m) = sgn(m - mu) sqrt(2 D(m))`` is the signed root of twice the divergence of the
    negative binomial with mean ``m`` from the one with mean ``mu`` and shape ``r``, and
    ``G_gamma`` that of the gamma distribution with shape ``r`` and mean ``mu``,
    ``sgn(x - mu) sqrt(2 r phi(x / mu))``. For the gamma quantile ``x_gamma`` at level
    ``q``: for every integer ``k``, ``F(k - 1) <= F_gamma(x_k) <= F(k)`` with
    ``G_gamma(x_k) = G(k)`` (Harremoës, 2016, Theorem 7.1). Both signed roots increase,
    so ``F(ceil(m)) >= q > F(ceil(m) - 2)`` and the quantile is ``ceil(m) - 1`` or
    ``ceil(m)`` (design 0024, D3).

    Safeguarded Newton in ``v = sqrt(m)`` from ``sqrt(x_gamma)``, inside
    ``[0, sqrt(max(4 x_gamma, 4 mu) + 100)]``; the slope of ``D`` is
    ``log1p(r (m - mu) / (mu (m + r)))``. ``mu``, ``r`` and ``x_gamma`` broadcast. No
    gradient.
    """
    mu, r, x_gamma = torch.broadcast_tensors(mu, r, x_gamma)  # type: ignore[no-untyped-call]
    tiny = torch.finfo(mu.dtype).tiny
    xg = x_gamma.clamp(min=tiny)
    target = torch.sign(xg - mu) * torch.sqrt(2 * r * phi_ratio(xg, mu))
    none = target <= -torch.sqrt(2 * r * log1p(mu / r))  # G(0)
    sd = torch.sqrt(mu + mu * mu / r)

    def fn(v: Tensor) -> tuple[Tensor, Tensor]:
        m = (v * v).clamp(min=tiny)
        g = torch.sign(m - mu) * torch.sqrt(2 * _negative_binomial_divergence(mu, r, m))
        slope = log1p(r * (m - mu) / (mu * (m + r))) / torch.where(g == 0, torch.ones_like(g), g)
        slope = torch.where((m - mu).abs() < 1e-4 * sd, 1 / sd, slope)
        return g - target, 2 * v * slope

    hi = torch.sqrt(torch.maximum(4 * xg, 4 * mu) + 100)
    v = newton_bisect(fn, torch.zeros_like(hi), hi, torch.sqrt(xg), NEGATIVE_BINOMIAL_ROOT_STEPS)
    return torch.where(none, torch.zeros_like(v), v * v)


def count_quantile_pick(
    cdf: Callable[[Tensor], Tensor], x: Tensor, levels: Tensor, upper: Tensor | None = None
) -> Tensor:
    """Return ``min{k : cdf(k) >= levels}`` when it is ``ceil(x) - 1`` or ``ceil(x)``.

    :func:`integer_bisect` in :data:`PICK_STEPS` steps on
    ``(ceil(x - 1/2) - 2, ceil(x + 1/2)]``: the margin of 1/2 covers the rounding of a
    signed root ``x`` (design 0024). ``upper`` caps the bracket at the largest count.
    The result carries no gradient (``SPEC.md`` §9.2): ``x`` is detached, since its
    gradient is nan where a square root meets 0, and ``ceil`` would only multiply it by 0.
    """
    x = x.detach()
    lo = (torch.ceil(x - 0.5) - 2).clamp(min=-1.0)
    hi = torch.ceil(x + 0.5).clamp(min=0.0)
    if upper is not None:
        hi = torch.minimum(hi, upper)
        lo = torch.minimum(lo, hi - 1)
    return integer_bisect(cdf, lo, hi, levels, PICK_STEPS)
