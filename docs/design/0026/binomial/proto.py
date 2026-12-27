"""Draft design 0026: the CRPS (ranked probability score) of the binomial heads.

Forms, as plain functions of the heads' distribution parameters:

``binomial_crps``             recommended: Parseval's identity, a midpoint rule (24 nodes in float32, 40 in float64)
                              on a conformal map of the circle, positive integrand
``binomial_crps_moivre``      variant A: ``E|X - y| - G/2`` with de Moivre's identity,
                              the cdf from ``_math.betainc`` and ``G`` by the same rule
``binomial_crps_published``   the sum form over the support, lgamma masses (reference
                              for what a direct implementation does; needs max n)
``beta_binomial_crps``        recommended: the RPS from a table of ``max_total_count + 1``
                              masses (the table of the head's cdf), normalised, both tails
                              from their own cumulative sums
``beta_binomial_crps_published``  the sum form over the table, lgamma masses

Run ``python proto.py`` for the measurement (tables R, P, G, C); see ``NOTES.md``.
"""

import math
import statistics
import sys
import time

import mpmath
import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats
from torch import Tensor

import kleros
from kleros import _math
from kleros.layers.heads.beta_binomial import log_pmf as bb_log_pmf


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

F64, F32 = torch.float64, torch.float32

# ---------------------------------------------------------------- the binomial, centred

# Midpoint nodes on omega in (0, pi/2) and the clamp window's Bernstein tail
# exp(-TAIL_LOG), by dtype: float32 24 nodes and e^-20; float64 40 nodes and e^-37 (R2).
NODES = {torch.float32: 24, torch.float64: 40}
TAIL_LOG = 20.0
TAIL_LOG_BY_DTYPE = {torch.float32: 20.0, torch.float64: 37.0}
GAMMA = 2.0  # map scale: tan(theta/2) = c tan(omega), c = min(1, GAMMA / sd)


def softplus(x: Tensor) -> Tensor:
    """``F.softplus`` with a threshold that suits the dtype.

    The default threshold 20 returns ``x`` above 20, a relative error of ``e^-20 = 2e-9``
    in ``exp(-softplus(-x))``: below float32's resolution, far above float64's.
    """
    return F.softplus(x, threshold=40.0 if x.dtype == torch.float64 else 20.0)


def _nodes(nodes: int, like: Tensor) -> tuple[Tensor, Tensor]:
    """Return ``tan(omega_j)`` and ``1 / sin(omega_j)^2`` at the midpoints, as constants."""
    om = [(j + 0.5) * (math.pi / 2) / nodes for j in range(nodes)]
    tan = torch.tensor([math.tan(o) for o in om], dtype=like.dtype, device=like.device)
    w = torch.tensor([1 / math.sin(o) ** 2 for o in om], dtype=like.dtype, device=like.device)
    return tan, w


def sin_minus_x(x: Tensor) -> Tensor:
    """Return ``sin(x) - x``, relative accuracy at small ``x`` (nested series below 1)."""
    small = x.abs() < 1
    xs = torch.where(small, x, torch.zeros_like(x))
    x2 = xs * xs
    acc = torch.ones_like(x)
    for k in (8, 7, 6, 5, 4, 3, 2):  # 1 - x^2/((2k)(2k+1)) * (...)
        acc = 1 - x2 / ((2 * k) * (2 * k + 1)) * acc
    series = -xs * x2 / 6 * acc
    xb = torch.where(small, torch.ones_like(x), x)
    return torch.where(small, series, torch.sin(xb) - xb)


def _window(mu: Tensor, var: Tensor, n: Tensor, y: Tensor, tail_log: float = TAIL_LOG) -> tuple[Tensor, Tensor]:
    """Clamp ``y`` into ``[mu - h, mu + h] & [0, n]``; return it and the distance moved.

    ``h`` solves ``h^2 / (2 (var + h/3)) = TAIL_LOG``: by Bernstein's inequality each tail
    beyond the window has probability below ``exp(-TAIL_LOG)``. The score beyond the
    window is the score at its edge plus the distance, up to twice the expected excess
    over the edge, which the bound makes negligible (NOTES.md, B4). No gradient.
    """
    with torch.no_grad():
        L = tail_log
        h = L / 3 + torch.sqrt((L / 3) ** 2 + 2 * L * var)
        lo = torch.clamp(torch.ceil(mu - h), min=0.0)
        hi = torch.minimum(torch.floor(mu + h), n)
        lo = torch.minimum(lo, hi)
    yc = torch.minimum(torch.maximum(y, lo), hi)
    return yc, (y - yc).abs()


def binomial_crps(
    logits: Tensor,
    total_count: Tensor,
    y: Tensor,
    nodes: int | None = None,
    gamma: float = GAMMA,
    exact_offset: bool = False,
    tail_log: float | None = None,
) -> Tensor:
    """CRPS of the binomial ``(n, sigmoid(logits))`` at ``y``, by Parseval's identity.

    For an integer target ``m``, ``CRPS = sum_k (F(k) - 1{m <= k})^2`` is, by Parseval,
    ``(1/pi) int_0^pi |phi(theta) - e^{i m theta}|^2 / (4 sin^2(theta/2)) dtheta`` with
    ``phi`` the characteristic function. With ``phi = rho e^{i alpha}``:
    ``|phi - e^{i m theta}|^2 = (1 - rho)^2 + 4 rho sin^2(psi/2)``, ``psi = alpha - m theta``,
    a sum of two non-negative terms, each computed to relative accuracy:
    ``1 - rho = -expm1(n/2 log1p(-4pq sin^2(theta/2)))`` and
    ``psi = ((n - m) p - m q) theta + n beta(theta)``, ``beta = arg(q e^{-ip theta} + p e^{iq theta})``.
    The substitution ``tan(theta/2) = c tan(omega)`` maps the circle onto itself, so the
    integrand stays periodic and analytic and the midpoint rule converges geometrically;
    ``c = min(1, gamma/sd)`` puts the nodes where the integrand lives. A real target
    interpolates linearly between the integers (the integral definition).
    ``exact_offset`` (diagnostic only) forms ``np - m`` in float64 from the same logits.
    ``nodes`` and ``tail_log`` default by dtype (``NODES``, ``TAIL_LOG_BY_DTYPE``).
    """
    if nodes is None:
        nodes = NODES.get(logits.dtype, 24)
    if tail_log is None:
        tail_log = TAIL_LOG_BY_DTYPE.get(logits.dtype, TAIL_LOG)
    n = total_count
    log_p, log_q = -softplus(-logits), -softplus(logits)
    p, q = torch.exp(log_p), torch.exp(log_q)
    a = (4 * torch.exp(log_p + log_q)).clamp(max=1.0)
    mu, var = n * p, n * p * q
    yc, extra = _window(mu.detach(), var.detach(), n, y, tail_log)
    m = torch.floor(yc)
    t = (yc - m)[..., None]
    with torch.no_grad():
        sd = torch.sqrt(var)
        wide = sd > gamma
        c = torch.where(wide, gamma / torch.where(wide, sd, torch.ones_like(sd)), torch.ones_like(sd))
    tan, w = _nodes(nodes, logits)
    tt = c[..., None] * tan
    th = 2 * torch.atan(tt)
    s2 = tt * tt / (1 + tt * tt)  # sin^2(theta/2)
    log_rho = (n[..., None] / 2) * torch.log1p(-a[..., None] * s2)
    rho, one_minus_rho = torch.exp(log_rho), -torch.expm1(log_rho)
    pp, qq = p[..., None], q[..., None]
    beta = torch.atan2(
        pp * sin_minus_x(qq * th) - qq * sin_minus_x(pp * th),
        qq * torch.cos(pp * th) + pp * torch.cos(qq * th),
    )
    # np - m = (n - m) p - m q: exact at both ends of the support, where p or q is tiny
    offset = (n - m) * p - m * q
    if exact_offset:
        p64, q64 = torch.sigmoid(logits.double()), torch.sigmoid(-logits.double())
        offset = ((n.double() - m.double()) * p64 - m.double() * q64).to(logits.dtype)
    psi0 = offset[..., None] * th + n[..., None] * beta
    base = one_minus_rho * one_minus_rho
    n0 = base + 4 * rho * torch.sin(psi0 / 2) ** 2
    n1 = base + 4 * rho * torch.sin((psi0 - th) / 2) ** 2
    integrand = ((1 - t) * n0 + t * n1) * w
    return integrand.sum(-1) / (4 * nodes * c) + extra


def binomial_gini(logits: Tensor, total_count: Tensor, nodes: int | None = None, gamma: float = GAMMA) -> Tensor:
    """``G = E|X - X'|`` by the same rule: ``(1/pi) int_0^pi (1 - rho^2)/(2 sin^2(theta/2))``."""
    if nodes is None:
        nodes = NODES.get(logits.dtype, 24)
    n = total_count
    log_p, log_q = -softplus(-logits), -softplus(logits)
    a = (4 * torch.exp(log_p + log_q)).clamp(max=1.0)
    with torch.no_grad():
        sd = torch.sqrt(n * torch.exp(log_p + log_q))
        wide = sd > gamma
        c = torch.where(wide, gamma / torch.where(wide, sd, torch.ones_like(sd)), torch.ones_like(sd))
    tan, w = _nodes(nodes, logits)
    tt = c[..., None] * tan
    s2 = tt * tt / (1 + tt * tt)
    one_minus_rho2 = -torch.expm1(n[..., None] * torch.log1p(-a[..., None] * s2))
    return (one_minus_rho2 * w).sum(-1) / (2 * nodes * c)


_BIN_HEAD = kleros.layers.IndependentBinomial()


def binomial_crps_moivre(logits: Tensor, total_count: Tensor, y: Tensor) -> Tensor:
    """Variant A: ``E|X - y| - G/2``, ``E|X - y| = (y - np)(2F(m) - 1) + 2(n - m) p b(m)``.

    ``sum_{k <= m} (k - np) b(k) = -(n - m) p b(m)`` (de Moivre); ``F`` from the head's
    ``betainc``, ``b`` from its centred ``log_prob``, ``G`` from :func:`binomial_gini`.
    """
    n = total_count
    p = torch.exp(-softplus(-logits))
    mu = n * p
    yc = torch.minimum(torch.maximum(y, torch.zeros_like(y)), n)
    extra = (y - yc).abs()
    m = torch.floor(yc)
    cdf = _BIN_HEAD._cdf_at(logits, n, m)
    lp = _BIN_HEAD._log_prob({"logits": logits, "total_count": n}, m)
    e_abs = (yc - mu) * (2 * cdf - 1) + 2 * (n - m) * p * torch.exp(lp)
    return (e_abs - binomial_gini(logits, n) / 2).clamp(min=0.0) + extra


def binomial_crps_published(logits: Tensor, total_count: Tensor, y: Tensor, max_n: int) -> Tensor:
    """``2 sum_x f(x) (1{y < x} - F(x) + f(x)/2)(x - y)`` over ``x = 0..n``, lgamma masses.

    The sum form of ``E|X - y| - E|X - X'|/2`` for a distribution on ``0..n``; masses from
    ``torch.distributions.Binomial`` (sums of ``lgamma``), the cdf by ``cumsum``. Needs a
    Python bound ``max_n`` on ``n``: a prototype of what a direct implementation does.
    """
    x = torch.arange(max_n + 1, dtype=logits.dtype, device=logits.device)
    n = total_count[..., None]
    dist = torch.distributions.Binomial(total_count=n, logits=logits[..., None], validate_args=False)
    f = torch.where(x <= n, torch.exp(dist.log_prob(torch.minimum(x, n))), torch.zeros_like(x))
    cum = torch.cumsum(f, -1)
    yy = y[..., None]
    terms = f * ((yy < x).to(f.dtype) - cum + f / 2) * (x - yy)
    return 2 * terms.sum(-1)


# ---------------------------------------------------------------- the beta-binomial

def _bb_table(proportion: Tensor, concentration: Tensor, total_count: Tensor, max_total_count: int, lanczos: bool = True) -> tuple[Tensor, Tensor]:
    """Masses over ``0..M`` (zero above ``n``) from the head's centred log mass; and ``j``."""
    pi, c, n = proportion, concentration, total_count
    a, b = (pi * c)[..., None], ((1 - pi) * c)[..., None]
    p0, q0 = pi[..., None], (1 - pi)[..., None]
    j = torch.arange(max_total_count + 1, dtype=pi.dtype, device=pi.device)
    nn = n[..., None]
    jj = torch.minimum(j, nn)
    rem = _math._stirling_rem_lanczos if lanczos else _math.stirling_rem
    mass = torch.exp(bb_log_pmf(jj, nn, a, b, p0, q0, rem))
    return torch.where(j <= nn, mass, torch.zeros_like(mass)), j


BLOCK = 16


def _bb_table_blocked(proportion: Tensor, concentration: Tensor, total_count: Tensor, max_total_count: int, block: int = BLOCK) -> tuple[Tensor, Tensor]:
    """Variant: the centred log mass at every ``block``-th count, the ratio recurrence between.

    ``log P(j) - log P(j - 1) = log((n - j + 1)(j - 1 + a) / (j (n - j + b)))``, one log per
    count, summed within each block from its anchor, so no partial sum runs over more than
    ``block - 1`` steps. Same table as :func:`_bb_table` at a fraction of its cost.
    """
    pi, c, n = proportion, concentration, total_count
    a, b = (pi * c)[..., None], ((1 - pi) * c)[..., None]
    p0, q0 = pi[..., None], (1 - pi)[..., None]
    nb = -(-(max_total_count + 1) // block)
    size = nb * block
    j = torch.arange(size, dtype=pi.dtype, device=pi.device)
    nn = n[..., None]
    anchors = torch.minimum(j[::block], nn)
    log_anchor = bb_log_pmf(anchors, nn, a, b, p0, q0, _math._stirling_rem_lanczos)  # [..., nb]
    inside = (j >= 1) & (j <= nn)
    js = torch.where(inside, j, torch.ones_like(j))
    num = (nn - js + 1) * (js - 1 + a)
    den = js * (nn - js + b)
    step = torch.where(inside, torch.log(num / den), torch.zeros_like(num))
    step = step.reshape(*step.shape[:-1], nb, block)
    step = torch.cat([torch.zeros_like(step[..., :1]), step[..., 1:]], -1)  # no step into an anchor
    log_mass = (log_anchor[..., None] + torch.cumsum(step, -1)).reshape(*step.shape[:-2], size)
    mass = torch.exp(log_mass)[..., : max_total_count + 1]
    j = j[: max_total_count + 1]
    return torch.where(j <= nn, mass, torch.zeros_like(mass)), j


def beta_binomial_crps_blocked(proportion: Tensor, concentration: Tensor, total_count: Tensor, y: Tensor, max_total_count: int) -> Tensor:
    """Variant: :func:`beta_binomial_crps` with the blocked table."""
    mass, j = _bb_table_blocked(proportion, concentration, total_count, max_total_count)
    value = rps_from_table(mass, j, total_count, y)
    return torch.where(total_count > max_total_count, torch.full_like(value, math.nan), value)


def rps_from_table(mass: Tensor, j: Tensor, n: Tensor, y: Tensor, normalise: bool = True) -> Tensor:
    """``sum_{k<m} F(k)^2 + t F(m)^2 + (1-t) S(m)^2 + sum_{k>m} S(k)^2`` over ``k < n``.

    ``F`` from the cumulative sum from 0 and ``S`` from the one from the top, so each tail
    keeps its relative accuracy; divided by the total mass so that ``F + S = 1``. A target
    outside ``[0, n]`` adds its distance to the bound (exact).
    """
    total = mass.sum(-1, keepdim=True) if normalise else torch.ones_like(mass[..., :1])
    cdf = torch.cumsum(mass, -1) / total
    upper = torch.flip(torch.cumsum(torch.flip(mass, (-1,)), -1), (-1,))  # sum_{i >= j}
    sf = torch.cat([upper[..., 1:], torch.zeros_like(upper[..., :1])], -1) / total
    yc = torch.minimum(torch.maximum(y, torch.zeros_like(y)), n)
    extra = (y - yc).abs()
    m = torch.floor(yc)[..., None]
    t = (yc[..., None] - m)
    wl = torch.where(j < m, torch.ones_like(cdf), torch.where(j == m, t.expand_as(cdf), torch.zeros_like(cdf)))
    terms = wl * cdf * cdf + (1 - wl) * sf * sf
    terms = torch.where(j < n[..., None], terms, torch.zeros_like(terms))
    return terms.sum(-1) + extra


def beta_binomial_crps(proportion: Tensor, concentration: Tensor, total_count: Tensor, y: Tensor, max_total_count: int) -> Tensor:
    """CRPS of the beta-binomial: the RPS from the head's table of ``max_total_count + 1`` masses."""
    mass, j = _bb_table(proportion, concentration, total_count, max_total_count)
    value = rps_from_table(mass, j, total_count, y)
    return torch.where(total_count > max_total_count, torch.full_like(value, math.nan), value)


def beta_binomial_crps_published(proportion: Tensor, concentration: Tensor, total_count: Tensor, y: Tensor, max_total_count: int) -> Tensor:
    """The sum form ``2 sum_x f(x)(1{y < x} - F(x) + f(x)/2)(x - y)``, lgamma masses."""
    pi, c, n = proportion[..., None], concentration[..., None], total_count[..., None]
    a, b = pi * c, (1 - pi) * c
    x = torch.arange(max_total_count + 1, dtype=pi.dtype, device=pi.device)
    xx = torch.minimum(x, n)
    lg = torch.lgamma
    logf = (lg(n + 1) - lg(xx + 1) - lg(n - xx + 1) + lg(xx + a) + lg(n - xx + b) - lg(n + a + b)
            - lg(a) - lg(b) + lg(a + b))
    f = torch.where(x <= n, torch.exp(logf), torch.zeros_like(logf))
    cum = torch.cumsum(f, -1)
    yy = y[..., None]
    return 2 * (f * ((yy < x).to(f.dtype) - cum + f / 2) * (x - yy)).sum(-1)


def phi_ratio_where(num: Tensor, den: Tensor) -> Tensor:
    """``_math.phi_ratio`` with its safe argument selected by ``where`` instead of ``clamp``.

    The library's version clamps ``u`` at -0.5 inside ``log1p`` and uses that branch at
    ``r = 0.5`` exactly, where the clamp passes no gradient: ``d/dnum`` is ``+1/den``
    instead of ``-1/den`` there (NOTES.md, side findings). Used only to show that effect.
    """
    r = num / den
    u = r - 1
    uc = torch.where(u >= -0.5, u, torch.full_like(u, -0.5))
    centred = u - torch.log1p(uc)
    direct = u - (torch.log(num) - torch.log(den))
    small = u.abs() < 0.01
    us = torch.where(small, u, torch.zeros_like(u))
    poly = torch.zeros_like(us)
    for m in range(8, -1, -1):
        poly = (-1) ** m / (m + 2) + us * poly
    series = us * us * poly
    out = torch.where(r < 0.5, direct, centred)
    return torch.where(small, series, out)


# ================================================================ references (float64 / mpmath)

def ref_binomial(n: int, eta: float, y: float) -> float:
    """Exact RPS by a dense sum, scipy cdf and sf in float64; mirrored so that p <= 1/2."""
    if eta > 0:  # X -> n - X, y -> n - y: the score is unchanged
        eta, y = -eta, n - y
    p = 1 / (1 + math.exp(-eta))  # p <= 1/2: accurate
    mu, sd = n * p, math.sqrt(n * p * (1 - p))
    lo = max(0, int(mu - 60 * sd - 100))
    hi = min(n, int(mu + 60 * sd + 100))
    k = np.arange(lo, hi)
    cdf = stats.binom.cdf(k, n, p)
    sf = stats.binom.sf(k, n, p)

    def at(mm: int) -> float:
        mc = min(max(mm, lo), hi)
        return float(np.sum(np.where(k < mc, cdf * cdf, sf * sf))) + abs(mm - mc) + (lo if mm >= hi else 0) * 0

    if y <= 0:
        return at(0) - y
    if y >= n:
        return at(n) + (y - n)
    m = math.floor(y)
    t = y - m
    return at(m) if t == 0 else (1 - t) * at(m) + t * at(m + 1)


def ref_binomial_many(n: int, eta: float, ys: list[float]) -> list[float]:
    """:func:`ref_binomial` for several targets of one distribution (cdf and sf once)."""
    flip = eta > 0
    if flip:
        eta = -eta
    p = 1 / (1 + math.exp(-eta))
    mu, sd = n * p, math.sqrt(n * p * (1 - p))
    lo = max(0, int(mu - 60 * sd - 100))
    hi = min(n, int(mu + 60 * sd + 100))
    k = np.arange(lo, hi)
    cdf2 = stats.binom.cdf(k, n, p) ** 2
    sf2 = stats.binom.sf(k, n, p) ** 2
    cum_f = np.concatenate([[0.0], np.cumsum(cdf2)])  # sum_{k < lo + i} F^2
    cum_s = np.concatenate([np.cumsum(sf2[::-1])[::-1], [0.0]])  # sum_{k >= lo + i} S^2

    def at(mm: int) -> float:
        mc = min(max(mm, lo), hi)
        i = mc - lo
        return float(cum_f[i] + cum_s[i]) + abs(mm - mc)

    out = []
    for y in ys:
        if flip:
            y = n - y
        if y <= 0:
            out.append(at(0) - y)
        elif y >= n:
            out.append(at(n) + (y - n))
        else:
            m = math.floor(y)
            t = y - m
            out.append(at(m) if t == 0 else (1 - t) * at(m) + t * at(m + 1))
    return out


def measure_binomial_sweep() -> None:
    """Dense sweep for the number of nodes: targets at the clamp edges, where psi turns most."""
    print("\n## R2 (binomial): sweep over n, logits and the targets that turn the phase most")
    rows, ref = [], []
    for n in np.unique(np.round(np.exp(np.linspace(0, math.log(1e7), 36))).astype(int)):
        n = int(n)
        for eta in np.concatenate([np.linspace(-25, 25, 41), [-0.3, 0.0, 0.2]]):
            eta = float(eta)
            p = 1 / (1 + math.exp(-eta))
            mu, var = n * p, n * p * (1 - p)
            L = TAIL_LOG
            h = L / 3 + math.sqrt((L / 3) ** 2 + 2 * L * var)
            lo, hi = max(0.0, math.ceil(mu - h)), min(math.floor(mu + h), n)
            ys = sorted({lo, hi, lo + 1, hi - 1, float(round(mu)), round(mu) + 0.5, float(math.floor(mu + 2 * math.sqrt(var)))})
            ys = [y for y in ys if -1 <= y <= n + 1]
            ref += ref_binomial_many(n, eta, ys)
            rows += [(n, eta, y) for y in ys]
    ref = np.array(ref)
    eta = torch.tensor([r[1] for r in rows], dtype=F64)
    nn = torch.tensor([float(r[0]) for r in rows], dtype=F64)
    yy = torch.tensor([r[2] for r in rows], dtype=F64)
    for nodes in (16, 20, 24, 28, 32, 40):
        v = binomial_crps(eta, nn, yy, nodes=nodes, tail_log=TAIL_LOG).numpy()
        e = rel_err(v, ref, 1e-300 + 0 * ref)
        i = int(np.argmax(e))
        print(f"{nodes} nodes, {len(rows)} rows: max rel err {e.max():.1e} (n={rows[i][0]}, logits={rows[i][1]:.3g}, y={rows[i][2]}); 99.9th percentile {np.quantile(e, 0.999):.1e}")


def measure_binomial_exact_small() -> None:
    """With c = 1 the rule is the midpoint rule in theta: exact for n <= 2 N (R3)."""
    print("\n## R3 (binomial): n <= 2N with sd <= gamma, where the rule is exact")
    rows = []
    for n in (1, 2, 3, 5, 8, 13, 21, 34, 47, 48, 49, 60):
        for eta in (-30.0, -6.0, -2.0, -1.0, 0.0, 0.7, 3.0, 9.0):
            sd = math.sqrt(n / (2 + math.exp(eta) + math.exp(-eta)))
            if sd > GAMMA:
                continue
            for y in sorted({0.0, float(n), n / 2.0, 1.0, n - 1.0, 0.5}):
                rows.append((n, eta, y))
    mp = np.array([ref_binomial_mp(*r) for r in rows])
    t = lambda k: torch.tensor([float(r[k]) for r in rows], dtype=F64)
    for nodes in (24, 40):
        v = binomial_crps(t(1), t(0), t(2), nodes=nodes).numpy()
        e = rel_err(v, mp, 1e-300 + 0 * mp)
        for lim in ((0, 2 * nodes), (2 * nodes + 1, 10**9)):
            sel = np.array([lim[0] <= r[0] <= lim[1] for r in rows])
            if sel.any():
                print(f"{nodes} nodes, n in [{lim[0]}, {min(lim[1], 60)}], sd <= {GAMMA}: {int(sel.sum())} rows, max rel err {e[sel].max():.1e}")


def ref_binomial_mp(n: int, eta: float, y: float, dps: int = 40) -> float:
    """``E|X - y| - E|X - X'|/2`` with exact masses in mpmath (small n): independent form."""
    with mpmath.workdps(dps):
        e = mpmath.mpf(eta)
        p = 1 / (1 + mpmath.exp(-e))
        q = 1 / (1 + mpmath.exp(e))
        f = [mpmath.binomial(n, k) * p**k * q ** (n - k) for k in range(n + 1)]
        yy = mpmath.mpf(y)
        e1 = mpmath.fsum(f[k] * abs(k - yy) for k in range(n + 1))
        cdf = mpmath.mpf(0)
        g = mpmath.mpf(0)
        for k in range(n):  # E|X - X'| = 2 sum_k F(k)(1 - F(k))
            cdf += f[k]
            g += cdf * (1 - cdf)
        return float(e1 - g)


def ref_beta_binomial_mp(n: int, pi: float, c: float, y: float, dps: int = 50) -> float:
    """Exact RPS of the beta-binomial in mpmath: masses by the ratio recurrence."""
    with mpmath.workdps(dps):
        a, b = mpmath.mpf(pi) * c, (1 - mpmath.mpf(pi)) * c
        f = [mpmath.beta(a, n + b) / mpmath.beta(a, b)]
        for k in range(n):
            f.append(f[-1] * (n - k) * (k + a) / ((k + 1) * (n - k - 1 + b)))
        cdf = [mpmath.mpf(0)] * n
        acc = mpmath.mpf(0)
        for k in range(n):
            acc += f[k]
            cdf[k] = acc
        tot = acc + f[n]
        sf = []
        acc = mpmath.mpf(0)
        for k in range(n, 0, -1):
            acc += f[k]
            sf.append(acc)
        sf = sf[::-1]  # sf[k] = sum_{i > k} f_i, k = 0..n-1
        cdf = [v / tot for v in cdf]
        sf = [v / tot for v in sf]

        def at(m: int) -> mpmath.mpf:
            return mpmath.fsum(cdf[k] ** 2 if k < m else sf[k] ** 2 for k in range(n))

        if y <= 0:
            return float(at(0) - y)
        if y >= n:
            return float(at(n) + (y - n))
        m = math.floor(y)
        t = mpmath.mpf(y) - m
        return float(at(m) if t == 0 else (1 - t) * at(m) + t * at(m + 1))


# ================================================================ measurement

def rel_err(v: np.ndarray, ref: np.ndarray, floor: np.ndarray) -> np.ndarray:
    return np.abs(v - ref) / np.maximum(np.abs(ref), floor)


def binomial_grid(rng: np.random.Generator) -> dict[str, list[tuple[int, float, float]]]:
    """Regimes of (n, logits, y) for table P."""
    regimes: dict[str, list[tuple[int, float, float]]] = {}

    def targets(n: int, eta: float) -> list[float]:
        p = 1 / (1 + math.exp(-eta))
        mu, sd = n * p, math.sqrt(n * p * (1 - p))
        out = [float(round(mu)), float(math.floor(mu + sd)), float(math.ceil(mu - sd)),
               float(math.floor(mu + 3 * sd)), float(math.ceil(mu - 3 * sd)),
               float(math.floor(mu + 10 * sd + 1)), float(math.ceil(mu - 10 * sd - 1)),
               float(math.floor(mu + 1000 * sd + 1)), float(math.ceil(mu - 1000 * sd - 1)),
               0.0, float(n), -3.0, n + 4.0, math.floor(mu) + 0.37]
        return [min(max(v, -3.0), n + 4.0) if abs(v) > 1e300 else v for v in out]

    for n in (1, 10, 100, 10**4, 10**7):
        for label, etas in (
            ("p near 0", [-30.0, -16.0, -9.0, -5.0]),
            ("moderate p", list(rng.normal(0, 1.5, 6))),
            ("p near 1", [5.0, 9.0, 16.0, 30.0]),
        ):
            rows = regimes.setdefault(f"n={n:g}, {label}", [])
            for eta in etas:
                eta32 = float(np.float32(eta))
                for y in targets(n, eta32):
                    rows.append((n, eta32, float(np.float32(y))))  # inputs rounded to float32
    return regimes


def measure_binomial_R(rng: np.random.Generator) -> None:
    print("\n## R (binomial): float64 forms against exact sums")
    rows = []
    for i in range(1500):
        n = int(np.exp(rng.uniform(0, math.log(1e7))))
        eta = float(rng.uniform(-25, 25)) if i % 3 else float(rng.uniform(-4, 4))
        p = 1 / (1 + math.exp(-eta))
        mu, sd = n * p, math.sqrt(n * p * (1 - p))
        kind = i % 6
        if kind == 0:
            y = float(round(mu))
        elif kind == 1:
            y = float(math.floor(mu + rng.normal() * 3 * sd))
        elif kind == 2:
            y = float(math.floor(mu + rng.choice([-1, 1]) * rng.uniform(5, 12) * sd + rng.uniform(-10, 10)))
        elif kind == 3:
            y = float(rng.choice([0, n]))
        elif kind == 4:
            y = float(math.floor(mu + rng.normal() * sd)) + 0.37
        else:
            y = float(rng.choice([-5.0, n + 7.0, math.floor(mu + 1000 * sd) + 3]))
        rows.append((n, eta, y))
    # exact masses in mpmath up to n = 2000, scipy sums (mirrored) above
    ref = np.array([ref_binomial_mp(*r) if r[0] <= 2000 else ref_binomial(*r) for r in rows])
    print(f"{sum(r[0] <= 2000 for r in rows)} of {len(rows)} rows against mpmath, the rest against scipy sums")
    eta = torch.tensor([r[1] for r in rows], dtype=F64)
    nn = torch.tensor([float(r[0]) for r in rows], dtype=F64)
    yy = torch.tensor([r[2] for r in rows], dtype=F64)
    for nodes in (16, 24, 32, 40):
        v = binomial_crps(eta, nn, yy, nodes=nodes, tail_log=TAIL_LOG).numpy()
        e = rel_err(v, ref, np.zeros_like(ref) + 1e-300)
        i = int(np.argmax(e))
        print(f"centred, {nodes} nodes: max rel err {e.max():.1e}  (n={rows[i][0]}, logits={rows[i][1]:.3g}, y={rows[i][2]})")
    # independent check of the reference: mpmath E|X-y| - E|X-X'|/2 for small n
    small = [r for r in rows if r[0] <= 60][:120]
    small += [(n, e, y) for n in (1, 2, 7, 30) for e in (-12.0, -1.0, 0.0, 2.5, 12.0) for y in (-2.0, 0.0, 1.0, 0.5, n - 0.25, float(n), n + 3.0)]
    mp = np.array([ref_binomial_mp(*r) for r in small])
    sc = np.array([ref_binomial(*r) for r in small])
    v = binomial_crps(torch.tensor([r[1] for r in small], dtype=F64), torch.tensor([float(r[0]) for r in small], dtype=F64),
                      torch.tensor([r[2] for r in small], dtype=F64)).numpy()
    print(f"reference (scipy sums) against mpmath E|X-y| - E|X-X'|/2, {len(small)} rows, n <= 60: {rel_err(sc, mp, 1e-300 + 0 * mp).max():.1e}")
    print(f"centred (float64 defaults: 40 nodes, tail e^-37) against mpmath, same rows: {rel_err(v, mp, 1e-300 + 0 * mp).max():.1e}")
    pub = binomial_crps_published(torch.tensor([r[1] for r in small], dtype=F64), torch.tensor([float(r[0]) for r in small], dtype=F64),
                                  torch.tensor([r[2] for r in small], dtype=F64), 60).numpy()
    print(f"published sum form, float64, against mpmath, same rows: {rel_err(pub, mp, 1e-300 + 0 * mp).max():.1e} "
          f"(relative to max(score, 1e-3 sd): {rel_err(pub, mp, 1e-3 * np.array([math.sqrt(r[0] / (2 + math.exp(r[1]) + math.exp(-r[1]))) for r in small])).max():.1e})")
    va = binomial_crps_moivre(torch.tensor([r[1] for r in small], dtype=F64), torch.tensor([float(r[0]) for r in small], dtype=F64),
                              torch.tensor([r[2] for r in small], dtype=F64)).numpy()
    print(f"variant A (de Moivre + betainc), float64, against mpmath, same rows: {rel_err(va, mp, 1e-300 + 0 * mp).max():.1e} "
          f"(relative to max(score, 1e-3 sd): {rel_err(va, mp, 1e-3 * np.array([math.sqrt(r[0] / (2 + math.exp(r[1]) + math.exp(-r[1]))) for r in small])).max():.1e})")
    va = binomial_crps_moivre(eta, nn, yy).numpy()
    sdv = np.sqrt(nn.numpy() * torch.sigmoid(eta).numpy() * torch.sigmoid(-eta).numpy())
    print(f"variant A, float64, all {len(rows)} rows: max rel err {rel_err(va, ref, 1e-300 + 0 * ref).max():.1e}, "
          f"relative to max(score, 1e-3 sd): {rel_err(va, ref, 1e-3 * sdv).max():.1e}")


def _binomial_eval(fn, rows, dtype, **kw):
    eta = torch.tensor([r[1] for r in rows], dtype=dtype)
    nn = torch.tensor([float(r[0]) for r in rows], dtype=dtype)
    yy = torch.tensor([r[2] for r in rows], dtype=dtype)
    return fn(eta, nn, yy, **kw).detach().numpy().astype(np.float64)


def measure_binomial_P(rng: np.random.Generator) -> None:
    print("\n## P (binomial): float32 against float64 on the same float32 inputs")
    print("error relative to max(score, 1e-3 sd); 'pure' is relative to the score; log_prob: "
          "float32 against float64, error relative to max(|log_prob|, 1), rows with y in the support "
          "and log_prob > -80")
    print("'offset in f64': the same float32 form with np - m formed in float64 (diagnostic); "
          "'1-ulp': change of the score for a change eps * max(1, |logits|) of the logits")
    print("| regime | rows | centred | centred, pure | offset in f64 | 1-ulp | variant A | published | log_prob | neg/non-finite (centred) | neg (published) |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    worst = {}
    for name, rows in binomial_grid(rng).items():
        ref = _binomial_eval(binomial_crps, rows, F64)
        sd = np.array([math.sqrt(r[0] * float(torch.sigmoid(torch.tensor(r[1], dtype=F64)) * torch.sigmoid(torch.tensor(-r[1], dtype=F64)))) for r in rows])
        floor = 1e-3 * sd
        v32 = _binomial_eval(binomial_crps, rows, F32)
        e = rel_err(v32, ref, floor)
        pure = rel_err(v32, ref, 1e-300 + 0 * ref)
        v_ex = _binomial_eval(lambda a, b, c: binomial_crps(a, b, c, exact_offset=True), rows, F32)
        e_ex = rel_err(v_ex, ref, floor)
        # sensitivity of the score to one unit of float32 rounding of the logits
        eta64 = torch.tensor([r[1] for r in rows], dtype=F64, requires_grad=True)
        g64, = torch.autograd.grad(binomial_crps(eta64, torch.tensor([float(r[0]) for r in rows], dtype=F64),
                                                 torch.tensor([r[2] for r in rows], dtype=F64)).sum(), eta64)
        ulp = 2.0**-24 * np.maximum(1.0, np.abs([r[1] for r in rows]))
        cond = (np.abs(g64.numpy()) * ulp / np.maximum(ref, floor)).max()
        va = _binomial_eval(binomial_crps_moivre, rows, F32)
        ea = rel_err(va, ref, floor)
        max_n = max(r[0] for r in rows)
        if max_n <= 10**4:
            vp = _binomial_eval(lambda a, b, c: binomial_crps_published(a, b, c, max_n), rows, F32)
            ep = f"{rel_err(vp, ref, floor).max():.1e}"
            negp = int((vp < 0).sum())
        else:
            ep, negp = "(not run)", "-"
        # log_prob on the in-support rows
        ins = [r for r in rows if 0 <= r[2] <= r[0] and r[2] == math.floor(r[2])]
        lp = []
        for dt in (F32, F64):
            eta = torch.tensor([r[1] for r in ins], dtype=dt)
            nn = torch.tensor([float(r[0]) for r in ins], dtype=dt)
            yy = torch.tensor([r[2] for r in ins], dtype=dt)
            lp.append(_BIN_HEAD._log_prob({"logits": eta, "total_count": nn}, yy).numpy().astype(np.float64))
        fin = np.isfinite(lp[1]) & (lp[1] > -80)
        elp = (np.abs(lp[0] - lp[1]) / np.maximum(np.abs(lp[1]), 1.0))[fin].max() if fin.any() else float('nan')
        bad = int((~np.isfinite(v32)).sum() + (v32 < 0).sum())
        i = int(np.argmax(e))
        worst[name] = rows[i]
        print(f"| {name} | {len(rows)} | {e.max():.1e} | {pure.max():.1e} | {e_ex.max():.1e} | {cond:.1e} | {ea.max():.1e} | {ep} | {elp:.1e} | {bad} | {negp} |")
    print("worst rows of the centred form:", {k: (v[0], round(v[1], 3), v[2]) for k, v in worst.items()})


def measure_binomial_G(rng: np.random.Generator) -> None:
    print("\n## G (binomial): gradients")
    rows = [r for rows in binomial_grid(rng).values() for r in rows]
    # degenerate rows: no trials, and probabilities that underflow float32
    extreme = [(n, e, y) for n in (0, 1, 1000) for e in (-100.0, -88.0, 88.0, 100.0, 0.0) for y in (0.0, -1.0, 0.5, float(n), n + 2.0)]
    for dt in (F32, F64):
        eta = torch.tensor([r[1] for r in extreme], dtype=dt, requires_grad=True)
        v = binomial_crps(eta, torch.tensor([float(r[0]) for r in extreme], dtype=dt), torch.tensor([r[2] for r in extreme], dtype=dt))
        (g,) = torch.autograd.grad(v.sum(), eta)
        print(f"{dt}: {len(extreme)} degenerate rows (n = 0, |logits| up to 100): non-finite values {int((~torch.isfinite(v)).sum())}, "
              f"non-finite gradients {int((~torch.isfinite(g)).sum())}, negative values {int((v < 0).sum())}")
    out = {}
    for dt in (F32, F64):
        eta = torch.tensor([r[1] for r in rows], dtype=dt, requires_grad=True)
        nn = torch.tensor([float(r[0]) for r in rows], dtype=dt)
        yy = torch.tensor([r[2] for r in rows], dtype=dt, requires_grad=True)
        v = binomial_crps(eta, nn, yy)
        ge, gy = torch.autograd.grad(v.sum(), (eta, yy))
        out[dt] = (ge.numpy().astype(np.float64), gy.numpy().astype(np.float64), v.detach().numpy().astype(np.float64))
    ge32, gy32, _ = out[F32]
    ge64, gy64, v64 = out[F64]
    print(f"non-finite gradients: float32 {int((~np.isfinite(ge32)).sum() + (~np.isfinite(gy32)).sum())}, "
          f"float64 {int((~np.isfinite(ge64)).sum() + (~np.isfinite(gy64)).sum())} of {2 * len(rows)}")
    # scale of the logits gradient: d mu / d eta = sd^2, so the natural unit is sd^2 / max(sd, 1)... use sd
    sd = np.array([math.sqrt(r[0] * float(torch.sigmoid(torch.tensor(r[1], dtype=F64)) * torch.sigmoid(torch.tensor(-r[1], dtype=F64)))) for r in rows])
    var = sd**2
    # d CRPS / d logits = (d CRPS / d mu) var + (d CRPS / d sd) d sd / d logits: var is its scale
    eg = np.abs(ge32 - ge64) / np.maximum(np.abs(ge64), var)
    i = int(np.argmax(eg))
    print(f"d CRPS / d logits, float32 against float64, relative to max(|g|, var): max {eg.max():.1e}, "
          f"median {np.median(eg):.1e} (worst n={rows[i][0]}, logits={rows[i][1]:.3g}, y={rows[i][2]})")
    for nmax in (1, 10, 100, 10**4, 10**7):
        sel = np.array([r[0] == nmax for r in rows])
        print(f"   rows with n = {nmax:g}: max {eg[sel].max():.1e}")
    # d CRPS / dy against 2 F(floor(y)) - 1, at non-integer targets inside the support
    sel = [i for i, r in enumerate(rows) if r[2] != math.floor(r[2]) and 0 < r[2] < r[0]]
    f = np.array([2 * (stats.binom.cdf(math.floor(rows[i][2]), rows[i][0], float(torch.sigmoid(torch.tensor(rows[i][1], dtype=F64))))) - 1 for i in sel])
    print(f"d CRPS / d y at {len(sel)} non-integer targets against 2F(floor y) - 1: float64 {np.abs(gy64[sel] - f).max():.1e}, float32 {np.abs(gy32[sel] - f).max():.1e} (absolute)")
    # finite-difference check of d/dlogits in float64
    eta = torch.tensor([r[1] for r in rows], dtype=F64)
    nn = torch.tensor([float(r[0]) for r in rows], dtype=F64)
    yy = torch.tensor([r[2] for r in rows], dtype=F64)
    hstep = 1e-6
    fd = (binomial_crps(eta + hstep, nn, yy) - binomial_crps(eta - hstep, nn, yy)).numpy() / (2 * hstep)
    resolved = 1e-16 * np.abs(v64) / hstep < 1e-4 * np.maximum(np.abs(ge64), 1e-3 * var)
    efd = (np.abs(fd - ge64) / np.maximum(np.abs(ge64), 1e-3 * var))[resolved]
    print(f"float64 autograd against central differences (h = 1e-6), relative to max(|g|, 1e-3 var): max {efd.max():.1e} "
          f"on the {int(resolved.sum())} rows where differences resolve the gradient")


def time_fn(fn, repeats: int = 30) -> float:
    times = []
    for _ in range(repeats + 3):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    return 1000 * statistics.median(times[3:])


def measure_C() -> None:
    print("\n## C: cost of the score and its backward pass, 4000 elements, float32, one thread (ms, median)")
    torch.set_num_threads(1)
    rows = 4000
    print("| head | n | head.nll | bare -log_prob | centred CRPS | variant A | published (dense, max n) |")
    print("|---|---|---|---|---|---|---|")
    for n in (10, 100, 10**4):
        head = kleros.layers.IndependentBinomial(total_count=float(n))
        torch.manual_seed(0)
        raw = torch.randn(rows, 1, requires_grad=True)
        with torch.no_grad():
            y = head.sample(head(raw))

        def nll():
            torch.autograd.grad(head.nll(head(raw), y).sum(), raw)

        def bare():
            p = head(raw)
            torch.autograd.grad(-head._log_prob(p, y).sum(), raw)

        def cen():
            p = head(raw)
            torch.autograd.grad(binomial_crps(p["logits"], p["total_count"], y).sum(), raw)

        def var_a():
            p = head(raw)
            torch.autograd.grad(binomial_crps_moivre(p["logits"], p["total_count"], y).sum(), raw)

        def pub():
            p = head(raw)
            torch.autograd.grad(binomial_crps_published(p["logits"], p["total_count"], y, n).sum(), raw)

        reps = 30 if n <= 100 else 5
        print(f"| IndependentBinomial | {n:g} | {time_fn(nll):.2f} | {time_fn(bare):.2f} | {time_fn(cen):.2f} | {time_fn(var_a):.2f} | {time_fn(pub, reps):.2f} |", flush=True)
    print()
    print("| head | n = max_total_count | head.nll | bare -log_prob | centred CRPS (table) | blocked table | published (table, lgamma) | cdf (forward only) |")
    print("|---|---|---|---|---|---|---|---|")
    for n in (10, 100, 10**4):
        head = kleros.layers.IndependentBetaBinomial(total_count=float(n))
        torch.manual_seed(0)
        rr = rows if n <= 100 else 400
        raw = torch.randn(rr, 2, requires_grad=True)
        with torch.no_grad():
            y = head.sample(head(raw))

        def nll():
            torch.autograd.grad(head.nll(head(raw), y).sum(), raw)

        def cen():
            p = head(raw)
            v = beta_binomial_crps(p["proportion"], p["concentration"], p["total_count"], y, n)
            torch.autograd.grad(v.sum(), raw)

        def bare():
            p = head(raw)
            torch.autograd.grad(-head._log_prob(p, y).sum(), raw)

        def blk():
            p = head(raw)
            v = beta_binomial_crps_blocked(p["proportion"], p["concentration"], p["total_count"], y, n)
            torch.autograd.grad(v.sum(), raw)

        def pub():
            p = head(raw)
            v = beta_binomial_crps_published(p["proportion"], p["concentration"], p["total_count"], y, n)
            torch.autograd.grad(v.sum(), raw)

        def cdf():
            with torch.no_grad():
                head.cdf(head(raw), y)

        reps = 30 if n <= 100 else 3
        scale = rows / rr
        tag = "" if rr == rows else f" (tables timed on {rr} rows, x{scale:g})"
        print(f"| IndependentBetaBinomial{tag} | {n:g} | {time_fn(nll):.2f} | {time_fn(bare):.2f} | {time_fn(cen, reps) * scale:.1f} | {time_fn(blk, reps) * scale:.1f} | {time_fn(pub, reps) * scale:.1f} | {time_fn(cdf, reps) * scale:.1f} |", flush=True)


def bb_grid() -> dict[str, list[tuple[int, float, float, float]]]:
    regimes: dict[str, list[tuple[int, float, float, float]]] = {}
    for n in (1, 10, 100, 1000, 10**4):
        for label, pis in (("proportion near 0", [1e-6, 1e-3]), ("moderate proportion", [0.3, 0.5, 0.77]), ("proportion near 1", [0.999, 1 - 1e-6])):
            for c in (0.1, 1.0, 100.0, 1e4, 1e7):
                rows = regimes.setdefault(f"n={n:g}, {label}", [])
                for pi in pis:
                    pi32 = float(np.float32(pi))
                    c32 = float(np.float32(c))
                    mu = n * pi32
                    sd = math.sqrt(n * pi32 * (1 - pi32) * (c32 + n) / (c32 + 1))
                    ys = {float(round(mu)), float(math.floor(mu + sd)), float(math.ceil(mu - sd)), float(math.floor(mu + 3 * sd)),
                          float(math.ceil(mu - 3 * sd)), 0.0, float(n), -3.0, n + 4.0, math.floor(mu) + 0.37}
                    for y in ys:
                        y = float(np.float32(min(max(y, -3.0), n + 4.0)))
                        rows.append((n, pi32, c32, y))
    return regimes


def measure_bb() -> None:
    print("\n## R (beta-binomial): float64 table form against mpmath, exact masses")
    rows = []
    rng = np.random.default_rng(5)
    for i in range(160):
        n = int(rng.choice([1, 3, 10, 40, 100, 300]))
        pi = float(rng.uniform(0.01, 0.99)) if i % 4 else float(rng.choice([1e-6, 1 - 1e-6]))
        c = float(np.exp(rng.uniform(math.log(0.1), math.log(1e6))))
        mu = n * pi
        y = float(rng.choice([0.0, float(n), float(round(mu)), round(mu) + 0.4, -2.0, n + 3.0, float(rng.integers(0, n + 1))]))
        rows.append((n, pi, c, y))
    ref = np.array([ref_beta_binomial_mp(*r) for r in rows])
    t = lambda k, dt: torch.tensor([r[k] for r in rows], dtype=dt)
    v = beta_binomial_crps(t(1, F64), t(2, F64), t(0, F64), t(3, F64), 300).numpy()
    print(f"{len(rows)} rows, n <= 300: max rel err {rel_err(v, ref, 1e-300 + 0 * ref).max():.1e}")
    vp = beta_binomial_crps_published(t(1, F64), t(2, F64), t(0, F64), t(3, F64), 300).numpy()
    print(f"published sum form, float64, lgamma masses: max rel err {rel_err(vp, ref, 1e-300 + 0 * ref).max():.1e}")

    print("\n## P (beta-binomial): float32 against float64 on the same float32 inputs")
    print("| regime | rows | centred (table) | centred, pure | centred, not normalised | blocked table | blocked, float64 | published | log_prob | neg/non-finite (centred) | neg (published) |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    head = kleros.layers.IndependentBetaBinomial()
    for name, rows in bb_grid().items():
        M = max(r[0] for r in rows)
        res = {}
        for dt in (F32, F64):
            pi, c, n, y = (torch.tensor([r[k] for r in rows], dtype=dt) for k in (1, 2, 0, 3))
            mass, j = _bb_table(pi, c, n, M)
            res[dt] = (
                beta_binomial_crps(pi, c, n, y, M).numpy().astype(np.float64),
                rps_from_table(mass, j, n, y, normalise=False).numpy().astype(np.float64),
                beta_binomial_crps_published(pi, c, n, y, M).numpy().astype(np.float64),
                beta_binomial_crps_blocked(pi, c, n, y, M).numpy().astype(np.float64),
            )
        ref = res[F64][0]
        sd = np.array([math.sqrt(r[0] * r[1] * (1 - r[1]) * (r[2] + r[0]) / (r[2] + 1)) for r in rows])
        floor = 1e-3 * sd
        e = rel_err(res[F32][0], ref, floor)
        pure = rel_err(res[F32][0], ref, 1e-300 + 0 * ref)
        eu = rel_err(res[F32][1], ref, floor)
        ep = rel_err(res[F32][2], ref, floor)
        eb = rel_err(res[F32][3], ref, floor)
        eb64 = rel_err(res[F64][3], ref, floor)
        ins = [r for r in rows if 0 <= r[3] <= r[0] and r[3] == math.floor(r[3])]
        lp = []
        for dt in (F32, F64):
            pi, c, n, y = (torch.tensor([r[k] for r in ins], dtype=dt) for k in (1, 2, 0, 3))
            lp.append(head._log_prob({"proportion": pi, "concentration": c, "total_count": n}, y).numpy().astype(np.float64))
        fin = np.isfinite(lp[1]) & (lp[1] > -80)
        elp = (np.abs(lp[0] - lp[1]) / np.maximum(np.abs(lp[1]), 1.0))[fin].max()
        bad = int((~np.isfinite(res[F32][0])).sum() + (res[F32][0] < 0).sum())
        print(f"| {name} | {len(rows)} | {e.max():.1e} | {pure.max():.1e} | {eu.max():.1e} | {eb.max():.1e} | {eb64.max():.1e} | {ep.max():.1e} | {elp:.1e} | {bad} | {int((res[F32][2] < 0).sum())} |")

    print("\n## G (beta-binomial): gradients in the distribution parameters, float32 against float64")
    print("d/d proportion relative to max(|g|, n); d/d log(concentration) = c d/dc relative to max(|g|, sd)")
    rows = [r for rows in bb_grid().values() for r in rows if r[0] <= 1000]
    M = 1000
    sd = np.array([math.sqrt(r[0] * r[1] * (1 - r[1]) * (r[2] + r[0]) / (r[2] + 1)) for r in rows])
    nvec = np.array([float(r[0]) for r in rows])
    for label, patch in (("library phi_ratio", None), ("phi_ratio with where", phi_ratio_where)):
        saved = _math.phi_ratio
        if patch is not None:
            _set_math("phi_ratio", patch)
        try:
            g = {}
            for dt in (F32, F64):
                pi, c, n, y = (torch.tensor([r[k] for r in rows], dtype=dt) for k in (1, 2, 0, 3))
                pi.requires_grad_(True)
                c.requires_grad_(True)
                yy = y.clone().requires_grad_(True)
                v = beta_binomial_crps(pi, c, n, yy, M)
                gp, gc, gy = torch.autograd.grad(v.sum(), (pi, c, yy))
                g[dt] = [gp.double().numpy(), (gc * c).detach().double().numpy(), gy.double().numpy()]
        finally:
            _set_math("phi_ratio", saved)
        ep = np.abs(g[F32][0] - g[F64][0]) / np.maximum(np.abs(g[F64][0]), nvec)
        ec = np.abs(g[F32][1] - g[F64][1]) / np.maximum(np.abs(g[F64][1]), sd)
        nf = int(sum((~np.isfinite(t)).sum() for t in g[F32]) + sum((~np.isfinite(t)).sum() for t in g[F64]))
        ic, ip = int(np.argmax(ec)), int(np.argmax(ep))
        print(f"{label}: non-finite {nf}; d/d proportion max {ep.max():.1e} (median {np.median(ep):.1e}, worst row {rows[ip]}); "
              f"d/d log c max {ec.max():.1e} (median {np.median(ec):.1e}, worst row {rows[ic]})")
    sel = [i for i, r in enumerate(rows) if r[3] != math.floor(r[3]) and 0 < r[3] < r[0]]
    f = []
    for i in sel:
        n, pi, c, y = rows[i]
        f.append(2 * stats.betabinom.cdf(math.floor(y), n, pi * c, (1 - pi) * c) - 1)
    f = np.array(f)
    print(f"d CRPS / d y at {len(sel)} non-integer targets against 2F(floor y) - 1 (scipy): float64 {np.abs(g[F64][2][sel] - f).max():.1e}, float32 {np.abs(g[F32][2][sel] - f).max():.1e}")


def measure_tail_bound() -> None:
    print("\n## B4: the clamp window of the binomial")
    L = TAIL_LOG
    worst = 0.0
    for sd in np.exp(np.linspace(math.log(1e-4), math.log(1e4), 400)):
        h = L / 3 + math.sqrt((L / 3) ** 2 + 2 * L * sd * sd)
        # 2 * sum_{s >= h} exp(-s^2 / (2(sd^2 + s/3))) over s = h, h+1, ... bounds the neglected terms
        s = h + np.arange(0, 200000)
        b = 2 * np.exp(-(s**2) / (2 * (sd * sd + s / 3))).sum()
        worst = max(worst, b / max(1.0, 0.2 * sd))
    print(f"Bernstein bound on the neglected terms, relative to max(1, 0.2 sd), over sd in [1e-4, 1e4]: {worst:.1e}")
    # the window size in sd and its effect: largest |y - mu| / max(sd, 1) inside it
    for sd in (0.01, 1.0, 3.0, 10.0, 100.0, 1000.0):
        h = L / 3 + math.sqrt((L / 3) ** 2 + 2 * L * sd * sd)
        print(f"   sd = {sd:g}: half-width h = {h:.1f} = {h / max(sd, 1e-300):.3g} sd")


if __name__ == "__main__":
    parts = sys.argv[1:] or ["R", "P", "G", "B", "C", "bound"]
    rng = np.random.default_rng(0)
    if "R" in parts:
        measure_binomial_R(np.random.default_rng(1))
    if "R2" in parts or "R" in parts:
        measure_binomial_sweep()
        measure_binomial_exact_small()
    if "P" in parts:
        measure_binomial_P(np.random.default_rng(2))
    if "G" in parts:
        measure_binomial_G(np.random.default_rng(2))
    if "bound" in parts:
        measure_tail_bound()
    if "B" in parts:
        measure_bb()
    if "C" in parts:
        measure_C()
