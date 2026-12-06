"""Candidate methods of design 0009, next to the methods of kleros 0.6.0 (the baseline).

Not library code: written to measure. Every function is ONNX-safe in the sense of SPEC §8 (a
fixed number of operations, no Python branch on tensor values) and takes the dtype of its
inputs. The baseline functions call the library unchanged.
"""

import math
from collections.abc import Callable

import torch
import torch.nn.functional as F
from torch import Tensor

from kleros import _math
from kleros.layers.heads.beta import beta_quantile as baseline_beta_quantile

# ---------------------------------------------------------------- root finding


def attach_implicit_grad(x: Tensor, cdf: Callable[[Tensor], Tensor], levels: Tensor) -> Tensor:
    """Return ``x`` (a root found without gradient) with the implicit-function gradient.

    The same rule as ``_math.bisect``: ``x - (r - r.detach()) / cdf'(x)`` with the residual
    ``r = cdf(x) - levels``. Nothing is added when gradients are off.
    """
    if not torch.is_grad_enabled():
        return x
    residual = cdf(x) - levels
    if not residual.requires_grad:
        return x
    with torch.no_grad():
        slope = torch.func.jvp(cdf, (x,), (torch.ones_like(x),))[1]
        positive = slope > 0
        safe = torch.where(positive, slope, torch.ones_like(slope))
    step = (residual - residual.detach()) / safe
    return x - torch.where(positive, step, torch.zeros_like(step))


def newton_bracketed(
    fn: Callable[[Tensor], tuple[Tensor, Tensor]], lo: Tensor, hi: Tensor, x0: Tensor, steps: int
) -> Tensor:
    """Safeguarded Newton, as ``_math.newton_bisect``: ``fn(t)`` gives ``g(t)`` and its slope."""
    t = torch.minimum(torch.maximum(x0, lo), hi)
    for _ in range(steps):
        g, slope = fn(t)
        up = g < 0
        lo = torch.where(up, t, lo)
        hi = torch.where(up, hi, t)
        newton = t - g / slope
        inside = (newton >= lo) & (newton <= hi)
        t = torch.where(inside, newton, (lo + hi) / 2)
    return t


# ---------------------------------------------------------------- incomplete beta


def betainc_cf_at(a: Tensor, b: Tensor, depth: int) -> Callable[[Tensor, Tensor], Tensor]:
    """Return ``(x, y) -> I_x(a, b)`` by the continued fraction, evaluated backwards.

    ``I_x(a, b) = x^a y^b / (a B(a, b)) / (1 + d1 / (1 + d2 / (1 + ...)))`` with
    ``d_{2m+1} = -(a + m)(a + b + m) x / ((a + 2m)(a + 2m + 1))`` and
    ``d_{2m} = m (b - m) x / ((a + 2m - 1)(a + 2m))`` [NR 6.4]. It converges fast for
    ``x < (a + 1) / (a + b + 2)``; above, the symmetry ``1 - I_y(b, a)``. ``depth`` terms,
    evaluated from the last (the depth-th convergent, as Lentz's method would give after
    ``depth / 2`` iterations), with the coefficients of ``x`` computed once for both
    orientations. Paulson's approximation above ``ab / (a + b) > 1000``, as the baseline.
    """
    big = a * b / (a + b) > _math.BETAINC_SWITCH
    one = torch.ones_like(a)
    sa, sb = torch.where(big, one, a), torch.where(big, one, b)

    def coefficients(p: Tensor, r: Tensor) -> list[Tensor]:
        out = []
        for j in range(1, depth + 1):
            if j % 2:  # d_{2m+1}, m = (j - 1) / 2
                m = (j - 1) // 2
                out.append(-(p + m) * (p + r + m) / ((p + 2 * m) * (p + 2 * m + 1)))
            else:  # d_{2m}
                m = j // 2
                out.append(m * (r - m) / ((p + 2 * m - 1) * (p + 2 * m)))
        return out

    ca, cb = coefficients(sa, sb), coefficients(sb, sa)
    split = (sa + 1) / (sa + sb + 2)
    c1, c2 = 1 / (9 * a), 1 / (9 * b)
    log_ba = torch.log(b) - torch.log(a)

    def evaluate(x: Tensor, y: Tensor) -> Tensor:
        swap = x >= split
        xx, yy = torch.where(swap, y, x), torch.where(swap, x, y)
        pp = torch.where(swap, sb, sa)
        f = torch.zeros_like(xx)
        for j in range(depth - 1, -1, -1):
            f = torch.where(swap, cb[j], ca[j]) * xx / (1 + f)
        log_pref = _math.log_beta_prefactor(sa, sb, x, y)
        v = torch.exp(log_pref - torch.log(pp)) / (1 + f)
        series = torch.where(swap, 1 - v, v)
        lf3 = ((log_ba + torch.log(x) - torch.log(y)) / 3).clamp(-30.0, 30.0)
        f3 = torch.exp(lf3)
        z = ((1 - c2) * _math.expm1(lf3) + (c1 - c2)) / torch.sqrt(c2 * f3 * f3 + c1)
        return torch.where(big, _math.normal_cdf(z), series.clamp(0.0, 1.0))

    return evaluate


def series_log_sum_chunked(
    like: Tensor, log_step: Callable[[Tensor], Tensor], terms: int, chunk: int
) -> tuple[Tensor, Tensor]:
    """Return ``log(1 + sum_n exp(L_n))`` and ``L_last``, with ``L_n = sum_{j<=n} step_j``.

    The series of the baseline, ``log_sum_exp_series(cumsum(log(x * ratio)))``, in blocks
    of ``chunk`` terms: each block adds the last partial sum of the previous one and
    rescales a running log-sum-exp, so only ``[N, chunk]`` temporaries exist at a time.
    ``log_step(n)`` gives the log increments ``log(x * ratio_n)`` at the indices ``n``.
    """
    carry = torch.zeros_like(like)
    run_max = torch.zeros_like(like)  # the "1 +" of the series: exp(0)
    run_sum = torch.ones_like(like)
    last = carry
    for start in range(0, terms, chunk):
        n = torch.arange(start, min(start + chunk, terms), dtype=like.dtype, device=like.device)
        block = carry[..., None] + torch.cumsum(log_step(n), -1)
        new_max = torch.maximum(run_max, block.max(-1).values)
        run_sum = run_sum * torch.exp(run_max - new_max) + torch.exp(
            block - new_max[..., None]
        ).sum(-1)
        run_max = new_max
        carry = block[..., -1]
        last = carry
    return run_max + torch.log(run_sum), last


def betainc_chunked_at(a: Tensor, b: Tensor, chunk: int = 64) -> Callable[[Tensor, Tensor], Tensor]:
    """The baseline ``betainc_at`` with its series summed in blocks (no ``[N, 511]`` tensors).

    Same prefactor, symmetry at ``x > 1/2``, truncation guard and Paulson branch; the
    term ratios ``(s + n) / (a' + 1 + n)`` are formed per block from the shapes.
    """
    big = a * b / (a + b) > _math.BETAINC_SWITCH
    one = torch.ones_like(a)
    sa, sb = torch.where(big, one, a), torch.where(big, one, b)
    s = sa + sb
    rem = _math.stirling_rem(sa) + _math.stirling_rem(sb) - _math.stirling_rem(s)
    half_log = 0.5 * (torch.log(sa) + torch.log(sb) - torch.log(s)) - _math.LOG_SQRT_2PI - rem
    c1, c2 = 1 / (9 * a), 1 / (9 * b)
    log_ba = torch.log(b) - torch.log(a)

    def evaluate(x: Tensor, y: Tensor) -> Tensor:
        swap = x > 0.5
        aa, bb = torch.where(swap, sb, sa), torch.where(swap, sa, sb)
        xx, yy = torch.where(swap, y, x), torch.where(swap, x, y)
        log_pref = (
            -(aa * _math.phi_ratio(xx, aa / s) + bb * _math.phi_ratio(yy, bb / s))
            + half_log
            - torch.log(aa)
        )

        def log_step(n: Tensor) -> Tensor:
            return torch.log(xx[..., None] * ((s[..., None] + n) / (aa[..., None] + 1 + n)))

        log_sum, last = series_log_sum_chunked(xx, log_step, _math.BETAINC_TERMS - 1, chunk)
        v = torch.exp(log_pref + log_sum).clamp(max=1.0)
        truncated = (last - log_sum) > math.log(1e-7)
        v = torch.where(truncated, torch.ones_like(v), v)
        series = torch.where(swap, 1 - v, v)
        lf3 = ((log_ba + torch.log(x) - torch.log(y)) / 3).clamp(-30.0, 30.0)
        f3 = torch.exp(lf3)
        z = ((1 - c2) * _math.expm1(lf3) + (c1 - c2)) / torch.sqrt(c2 * f3 * f3 + c1)
        return torch.where(big, _math.normal_cdf(z), series)

    return evaluate


# ---------------------------------------------------------------- incomplete gamma


def gammainc_chunked_at(a: Tensor, chunk: int = 64) -> Callable[[Tensor], Tensor]:
    """The baseline ``gammainc_at`` with its series summed in blocks (no ``[N, 255]`` tensors)."""
    ac = a.clamp(max=_math.GAMMAINC_SWITCH)
    log_norm = -0.5 * torch.log(2 * math.pi * ac) - _math.stirling_rem(ac)
    use_series = a < _math.GAMMAINC_SWITCH
    wh_shift, wh_scale = 1 / (9 * a), 3 * torch.sqrt(a)

    def evaluate(x: Tensor) -> Tensor:
        log_pref = -ac * _math.phi_ratio(x, ac) + log_norm

        def log_step(n: Tensor) -> Tensor:
            return torch.log(x[..., None] / (ac[..., None] + 1 + n))

        log_sum, last = series_log_sum_chunked(x, log_step, _math.GAMMAINC_TERMS - 1, chunk)
        series = torch.exp(log_pref + log_sum).clamp(max=1.0)
        truncated = (last - log_sum) > math.log(1e-7)
        series = torch.where(truncated, torch.ones_like(series), series)
        u = ((x - a) / a).clamp(min=-1.0)
        wh = _math.normal_cdf((_math._cbrt1p_minus_1(u) + wh_shift) * wh_scale)
        return torch.where(use_series, series, wh)

    return evaluate


def gammainc_split_at(a: Tensor, terms: int, cf_steps: int) -> Callable[[Tensor], Tensor]:
    """Return ``x -> P(a, x)``: the series below ``a + sqrt(a) + 1``, Legendre's CF above.

    The split of ``_math.log_gammainc_pair``: below it the terms of the series peak within
    ``sqrt(a) + 1`` of the start, so ``terms`` can be far fewer than the baseline's 256;
    above it the continued fraction (``cf_steps`` steps of the modified Lentz method)
    gives ``Q``, and ``P = 1 - Q``. Wilson-Hilferty from ``a = 300``, as the baseline.
    """
    ac = a.clamp(max=_math.GAMMAINC_SWITCH)
    split = ac + torch.sqrt(ac) + 1
    log_norm = -0.5 * torch.log(2 * math.pi * ac) - _math.stirling_rem(ac)
    denom = ac[..., None] + torch.arange(1, terms, dtype=a.dtype, device=a.device)
    log_cf_norm = 0.5 * torch.log(ac) - _math.LOG_SQRT_2PI - _math.stirling_rem(ac)
    use_series = a < _math.GAMMAINC_SWITCH
    wh_shift, wh_scale = 1 / (9 * a), 3 * torch.sqrt(a)
    tiny = torch.finfo(a.dtype).tiny * 1e10

    def evaluate(x: Tensor) -> Tensor:
        lower = x <= split
        xs = torch.where(lower, x, split).clamp(min=torch.finfo(x.dtype).tiny)
        log_terms = torch.cumsum(torch.log(xs[..., None] / denom), -1)
        log_p = -ac * _math.phi_ratio(xs, ac) + log_norm + _math.log_sum_exp_series(log_terms)
        xc = torch.where(lower, split, x)
        bb = xc + 1 - ac
        c = torch.full_like(bb, 1 / tiny)
        d = 1 / bb
        h = d
        for i in range(1, cf_steps + 1):
            an = -i * (i - ac)
            bb = bb + 2
            d = an * d + bb
            d = torch.where(d.abs() < tiny, torch.full_like(d, tiny), d)
            c = bb + an / c
            c = torch.where(c.abs() < tiny, torch.full_like(c, tiny), c)
            d = 1 / d
            h = h * d * c
        log_q = -ac * _math.phi_ratio(xc, ac) + log_cf_norm + torch.log(h)
        p = torch.where(lower, torch.exp(log_p).clamp(max=1.0), 1 - torch.exp(log_q))
        u = ((x - a) / a).clamp(min=-1.0)
        wh = _math.normal_cdf((_math._cbrt1p_minus_1(u) + wh_shift) * wh_scale)
        return torch.where(use_series, p, wh)

    return evaluate


# ---------------------------------------------------------------- quantiles


def gamma_cdf_at(k: Tensor, cdf: str, terms: int, cf_steps: int) -> Callable[[Tensor], Tensor]:
    """``"series"`` (baseline), ``"chunked"`` or ``"split"``."""
    if cdf == "series":
        return _math.gammainc_at(k)
    if cdf == "chunked":
        return gammainc_chunked_at(k)
    return gammainc_split_at(k, terms, cf_steps)


def gamma_quantile_bisect(k: Tensor, q: Tensor, steps: int, cdf: str) -> Tensor:
    """Bisection in ``log x`` (the baseline's root finder) with a choice of cdf."""
    log_lo, log_hi = gamma_brackets(k, q)
    p_at = gamma_cdf_at(k, cdf, 256, 16)
    return torch.exp(_math.bisect(lambda t: p_at(torch.exp(t)), log_lo, log_hi, q, steps))


def gamma_brackets(k: Tensor, q: Tensor) -> tuple[Tensor, Tensor]:
    """The ``log x`` brackets of ``IndependentGamma._quantile_at`` (scale 1)."""
    log_lo = (torch.log(q) + _math.lgamma(k + 1)) / k + math.log1p(-1e-6)
    log_hi = torch.log(k + torch.sqrt(k) * torch.sqrt(q / (1 - q)))
    return torch.minimum(log_lo, log_hi), log_hi


def gamma_start(k: Tensor, q: Tensor, kind: str) -> Tensor:
    """A start in ``log x`` for the gamma quantile (scale 1).

    ``"wh"``: Wilson-Hilferty, ``k (1 - 1/(9k) + z / (3 sqrt k))^3``, with the left-tail
    asymptote ``(q Gamma(k + 1))^(1/k)`` where the cube is not positive. ``"nr"``: as
    ``"wh"`` for ``k > 1``; below, the start of Numerical Recipes' ``invgammp`` [NR 6.2]:
    ``t = 1 - k (0.253 + 0.12 k)``, ``x = (q / t)^(1/k)`` for ``q < t`` and
    ``x = 1 - log(1 - (q - t) / (1 - t))`` above.
    """
    z = _math.ndtri(q, 1 - q)
    cube = 1 - 1 / (9 * k) + z / (3 * torch.sqrt(k))
    tail = (torch.log(q) + _math.lgamma(k + 1)) / k
    positive = cube > 0
    wh = torch.log(k) + 3 * torch.log(torch.where(positive, cube, torch.ones_like(cube)))
    start = torch.where(positive, wh, tail)
    if kind == "wh":
        return start
    t = 1 - k * (0.253 + 0.12 * k)
    small_lo = (torch.log(q) - torch.log(t.clamp(min=1e-3))) / k
    small_hi = torch.log(1 - torch.log1p(-((q - t) / (1 - t)).clamp(max=1 - 1e-7)))
    small = torch.where(q < t, small_lo, small_hi)
    return torch.where(k <= 1, small, start)


def gamma_quantile_baseline(k: Tensor, q: Tensor, steps: int = 30) -> Tensor:
    """``IndependentGamma._quantile_at`` of kleros 0.6.0 (scale 1): bisection in ``log x``."""
    log_lo, log_hi = gamma_brackets(k, q)
    gammainc = _math.gammainc_at(k)
    return torch.exp(_math.bisect(lambda t: gammainc(torch.exp(t)), log_lo, log_hi, q, steps))


def gamma_quantile_newton(
    k: Tensor,
    q: Tensor,
    steps: int,
    start: str = "nr",
    cdf: str = "split",
    terms: int = 256,
    cf_steps: int = 16,
) -> Tensor:
    """Safeguarded Newton in ``log x`` on ``P(k, x) - q``, slope ``x f(x)``, implicit gradient.

    ``cdf="series"`` uses the baseline ``gammainc_at``; ``"split"`` uses
    :func:`gammainc_split_at` with ``terms`` and ``cf_steps``.
    """
    log_lo, log_hi = gamma_brackets(k, q)
    with torch.no_grad():
        kd, qd = k.detach(), q.detach()
        p_at = gamma_cdf_at(kd, cdf, terms, cf_steps)
        log_norm = -_math.lgamma(kd)

        def fn(t: Tensor) -> tuple[Tensor, Tensor]:
            x = torch.exp(t)
            slope = torch.exp(kd * t - x + log_norm)  # d P / d log x = x f(x)
            return p_at(x) - qd, slope

        x0 = gamma_start(kd, qd, start)
        t = newton_bracketed(fn, log_lo.detach(), log_hi.detach(), x0, steps)
    p_grad = gamma_cdf_at(k, cdf, terms, cf_steps)
    return torch.exp(attach_implicit_grad(t, lambda s: p_grad(torch.exp(s)), q))


def beta_start(a: Tensor, b: Tensor, q: Tensor) -> Tensor:
    """A start in ``logit y`` for the beta quantile, after Numerical Recipes' ``invbetai``.

    For ``a, b >= 1``, Abramowitz and Stegun 26.5.22 with the normal quantile;
    otherwise the two tail power laws ``y ~ (a w q)^(1/a)`` and
    ``1 - y ~ (b w (1 - q))^(1/b)``, ``w = t + u``, ``t = (a / (a + b))^a / a``,
    ``u = (b / (a + b))^b / b``, whichever side of ``t / w`` the level falls on [NR 6.4].
    Every branch in log space, so starts far in a tail keep their digits.
    """
    # 26.5.22, with the upper-tail normal quantile z_q: y = a / (a + b e^{2w}).
    z = -_math.ndtri(q, 1 - q)  # upper-tail quantile, as in A&S
    big = (a >= 1) & (b >= 1)
    aa, bb = torch.where(big, a, torch.full_like(a, 2.0)), torch.where(big, b, torch.full_like(b, 2.0))
    lam = (z * z - 3) / 6
    h = 2 / (1 / (2 * aa - 1) + 1 / (2 * bb - 1))
    w = z * torch.sqrt(h + lam) / h - (1 / (2 * bb - 1) - 1 / (2 * aa - 1)) * (
        lam + 5 / 6 - 2 / (3 * h)
    )
    as_start = torch.log(aa) - torch.log(bb) - 2 * w  # logit y
    # Tail power laws, in logs.
    log_s = torch.log(a + b)
    log_t = a * (torch.log(a) - log_s) - torch.log(a)
    log_u = b * (torch.log(b) - log_s) - torch.log(b)
    log_w = torch.logaddexp(log_t, log_u)
    lower = torch.log(q) < log_t - log_w
    log_y_lo = (torch.log(a) + log_w + torch.log(q)) / a  # log y, lower tail
    log_y_hi = (torch.log(b) + log_w + torch.log1p(-q)) / b  # log(1 - y), upper tail
    lo_logit = log_y_lo - torch.log(-torch.expm1(log_y_lo.clamp(max=-1e-7)))
    hi_logit = torch.log(-torch.expm1(log_y_hi.clamp(max=-1e-7))) - log_y_hi
    tails = torch.where(lower, lo_logit, hi_logit)
    return torch.where(big, as_start, tails)


def beta_quantile_newton(
    a: Tensor, b: Tensor, q: Tensor, steps: int, cdf: str = "cf", depth: int = 170
) -> tuple[Tensor, Tensor]:
    """Safeguarded Newton in ``t = logit y`` on ``I_y(a, b) - q``, implicit gradient.

    The slope ``y (1 - y) f(y) = y^a (1 - y)^b / B(a, b)`` is the centred prefactor of the
    series. Returns ``y`` and ``1 - y``, each accurate where the other rounds to 1, as
    the baseline does. ``cdf="series"`` uses the baseline ``betainc_at``, ``"cf"``
    :func:`betainc_cf_at` with ``depth`` terms.
    """
    info = torch.finfo(a.dtype)
    lo = torch.full_like(a, math.log(info.tiny * info.eps) - 2)

    def make(aa: Tensor, bb: Tensor) -> Callable[[Tensor], Tensor]:
        inc = (
            _math.betainc_at(aa, bb)
            if cdf == "series"
            else betainc_chunked_at(aa, bb)
            if cdf == "chunked"
            else betainc_cf_at(aa, bb, depth)
        )
        return lambda t: inc(torch.exp(-F.softplus(-t)), torch.exp(-F.softplus(t)))

    with torch.no_grad():
        ad, bd, qd = a.detach(), b.detach(), q.detach()
        cdf_t = make(ad, bd)

        def fn(t: Tensor) -> tuple[Tensor, Tensor]:
            y, ym = torch.exp(-F.softplus(-t)), torch.exp(-F.softplus(t))
            slope = torch.exp(_math.log_beta_prefactor(ad, bd, y, ym))
            return cdf_t(t) - qd, slope

        t = newton_bracketed(fn, lo, -lo, beta_start(ad, bd, qd), steps)
    t = attach_implicit_grad(t, make(a, b), q)
    upper, lower = torch.exp(-F.softplus(t)), torch.exp(-F.softplus(-t))
    y = torch.where(t > 0, 1 - upper, lower)
    return y, torch.where(t > 0, upper, 1 - lower)


def beta_quantile_baseline(a: Tensor, b: Tensor, q: Tensor, steps: int = 30) -> Tensor:
    """``beta_quantile`` of kleros 0.6.0: bisection in ``logit y``."""
    return baseline_beta_quantile(a, b, q, steps)[0]


def beta_quantile_bisect_chunked(a: Tensor, b: Tensor, q: Tensor, steps: int) -> Tensor:
    """The baseline's bisection in ``logit y`` with the block-summed series."""
    inc = betainc_chunked_at(a, b)
    info = torch.finfo(a.dtype)
    lo = torch.full_like(a, math.log(info.tiny * info.eps) - 2)
    t = _math.bisect(
        lambda t: inc(torch.exp(-F.softplus(-t)), torch.exp(-F.softplus(t))), lo, -lo, q, steps
    )
    upper, lower = torch.exp(-F.softplus(t)), torch.exp(-F.softplus(-t))
    return torch.where(t > 0, 1 - upper, lower)
