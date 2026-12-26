"""Shared numerical helpers.

Every function used on the serving path is built from ONNX-safe operations only (SPEC §8).
"""

import contextvars
import functools
import math
import statistics
from collections.abc import Callable, Sequence

import torch
from torch import Tensor
from torch.nn import functional as F

LOG_SQRT_2PI = 0.5 * math.log(2 * math.pi)
SQRT_2 = math.sqrt(2.0)
LOG_HALF = math.log(0.5)


def normal_cdf(z: Tensor) -> Tensor:
    """Return the standard normal cdf via ``erf`` (ONNX-safe; saturates in float32 near 5.3)."""
    return 0.5 * (1 + torch.erf(z / SQRT_2))


def normal_log_pdf(z: Tensor) -> Tensor:
    """Return the log density of the standard normal."""
    return -0.5 * z * z - LOG_SQRT_2PI


ERF_SERIES_TERMS = 13
# (-1)^n / (n! (2 n + 1)), the coefficients of erf(x) sqrt(pi) / (2 x) in x^2.
_ERF_SERIES = tuple((-1) ** n / (math.factorial(n) * (2 * n + 1)) for n in range(ERF_SERIES_TERMS))


def erf_small(x: Tensor) -> Tensor:
    """Return ``erf(x)`` for ``abs(x) <= 1/2`` from its Maclaurin series (training path).

    ``torch.erf`` is accurate in absolute terms: in float32 its error near 0 is a few
    ``1e-7`` whatever the result, 1e-4 of ``erf(0.003)``. The series keeps the relative
    accuracy (2e-16 in float64, 2e-7 in float32), which a score proportional to a small
    ``erf`` needs.
    """
    x2 = x * x
    series = torch.zeros_like(x)
    for c in reversed(_ERF_SERIES):
        series = c + x2 * series
    return (2 / math.sqrt(math.pi)) * x * series


def normal_abs_mean(mean: Tensor, std: Tensor) -> Tensor:
    """Return ``E|X|`` for ``X ~ N(mean, std**2)``: ``mean erf(z / sqrt 2) + 2 std pdf(z)``.

    With ``z = mean / std``. Both terms are non-negative, so nothing cancels. It is the
    expected absolute error of a normal distribution, the building block of the CRPS of
    the normal head and of the normal mixture (design 0011).
    """
    z = mean / std
    return mean * torch.erf(z / SQRT_2) + 2 * std * torch.exp(normal_log_pdf(z))


def inverse_softplus(v: Tensor) -> Tensor:
    """Return the inverse of ``softplus`` for ``v > 0``, accurate for small and large ``v``."""
    return v + torch.log(-torch.expm1(-v))


# Last power of the Taylor series of expm1 below |x| = 0.1, by dtype: the first omitted term,
# 0.1**n / (n + 1)!, is below 2e-9 for float32 (n = 6) and 1e-21 for float64 (n = 12).
EXPM1_ORDER = {torch.float64: 12}


def expm1(x: Tensor) -> Tensor:
    """Return ``exp(x) - 1`` with relative accuracy near 0, from ONNX-safe operations.

    ONNX has no ``Expm1``: the exporter writes ``exp(x) - 1``, which returns 0 for
    ``|x| < 6e-8`` in float32. Below ``|x| = 0.1`` this uses the Taylor series to ``x**6``
    in float32 (truncation below 2e-9) and to ``x**12`` in float64 (below 1e-21); above,
    ``exp(x) - 1``, whose rounding is amplified by at most ``e^x / (e^x - 1) <= 11``.
    Relative error below 3e-16 (float64) and 2e-7 (float32) under ``|x| = 0.1``, below
    1e-15 and 6e-7 above.
    """
    small = x.abs() < 0.1
    t = torch.where(small, x, torch.zeros_like(x))
    s = torch.ones_like(t)
    for k in range(EXPM1_ORDER.get(x.dtype, 6), 1, -1):
        s = 1 + t / k * s
    return torch.where(small, t * s, torch.exp(x) - 1)


# Below these, log_ndtr uses its asymptotic series. In float32 its next term, 105 / x**8 <=
# 1.1e-6, is smaller than the error of torch's float32 gradient (1e-5 at x = -16); float64,
# whose torch gradient is accurate, switches where the next term is below 2e-11.
LOG_NDTR_TAIL = {torch.float32: -10.0, torch.float64: -40.0}
# Above this, log Phi(x) = log1p(-Phi(-x)) with an accurate lower-tail Phi(-x).
LOG_NDTR_UPPER = 5.0


def log_ndtr(x: Tensor) -> Tensor:
    """Return ``log Phi(x)`` with accurate gradients in float32 (training path).

    ``torch.special.log_ndtr`` has accurate values, but its float32 gradient loses its digits
    below ``x = -1e3`` (6.5 times too large at ``-1e4``, 0.4 instead of 3e4 at ``-3e4``). Below
    ``LOG_NDTR_TAIL[dtype]`` this uses the asymptotic series
    ``-x**2 / 2 - log(-x) - log(2 pi) / 2 + log(1 - 1/x**2 + 3/x**4 - 15/x**6)``, whose
    gradient autograd computes exactly. Above ``LOG_NDTR_UPPER``, where ``log Phi(x)`` is a
    tiny negative number, ``log1p(-Phi(-x))`` keeps its relative accuracy, which torch's
    function loses (8 % at ``x = 15`` in float64, and no digit at ``x = 20``). In between,
    torch's function. Each branch gets a harmless input elsewhere, so that its gradient never
    enters the sum. Relative error in float32 below 2e-6 for the value and 1e-5 for the
    gradient, the largest near ``x = -9.5``.
    """
    limit = LOG_NDTR_TAIL.get(x.dtype, LOG_NDTR_TAIL[torch.float32])
    tail = x < limit
    upper = x > LOG_NDTR_UPPER
    edge = torch.full_like(x, limit)
    xt = torch.where(tail, x, edge)
    inv2 = 1 / (xt * xt)
    asymptotic = (
        -0.5 * xt * xt
        - torch.log(-xt)
        - LOG_SQRT_2PI
        + torch.log1p(-inv2 * (1 - inv2 * (3 - 15 * inv2)))
    )
    xu = torch.where(upper, x, torch.full_like(x, LOG_NDTR_UPPER))
    survival = torch.log1p(-ndtr(-xu))  # the lower-tail Phi(-x) of ndtr keeps its digits
    core = torch.special.log_ndtr(torch.where(tail | upper, torch.zeros_like(x), x))
    return torch.where(tail, asymptotic, torch.where(upper, survival, core))


def log1p(x: Tensor) -> Tensor:
    """Return ``log(1 + x)`` with relative accuracy near 0, from ONNX-safe operations.

    ONNX has no ``Log1p``: the exporter writes ``log(1 + x)``, which loses the digits of
    ``x`` below the rounding of ``1 + x``. With ``u = 1 + x``, ``log(u) * x / (u - 1)``
    corrects that rounding exactly (Goldberg's method), and ``x`` itself where ``u == 1``.
    """
    u = 1 + x
    d = u - 1
    rounded = d == 0
    safe = torch.where(rounded, torch.ones_like(d), d)  # the unselected branch stays finite
    return torch.where(rounded, x, torch.log(u) * (x / safe))


def bisect(
    cdf: Callable[[Tensor], Tensor],
    lo: Tensor,
    hi: Tensor,
    levels: Tensor,
    steps: int,
    density: Callable[[Tensor], Tensor] | None = None,
    newton_steps: int = 0,
) -> Tensor:
    """Solve ``cdf(x) = levels`` by bisection between ``lo`` and ``hi``.

    ``lo``, ``hi`` and the result have shape ``[..., S]``; ``levels`` broadcasts against
    them. ``cdf`` is elementwise in ``x``. The loop is unrolled into ``steps`` iterations
    of ONNX-safe operations. With ``density`` (the derivative of ``cdf``), ``newton_steps``
    safeguarded Newton steps follow from the midpoint of the last bracket: a step is kept
    only where it stays inside that bracket and lowers ``|cdf(x) - levels|`` (design 0021).

    Gradients follow the implicit function theorem: ``cdf(x; theta) = levels(theta)``
    gives ``dx/dtheta = -(dcdf/dtheta - dlevels/dtheta) / cdf'(x)``. Autograd through the
    loop would only see the brackets, because the comparisons have no derivative. When
    gradients are recorded, the loop therefore runs without them and
    :func:`implicit_gradient` attaches that gradient to the root.
    """
    with torch.no_grad():
        for _ in range(steps):
            mid = (lo + hi) / 2
            below = cdf(mid) < levels
            lo = torch.where(below, mid, lo)
            hi = torch.where(below, hi, mid)
        x = (lo + hi) / 2
        if density is not None and newton_steps > 0:
            residual = cdf(x) - levels
            for _ in range(newton_steps):
                trial = x - residual / density(x)
                inside = (trial >= lo) & (trial <= hi)  # False where trial is nan
                trial = torch.where(inside, trial, x)
                trial_residual = cdf(trial) - levels
                better = trial_residual.abs() < residual.abs()
                x = torch.where(better, trial, x)
                residual = torch.where(better, trial_residual, residual)
    return implicit_gradient(x, cdf, levels)


def implicit_gradient(x: Tensor, cdf: Callable[[Tensor], Tensor], levels: Tensor) -> Tensor:
    """Return the root ``x`` of ``cdf(x) = levels``, found without gradient, with its gradient.

    The implicit function theorem gives ``dx/dtheta = -(dcdf/dtheta - dlevels/dtheta) /
    cdf'(x)``. The result is ``x - (r - r.detach()) / cdf'(x)`` with the residual
    ``r = cdf(x) - levels``: the same value, and that gradient. ``cdf'`` comes from
    forward-mode differentiation and is treated as a constant; where it is 0, or below the
    smallest normal number (a root that underflowed), the gradient is 0. Without
    gradients (serving, export) nothing is added to the graph.
    """
    if not torch.is_grad_enabled():
        return x
    residual = cdf(x) - levels
    if not residual.requires_grad:
        return x
    token = _SLOPE_PASS.set(True)
    try:
        with torch.no_grad():
            slope = torch.func.jvp(cdf, (x,), (torch.ones_like(x),))[1]
    finally:
        _SLOPE_PASS.reset(token)
    with torch.no_grad():
        # A slope below the smallest normal number counts as 0: its reciprocal overflows.
        positive = slope >= torch.finfo(slope.dtype).tiny
        safe = torch.where(positive, slope, torch.ones_like(slope))
    step = (residual - residual.detach()) / safe
    return x - torch.where(positive, step, torch.zeros_like(step))


def newton_bisect(
    fn: Callable[[Tensor], tuple[Tensor, Tensor]],
    lo: Tensor,
    hi: Tensor,
    x0: Tensor,
    steps: int,
    *,
    best: bool = False,
) -> Tensor:
    """Solve ``g(x) = 0`` for an increasing ``g`` with a root in ``[lo, hi]``.

    ``fn(x)`` returns ``g(x)`` and its slope. Each step shrinks the bracket by the sign of
    ``g`` and takes the Newton step when it stays inside, the midpoint otherwise (safeguarded
    Newton), so it converges quadratically near the root and never leaves the bracket. For
    the inverses of the normal scores (design 0004, C1), whose ``g`` compares log tail
    probabilities. No gradient. Unrolled into ONNX-safe operations.

    With ``best``, the result is the evaluated point with the smallest ``|g|``, and the last
    step is not taken: ``steps`` counts evaluations. For a ``g`` that is rounding noise in
    part of the bracket, where a step can land anywhere inside it (design 0023, D1).
    """
    x = torch.minimum(torch.maximum(x0, lo), hi)
    best_x, best_g = x, None
    for i in range(steps):
        g, slope = fn(x)
        if best:
            size = g.abs()
            if best_g is None:
                best_x, best_g = x, size
            else:
                better = size < best_g
                best_x = torch.where(better, x, best_x)
                best_g = torch.where(better, size, best_g)
            if i == steps - 1:
                break
        up = g < 0
        lo = torch.where(up, x, lo)
        hi = torch.where(up, hi, x)
        newton = x - g / slope
        # Closed bounds: at the root the step lands on the bound it just set.
        inside = (newton >= lo) & (newton <= hi)
        x = torch.where(inside, newton, (lo + hi) / 2)
    return (best_x if best else x).detach()


def newton_root(
    fn: Callable[[Tensor], tuple[Tensor, Tensor]],
    cdf: Callable[[Tensor], Tensor],
    lo: Tensor,
    hi: Tensor,
    levels: Tensor,
    x0: Tensor,
    steps: int,
) -> Tensor:
    """Solve ``cdf(x) = levels`` by safeguarded Newton from ``x0``, inside ``[lo, hi]``.

    ``fn(x)`` returns an increasing function ``g(x)`` with the same root, for example
    ``cdf(x) - levels`` or ``log cdf(x) - log levels``, and its slope, or a close
    approximation of it: a step only needs it to point the right way, and the bracket
    catches a poor one. The steps are those of :func:`newton_bisect`, run without gradient;
    :func:`implicit_gradient` then attaches the gradient of the root from ``cdf`` itself, as
    :func:`bisect` does. The quantiles of the gamma and beta families (design 0009, D1).
    Unrolled into ONNX-safe operations.
    """
    with torch.no_grad():
        x = newton_bisect(fn, lo, hi, x0, steps)
    return implicit_gradient(x, cdf, levels)


def halley_bisect(
    fn: Callable[[Tensor], tuple[Tensor, Tensor, Tensor]],
    lo: Tensor,
    hi: Tensor,
    x0: Tensor,
    steps: int,
) -> Tensor:
    """Solve ``g(x) = 0`` for an increasing ``g`` with a root in ``[lo, hi]``, by Halley.

    ``fn(x)`` returns ``g(x)``, its slope and its second derivative. Each step shrinks the
    bracket by the sign of ``g`` and takes Halley's step ``(g / g') / (1 - g g'' / (2 g'^2))``
    when it stays inside, the midpoint otherwise, so it converges cubically near the root
    and never leaves the bracket. The denominator is kept in ``[1/2, 2]``: far from the
    root, where the curvature term is unreliable, the step stays within a factor two of
    Newton's. A step beyond an end of the bracket that no evaluation has replaced goes to
    that end, so a root at the end, such as a quantile below the smallest float, is reached
    in one step rather than by halving. The beta quantiles (design 0009, D8). No gradient.
    Unrolled into ONNX-safe operations.
    """
    x = torch.minimum(torch.maximum(x0, lo), hi)
    lo0, hi0 = lo, hi
    for _ in range(steps):
        g, slope, curvature = fn(x)
        up = g < 0
        lo = torch.where(up, x, lo)
        hi = torch.where(up, hi, x)
        newton = g / slope
        halley = x - newton / (1 - newton * curvature / (2 * slope)).clamp(0.5, 2.0)
        # Closed bounds: at the root the step lands on the bound it just set.
        inside = (halley >= lo) & (halley <= hi)
        # An end equal to its start value has not been replaced, unless x sits on it.
        to_lo = (halley < lo) & (lo == lo0) & (x != lo0)
        to_hi = (halley > hi) & (hi == hi0) & (x != hi0)
        x = torch.where(inside, halley, (lo + hi) / 2)
        x = torch.where(to_lo, lo0, torch.where(to_hi, hi0, x))
    return x.detach()


def halley_root(
    fn: Callable[[Tensor], tuple[Tensor, Tensor, Tensor]],
    cdf: Callable[[Tensor], Tensor],
    lo: Tensor,
    hi: Tensor,
    levels: Tensor,
    x0: Tensor,
    steps: int,
) -> Tensor:
    """Solve ``cdf(x) = levels`` by safeguarded Halley from ``x0``, inside ``[lo, hi]``.

    As :func:`newton_root`, with the steps of :func:`halley_bisect`: ``fn(x)`` also returns
    the second derivative of ``g``. :func:`implicit_gradient` attaches the gradient of the
    root from ``cdf`` itself. Unrolled into ONNX-safe operations.
    """
    with torch.no_grad():
        x = halley_bisect(fn, lo, hi, x0, steps)
    return implicit_gradient(x, cdf, levels)


def normal_quantiles(levels: list[float], like: Tensor) -> Tensor:
    """Return the standard normal quantiles of Python ``levels``, computed in Python.

    For the starts of root finders at served levels: ``ndtri`` of a constant tensor costs
    AOTInductor about a minute and 3 GB of compilation per level (design 0009, D2).
    """
    z = [statistics.NormalDist().inv_cdf(q) for q in levels]
    return torch.tensor(z, dtype=like.dtype, device=like.device)


def open_uniform(
    shape: tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device,
    generator: torch.Generator | None,
) -> Tensor:
    """Draw U(0, 1) kept inside the open interval, so logs of u and 1 - u stay finite."""
    u = torch.rand(shape, dtype=dtype, device=device, generator=generator)
    info = torch.finfo(dtype)
    return u.clamp(min=info.tiny, max=1 - info.eps)


def clamp_finite(x: Tensor) -> Tensor:
    """Round infinite samples to the largest finite value of the dtype (NaN stays NaN)."""
    if not x.is_floating_point():
        return x
    info = torch.finfo(x.dtype)
    return x.clamp(-info.max, info.max)


def clamp_positive(x: Tensor) -> Tensor:
    """Keep samples of a positive support in ``[tiny, max]``: 0 and infinity round inside."""
    info = torch.finfo(x.dtype)
    return x.clamp(info.tiny, info.max)


def clamp_open_unit(x: Tensor) -> Tensor:
    """Keep samples of ``(0, 1)`` in ``[tiny, 1 - eps / 2]``, the floats nearest 0 and 1."""
    info = torch.finfo(x.dtype)
    return x.clamp(info.tiny, 1 - info.eps / 2)


# ---------------------------------------------------------------------- normal distribution

# Cephes ndtr.c rational approximations of erfc(x) = exp(-x^2) P(x) / Q(x): one for
# 1 <= x < 8, one for x >= 8 (relative error near 1e-16 in float64). Highest degree first;
# Q and S have an implicit leading coefficient 1.
_ERFC_P = (
    2.46196981473530512524e-10,
    5.64189564831068821977e-1,
    7.46321056442269912687e0,
    4.86371970985681366614e1,
    1.96520832956077098242e2,
    5.26445194995477358631e2,
    9.34528527171957607540e2,
    1.02755188689515710272e3,
    5.57535335369399327526e2,
)
_ERFC_Q = (
    1.32281951154744992508e1,
    8.67072140885989742329e1,
    3.54937778887819891062e2,
    9.75708501743205489753e2,
    1.82390916687909736289e3,
    2.24633760818710981792e3,
    1.65666309194161350182e3,
    5.57535340817727675546e2,
)
_ERFC_R = (
    5.64189583547755073984e-1,
    1.27536670759978104416e0,
    5.01905042251180477414e0,
    6.16021097993053585195e0,
    7.40974269950448939160e0,
    2.97886665372100240670e0,
)
_ERFC_S = (
    2.26052863220117276590e0,
    9.39603524938001434673e0,
    1.20489539808096656605e1,
    1.70814450747565897222e1,
    9.60896809063285878198e0,
    3.36907645100081516050e0,
)


# Numerical Recipes "erfcc", erfc(x) = t exp(-x^2 + poly(t)) with t = 1 / (1 + x/2): fractional
# error below 1.2e-7 and few, small coefficients, so it is the more accurate one in float32.
_ERFCC = (
    -1.26551223,
    1.00002368,
    0.37409196,
    0.09678418,
    -0.18628806,
    0.27886807,
    -1.13520398,
    1.48851587,
    -0.82215223,
    0.17087277,
)


def _poly(x: Tensor, coeffs: tuple[float, ...], monic: bool = False) -> Tensor:
    out = torch.ones_like(x) if monic else torch.full_like(x, coeffs[0])
    for c in coeffs if monic else coeffs[1:]:
        out = out * x + c
    return out


def _ndtr_lower(z: Tensor) -> Tensor:
    """Return ``Phi(z)`` for ``z <= -1.5`` with relative accuracy, from ONNX-safe ops.

    float64 uses the Cephes rational approximations (relative error 2e-15), float32 the
    Numerical Recipes one (1.2e-7), whose few small coefficients round less in float32.
    """
    a = (-z).clamp(min=1.5, max=40.0)  # Phi(-40) underflows float64; keeps -inf finite
    x = a / SQRT_2
    if z.dtype == torch.float64:  # a Python choice on the dtype, not on tensor values
        near = _poly(x, _ERFC_P) / _poly(x, _ERFC_Q, monic=True)
        far = _poly(x, _ERFC_R) / _poly(x, _ERFC_S, monic=True)
        ratio = torch.where(x < 8, near, far)
    else:
        t = 1 / (1 + 0.5 * x)
        poly = torch.full_like(x, _ERFCC[-1])
        for c in reversed(_ERFCC[:-1]):
            poly = c + t * poly
        ratio = t * torch.exp(poly)
    # exp(-a^2 / 2) as exp(-s^2 / 2) exp(-(a - s)(a + s) / 2) with s = a rounded to 1/16: s^2 is
    # exact, so neither the rounding of a^2 nor that of a / sqrt(2) is amplified by a^2.
    s = torch.floor(a * 16) / 16
    return 0.5 * torch.exp(-0.5 * s * s) * torch.exp(-0.5 * (a - s) * (a + s)) * ratio


def ndtr(z: Tensor) -> Tensor:
    """Return the standard normal cdf, with relative accuracy in the lower tail.

    Below ``z = -1.5`` it uses an ``erfc`` approximation (relative error 2e-15 in float64
    and 6e-7 in float32), so ``ndtr(-10)`` is ``7.6e-24`` rather than 0 in float32; above,
    ``erf``.
    """
    return torch.where(z < -1.5, _ndtr_lower(z), normal_cdf(z))


def _log_ndtr_lower(z: Tensor) -> Tensor:
    """Return ``log Phi(z)`` for ``z <= -1.5``: the log of :func:`_ndtr_lower`'s factors.

    No factor is formed as a number, so the result never underflows, however far in the tail.
    """
    a = (-z).clamp(min=1.5, max=1e18)  # 1e18 keeps a * a finite in float32
    s = torch.floor(a * 16) / 16
    return -0.5 * s * s - 0.5 * (a - s) * (a + s) + _log_mills_lower(z) - LOG_SQRT_2PI


def _log_mills_lower(z: Tensor) -> Tensor:
    """Return ``log(Phi(z) / pdf(z))`` for ``z <= -1.5``, from the ``erfc`` approximation.

    The ratio is about ``1 / |z|`` far in the tail; taking it from the approximation's
    rational factor avoids subtracting ``log pdf(z)`` from ``log Phi(z)``, two numbers of
    about ``z**2 / 2`` whose float32 difference has no correct digit at ``z = -3e4``.
    """
    a = (-z).clamp(min=1.5, max=1e18)  # the clamp of _log_ndtr_lower
    x = a / SQRT_2
    if z.dtype == torch.float64:  # a Python choice on the dtype, not on tensor values
        near = _poly(x, _ERFC_P) / _poly(x, _ERFC_Q, monic=True)
        far = _poly(x, _ERFC_R) / _poly(x, _ERFC_S, monic=True)
        log_ratio = torch.log(torch.where(x < 8, near, far))
    else:
        t = 1 / (1 + 0.5 * x)
        poly = torch.full_like(x, _ERFCC[-1])
        for c in reversed(_ERFCC[:-1]):
            poly = c + t * poly
        log_ratio = torch.log(t) + poly
    return LOG_HALF + log_ratio + LOG_SQRT_2PI


def log_ndtr_safe(z: Tensor) -> Tensor:
    """Return ``log Phi(z)`` from ONNX-safe operations (serving path).

    Below ``z = -1.5``, the log of the ``erfc`` approximation of :func:`ndtr`, which never
    underflows (``log Phi(-1e4) = -5e7``); above, ``log1p(-Phi(-z))`` with an accurate
    ``Phi(-z)``, which keeps the relative accuracy of the tiny values near 0. Relative error
    below 2e-15 in float64 and 1.5e-6 in float32, the largest near ``z = 1.4``.
    :func:`log_ndtr` is the training-path version, with torch's function and float32
    gradients to 1e-5.
    """
    lower = z < -1.5
    zl = torch.where(lower, z, torch.full_like(z, -1.5))
    zu = torch.where(lower, torch.zeros_like(z), z)
    tail = torch.where(zu > 1.5, _ndtr_lower(-zu.clamp(min=1.5)), 1 - normal_cdf(zu))
    return torch.where(lower, _log_ndtr_lower(zl), log1p(-tail))


# Acklam's rational approximation of the normal quantile (relative error 1.15e-9).
_ACKLAM_A = (
    -3.969683028665376e01,
    2.209460984245205e02,
    -2.759285104469687e02,
    1.383577518672690e02,
    -3.066479806614716e01,
    2.506628277459239e00,
)
_ACKLAM_B = (
    -5.447609879822406e01,
    1.615858368580409e02,
    -1.556989798598866e02,
    6.680131188771972e01,
    -1.328068155288572e01,
)
_ACKLAM_C = (
    -7.784894002430293e-03,
    -3.223964580411365e-01,
    -2.400758277161838e00,
    -2.549732539343734e00,
    4.374664141464968e00,
    2.938163982698783e00,
)
_ACKLAM_D = (
    7.784695709041462e-03,
    3.224671290700398e-01,
    2.445134137142996e00,
    3.754408661907416e00,
)
NDTRI_NEWTON_STEPS = 2
NDTRI_LOG_NEWTON_STEPS = 3
_LOG_ACKLAM_SPLIT = math.log(0.02425)


def ndtri(p: Tensor, p_upper: Tensor) -> Tensor:
    """Return the standard normal quantile of ``p``, given ``p`` and ``1 - p`` separately.

    Works on the smaller of the two tail probabilities, mirrored for the upper half, so the
    upper tail keeps its accuracy when the caller passes ``1 - p`` exactly. Acklam's
    rational approximation (relative error 1.15e-9) is refined by two Newton steps on
    ``log ndtr(z) = log t``, which reach the accuracy of :func:`ndtr`: an absolute error of
    3e-14 in float64 and 2e-6 in float32. Every operation is ONNX-safe and the cost is two
    ``ndtr`` evaluations, one per Newton step.
    """
    lower = p <= p_upper
    info = torch.finfo(p.dtype)
    t = torch.where(lower, p, p_upper).clamp(min=info.tiny * info.eps, max=0.5)
    # Lower tail (t < 0.02425) and central region.
    qt = torch.sqrt(-2 * torch.log(t))
    tail = _poly(qt, _ACKLAM_C) / _poly(qt, _ACKLAM_D + (1.0,))
    qc = t - 0.5
    r = qc * qc
    central = _poly(r, _ACKLAM_A) * qc / _poly(r, _ACKLAM_B + (1.0,))
    z = torch.where(t < 0.02425, tail, central)
    log_t = torch.log(t)
    for _ in range(NDTRI_NEWTON_STEPS):
        # d log Phi / dz = pdf / Phi = exp(log pdf - log Phi), stable in the far tail.
        log_cdf = torch.log(ndtr(z))
        log_pdf = -0.5 * z * z - LOG_SQRT_2PI
        z = z - (log_cdf - log_t) * torch.exp(log_cdf - log_pdf)
    return torch.where(lower, z, -z)


def ndtri_log(log_p: Tensor, log_p_upper: Tensor) -> Tensor:
    """Return the standard normal quantile of ``p`` from ``log p`` and ``log(1 - p)``.

    As :func:`ndtri`, but for probabilities that underflow: a truncated normal far in the
    tail asks for ``Phi^{-1}(1e-60)``, which float32 cannot hold. Acklam's tail formula
    needs only ``log t`` of the smaller tail ``t``; three Newton steps on
    ``log_ndtr_safe(z) = log t`` refine it to the accuracy of the log cdf: 1e-15 in
    float64 and 2e-6 in float32, relative to ``max(1, |z|)``. Every operation is ONNX-safe.
    """
    lower = log_p <= log_p_upper
    log_t = torch.where(lower, log_p, log_p_upper).clamp(max=LOG_HALF)
    qt = torch.sqrt(-2 * log_t)
    # Beyond qt = 1e7 (log t below -5e13) the degree-5 polynomial overflows float32; there
    # -qt is the quantile to a relative 1e-13, and the Newton steps refine it.
    far = qt > 1e7
    qs = torch.where(far, torch.ones_like(qt), qt)
    tail = torch.where(far, -qt, _poly(qs, _ACKLAM_C) / _poly(qs, _ACKLAM_D + (1.0,)))
    t = torch.exp(log_t)  # used only where t > 0.02425, which never underflows
    qc = t - 0.5
    r = qc * qc
    central = _poly(r, _ACKLAM_A) * qc / _poly(r, _ACKLAM_B + (1.0,))
    z = torch.where(log_t < _LOG_ACKLAM_SPLIT, tail, central)
    for _ in range(NDTRI_LOG_NEWTON_STEPS):
        # d log Phi / dz = pdf / Phi; in the tail its log is minus the log Mills ratio,
        # taken directly so that two numbers of about z**2 / 2 are never subtracted.
        log_cdf = log_ndtr_safe(z)
        zt = torch.where(z < -1.5, z, torch.full_like(z, -1.5))
        log_ratio = torch.where(
            z < -1.5, _log_mills_lower(zt), log_cdf + 0.5 * z * z + LOG_SQRT_2PI
        )
        z = z - (log_cdf - log_t) * torch.exp(log_ratio)
    return torch.where(lower, z, -z)


# ---------------------------------------------------------------------- gamma function

_LANCZOS_G = 7.0
_LANCZOS = (
    0.99999999999980993,
    676.5203681218851,
    -1259.1392167224028,
    771.32342877765313,
    -176.61502916214059,
    12.507343278686905,
    -0.13857109526572012,
    9.9843695780195716e-6,
    1.5056327351493116e-7,
)


def _lanczos(x: Tensor) -> Tensor:
    x = x - 1.0
    s = torch.full_like(x, _LANCZOS[0])
    for i in range(1, len(_LANCZOS)):
        s = s + _LANCZOS[i] / (x + i)
    t = x + _LANCZOS_G + 0.5
    return LOG_SQRT_2PI + (x + 0.5) * torch.log(t) - t + torch.log(s)


def lgamma(x: Tensor) -> Tensor:
    """Return ``log Gamma(x)`` for ``x > 0`` (Lanczos, g = 7, n = 9).

    Error below ``2.4e-6 * max(1, |log Gamma(x)|)`` in float32, so absolute near the zeros
    at ``x = 1`` and ``x = 2``, and ``1e-14 * max(1, |log Gamma(x)|)`` in float64.
    """
    return torch.where(x >= 0.5, _lanczos(x.clamp(min=0.5)), _lanczos(x + 1) - torch.log(x))


def _stirling_rem_lanczos(a: Tensor) -> Tensor:
    """Return the Stirling remainder from :func:`lgamma` below 10 and its series above.

    In float32 the terms of the Lanczos sum cancel: absolute error 4.2e-6 on ``[1, 10)``.
    The series of the incomplete gamma and beta functions use this form, since they are
    no more accurate than that and their graphs would grow (design 0024, Q4). In float64
    the error stays below 1e-12.
    """
    # Not clamp: its gradient is 0 at the bound itself, here at a = 10 exactly.
    large = a >= 10.0
    switch = torch.full_like(a, 10.0)
    big = torch.where(large, a, switch)
    inv = 1 / big
    inv2 = inv * inv
    series = inv * (1 / 12 - inv2 * (1 / 360 - inv2 * (1 / 1260 - inv2 / 1680)))
    small = torch.where(large, switch, a)
    direct = lgamma(small) - ((small - 0.5) * torch.log(small) - small + LOG_SQRT_2PI)
    return torch.where(large, series, direct)


# Shifts of the float32 Stirling remainder below 10, and the terms of the series of
# atanh(t) / t - 1 = sum_n t^(2n) / (2n + 1), t <= 1/3: the next term is below 2e-11.
_STIRLING_SHIFTS = 5
_ATANH_TERMS = 9


def _stirling_step(c: Tensor) -> Tensor:
    """Return ``r(c) - r(c + 1) = (c + 1/2) log1p(1/c) - 1`` for the remainder ``r``.

    From ``c = 1`` as ``atanh(t)/t - 1`` with ``t = 1/(2c + 1)``, a series of positive
    terms; below, where it converges slowly, directly (no cancellation there).
    """
    t = 1 / (2 * c + 1)
    t2 = t * t
    series = torch.zeros_like(t)
    for n in range(_ATANH_TERMS, 0, -1):
        series = t2 * (1 / (2 * n + 1) + series)
    direct = (c + 0.5) * torch.log1p(1 / c) - 1
    return torch.where(c < 1, direct, series)


def stirling_rem(a: Tensor) -> Tensor:
    """Return ``lgamma(a) - ((a - 1/2) log a - a + log(2 pi) / 2)``, the Stirling remainder.

    From 10, its asymptotic series. Below 10 in float32, five upward shifts
    ``r(a) = r(a + 1) + atanh(t)/t - 1``, ``t = 1/(2a + 1)``, then the series at
    ``a + 5``: absolute error 1.4e-8 on ``[1, 10)`` and 7.5e-7 below 1, where the Lanczos
    form loses 4.2e-6 and 1.1e-6 (design 0024, Q4). Float64 uses the Lanczos form, whose
    error stays below 1e-12. The series of the incomplete gamma and beta functions, and the
    quantiles built on them, call :func:`_stirling_rem_lanczos` instead.
    """
    if a.dtype == torch.float64:
        return _stirling_rem_lanczos(a)
    # Not clamp: its gradient is 0 at the bound itself, here at a = 10 exactly.
    large = a >= 10.0
    switch = torch.full_like(a, 10.0)
    big = torch.where(large, a, switch)
    small = torch.where(large, switch, a)
    shifted = small + _STIRLING_SHIFTS
    both = torch.stack([big, shifted])
    inv = 1 / both
    inv2 = inv * inv
    series = inv * (1 / 12 - inv2 * (1 / 360 - inv2 * (1 / 1260 - inv2 * (1 / 1680 - inv2 / 1188))))
    out = series[1]
    for j in range(_STIRLING_SHIFTS):
        out = out + _stirling_step(small + j)
    return torch.where(large, series[0], out)


# True while implicit_gradient takes its forward-mode slope (see no_grad_below_normal).
_SLOPE_PASS: contextvars.ContextVar[bool] = contextvars.ContextVar("slope_pass", default=False)


def no_grad_below_normal(x: Tensor) -> Tensor:
    """Return ``x``, without its gradient where it lies below the smallest normal number.

    There ``1 / x``, the derivative of ``log x``, overflows, and ``inf * 0`` would make
    every gradient nan. The functions of a quantile that underflowed (a beta or gamma
    head of shape near 0, a level near 0) then keep the gradient in their other
    arguments; the value is unchanged. A term of a series below it passes no gradient
    either: it is at most the smallest normal number relative to the first term, 1.
    Without gradients (serving, export) it returns ``x`` and adds nothing to the graph;
    the forward-mode slope of :func:`implicit_gradient`, taken under ``no_grad``, needs
    it as well.
    """
    if not (torch.is_grad_enabled() or _SLOPE_PASS.get()):
        return x
    return torch.where(x < torch.finfo(x.dtype).tiny, x.detach(), x)


def phi_ratio(num: Tensor, den: Tensor) -> Tensor:
    """Return ``r - 1 - log r`` with ``r = num / den``, without cancellation near ``r = 1``.

    The series in ``u = r - 1`` near 1 and ``u - log1p(u)`` elsewhere keep the relative
    accuracy of ``u``; ``u`` itself is formed from the rounded ratio, so its relative error,
    and that of the result, is about ``eps / |u|`` where ``num`` and ``den`` are close.
    """
    r = num / den
    u = r - 1
    # The safe argument is chosen with where, not clamp: a clamp passes no gradient at its
    # bound, which gave d/dnum = +1/den instead of -1/den at r = 0.5 exactly.
    centred = u - torch.log1p(torch.where(r < 0.5, torch.zeros_like(u), u))
    direct = u - (torch.log(num) - torch.log(den))
    # Near r = 1, u - log1p(u) cancels; the series u^2/2 - u^3/3 + ... keeps relative accuracy.
    us = u.clamp(-0.01, 0.01)
    poly = torch.zeros_like(us)
    for m in range(8, -1, -1):  # u^2 * sum_m (-1)^m u^m / (m + 2)
        poly = (-1) ** m / (m + 2) + us * poly
    series = us * us * poly
    out = torch.where(r < 0.5, direct, centred)
    return torch.where(u.abs() < 0.01, series, out)


EULER_GAMMA = 0.5772156649015329


def expm1_minus(x: Tensor) -> Tensor:
    """Return ``exp(x) - 1 - x >= 0`` without cancellation near 0 (training path).

    Below ``|x| = 0.1`` this uses the Taylor series to ``x**7`` (relative error below 3e-10).
    """
    small = x.abs() < 0.1
    t = torch.where(small, x, torch.zeros_like(x))
    series = 0.5 * t * t * (1 + t / 3 * (1 + t / 4 * (1 + t / 5 * (1 + t / 6 * (1 + t / 7)))))
    big = torch.where(small, torch.ones_like(x), x)
    return torch.where(small, series, torch.expm1(big) - big)


# The switch in t = log x. A dyadic number, so float32 and float64 switch at the same t.
EIN_LOG_SWITCH = 1.375
EIN_TERMS = 30
EIN_CF_STEPS = 20
# (-1)^(k + 1) / (k k!), the coefficients of Ein(x) = sum_k x^k (-1)^(k + 1) / (k k!).
_EIN_SERIES = tuple((-1) ** (k + 1) / (k * math.factorial(k)) for k in range(1, EIN_TERMS + 1))


def ein_exp(t: Tensor) -> Tensor:
    """Return ``Ein(exp(t))``, the entire exponential integral of ``exp(t)`` (training path).

    ``Ein(x) = int_0^x (1 - exp(-u)) / u du = E1(x) + log x + gamma`` is the regular part
    of the exponential integral ``E1``. Up to ``x = exp(1.375) = 3.96`` this sums its power
    series (30 terms, whose largest is 4.0 against a sum of 2.0, so less than a digit is
    lost); above, it is ``t + gamma + E1(x)`` with ``E1`` from 20 steps of its continued
    fraction, which takes ``t`` rather than ``log(exp(t))``, so the result is exact where
    ``exp(t)`` overflows. Relative error 1e-15 (float64) and 3e-7 (float32), 1e-6 for the
    derivative ``1 - exp(-x)`` in ``t``. The core of the Gumbel CRPS (design 0011).
    """
    # Not clamp for the switch: its gradient is 0 at the bound itself.
    low = t <= EIN_LOG_SWITCH
    switch = torch.full_like(t, EIN_LOG_SWITCH)
    xs = torch.exp(torch.where(low, t, switch))
    series = torch.zeros_like(xs)
    for c in reversed(_EIN_SERIES):
        series = (series + c) * xs
    # exp(-x) underflows long before x = exp(80), so the cap changes no value.
    xb = torch.exp(torch.where(low, switch, t).clamp(max=80.0))
    f = xb + (2 * EIN_CF_STEPS + 1)
    for k in range(EIN_CF_STEPS, 0, -1):
        f = xb + (2 * k - 1) - k * k / f
    upper = t + EULER_GAMMA + torch.exp(-xb) / f
    return torch.where(low, series, upper)


# -B_2n / (2n), n = 1..6: digamma(x) ~ log x - 1/(2x) + sum_n c_n x^(-2n). The next
# term, -1/(12 x^14), is below 1e-15 from x = 10.
_DIGAMMA_SERIES = (-1 / 12, 1 / 120, -1 / 252, 1 / 240, -1 / 132, 691 / 32760)
DIGAMMA_SHIFT = 10


def digamma(x: Tensor) -> Tensor:
    """Return ``digamma(x)`` for ``x > 0`` from ONNX-safe operations (serving path).

    From ``x = 10``, the asymptotic series ``log x - 1/(2x) - sum_n B_2n / (2n x^2n)`` to
    ``n = 6``; below, the recurrence ``digamma(x) = digamma(x + 10) - sum_j 1/(x + j)``,
    ``j = 0, ..., 9``. Error below 2e-15 (float64) and 8e-7 (float32) times
    ``max(1, |digamma(x)|)`` (design 0027). ONNX has no digamma.
    """
    large = x >= DIGAMMA_SHIFT
    xs = torch.where(large, x, x + DIGAMMA_SHIFT)
    inv2 = 1 / (xs * xs)
    series = torch.zeros_like(xs)
    for c in reversed(_DIGAMMA_SERIES):
        series = (series + c) * inv2
    asymptotic = torch.log(xs) - 0.5 / xs + series
    shift = torch.zeros_like(x)
    for j in range(DIGAMMA_SHIFT):
        shift = shift + 1 / (x + j)
    return torch.where(large, asymptotic, asymptotic - shift)


def _stirling_step_derivative(c: Tensor) -> Tensor:
    """Return the derivative of :func:`_stirling_step`, ``log1p(1/c) - (c + 1/2)/(c (c + 1))``.

    From ``c = 1`` as ``-sum_n 4n t^(2n+1) / (2n + 1)`` with ``t = 1/(2c + 1)``, terms of
    one sign; below, directly.
    """
    t = 1 / (2 * c + 1)
    t2 = t * t
    series = torch.zeros_like(t)
    for n in range(_ATANH_TERMS, 0, -1):
        series = t2 * (4 * n / (2 * n + 1) + series)
    direct = torch.log1p(1 / c) - (c + 0.5) / (c * (c + 1))
    return torch.where(c < 1, direct, -t * series)


def stirling_rem_derivative_safe(a: Tensor) -> Tensor:
    """Return ``digamma(a) - log(a) + 1/(2a)``, the derivative of :func:`stirling_rem`.

    ONNX-safe (serving path), unlike :func:`_stirling_rem_derivative`. From 10, the
    asymptotic series. Below 10 in float32, the derivative of the five shifts of
    :func:`stirling_rem` and the series at ``a + 5``, so that no ``digamma`` of the size
    of ``log a`` cancels: absolute error 2e-8 from ``a = 1``, 4e-7 relative to
    ``max(1, |result|)`` below; in float64, :func:`digamma`, 3e-14. The served entropy of
    the gamma head uses it (design 0027).
    """
    large = a >= 10.0  # not clamp, as in stirling_rem
    switch = torch.full_like(a, 10.0)
    big = torch.where(large, a, switch)
    small = torch.where(large, switch, a)

    def series(x: Tensor) -> Tensor:
        inv2 = 1 / (x * x)
        return -inv2 * (
            1 / 12 - inv2 * (1 / 120 - inv2 * (1 / 252 - inv2 * (1 / 240 - inv2 / 132)))
        )

    if a.dtype == torch.float64:  # a Python choice on the dtype, not on tensor values
        direct = digamma(small) - torch.log(small) + 0.5 / small
    else:
        direct = series(small + _STIRLING_SHIFTS)
        for j in range(_STIRLING_SHIFTS):
            direct = direct + _stirling_step_derivative(small + j)
    return torch.where(large, series(big), direct)


def _stirling_rem_derivative(a: Tensor) -> Tensor:
    """Return the derivative of :func:`stirling_rem`, ``digamma(a) - log(a) + 1/(2a)``."""
    large = a >= 10.0  # not clamp, as in stirling_rem
    switch = torch.full_like(a, 10.0)
    big = torch.where(large, a, switch)
    inv2 = 1 / (big * big)
    series = -inv2 * (1 / 12 - inv2 * (1 / 120 - inv2 * (1 / 252 - inv2 / 240)))
    small = torch.where(large, switch, a)
    direct = torch.digamma(small) - torch.log(small) + 0.5 / small
    return torch.where(large, series, direct)


def lgamma_bregman(b: Tensor, a: Tensor) -> Tensor:
    """Return ``lgamma(b) - lgamma(a) - digamma(a) (b - a) >= 0``, centred (training path).

    The Bregman divergence of ``lgamma``, the core of the Gamma, Beta and Dirichlet KL
    divergences. Written with Stirling's formula as
    ``b phi(a / b) + phi(b / a) / 2 + rem(b) - rem(a) - (b - a) rem'(a)``, with
    ``phi(r) = r - 1 - log r``, so that the large ``lgamma`` terms never cancel.
    """
    return (
        b * phi_ratio(a, b)
        + 0.5 * phi_ratio(b, a)
        + (stirling_rem(b) - stirling_rem(a) - (b - a) * _stirling_rem_derivative(a))
    )


def log_sum_exp_series_blocks(
    like: Tensor, log_step: Callable[[Tensor], Tensor], terms: int, block: int
) -> tuple[Tensor, Tensor]:
    """Return ``log(1 + sum_n exp(L_n))`` and the last ``L_n``, ``L_n = sum_{j <= n} s_j``.

    :func:`log_sum_exp_series` of ``cumsum(s)``, in blocks of ``block`` terms:
    ``log_step(n)`` returns the increments ``s_n`` at the float indices ``n`` of one block,
    of shape ``like.shape + (len(n),)``. Each block adds the last partial sum of the
    previous one and rescales a running log-sum-exp, so only temporaries of ``block``
    terms exist, however long the series. The same terms in the same
    order: results differ from the full cumulative sum by a rounding at most.
    """
    carry = torch.zeros_like(like)
    run_max = torch.zeros_like(like)  # the "1 +" of the series: exp(0)
    run_sum = torch.ones_like(like)
    for start in range(0, terms, block):
        stop = min(start + block, terms)
        n = torch.arange(start, stop, dtype=like.dtype, device=like.device)
        partial = carry[..., None] + torch.cumsum(log_step(n), -1)
        new_max = torch.maximum(run_max, partial.max(-1).values)
        rescaled = run_sum * torch.exp(run_max - new_max)
        run_sum = rescaled + torch.exp(partial - new_max[..., None]).sum(-1)
        run_max = new_max
        carry = partial[..., -1]
    return run_max + torch.log(run_sum), carry


def log_sum_exp_series(log_terms: Tensor) -> Tensor:
    """Return ``log(1 + sum(exp(log_terms), -1))``, stable when the terms grow before they decay."""
    m = log_terms.max(-1).values.clamp(min=0.0)
    return m + torch.log(torch.exp(-m) + torch.exp(log_terms - m[..., None]).sum(-1))


def _cbrt1p_minus_1(u: Tensor) -> Tensor:
    """Return ``(1 + u)**(1/3) - 1`` with relative accuracy near 0, in exported graphs too.

    ``torch.log1p`` and ``torch.expm1`` export as ``log(1 + u)`` and ``exp(v) - 1``, which
    round ``1 + u`` first: Wilson-Hilferty then drifts by 8e-5 at ``a = 1e6`` in ONNX.
    """
    return expm1(log1p(u) / 3)


def wilson_hilferty(a: Tensor, x: Tensor) -> Tensor:
    """Return the Wilson-Hilferty approximation of ``gammainc(a, x)``; error about 0.006 / a."""
    u = (x - a) / a
    z = (_cbrt1p_minus_1(u.clamp(min=-1.0)) + 1 / (9 * a)) * 3 * torch.sqrt(a)
    return normal_cdf(z)


# Temme's uniform expansion of Q(a, x) (design 0021): C_k(eta) for k < TEMME_TERMS.
# Taylor coefficients in eta, used where |eta| <= TEMME_ETA_SPLIT; derived with sympy
# from the recurrence C_k = C'_{k-1} / eta + (-1)^k gamma_k / (lambda - 1).
_TEMME_TAYLOR: tuple[tuple[float, ...], ...] = (
    (
        -0.3333333333333333,
        0.08333333333333333,
        -0.014814814814814815,
        0.0011574074074074073,
        0.0003527336860670194,
        -0.0001787551440329218,
        3.919263178522438e-05,
        -2.185448510679992e-06,
        -1.85406221071516e-06,
        8.296711340953087e-07,
        -1.7665952736826078e-07,
        6.707853543401498e-09,
        1.0261809784240309e-08,
        -4.382036018453353e-09,
        9.14769958223679e-10,
        -2.5514193994946248e-11,
        -5.830772132550426e-11,
        2.4361948020667415e-11,
        -5.0276692801141755e-12,
        1.1004392031956135e-13,
    ),
    (
        -0.001851851851851852,
        -0.003472222222222222,
        0.0026455026455026454,
        -0.0009902263374485596,
        0.00020576131687242798,
        -4.018775720164609e-07,
        -1.8098550334489977e-05,
        7.64916091608111e-06,
        -1.6120900894563446e-06,
        4.647127802807434e-09,
        1.378633446915721e-07,
        -5.752545603517705e-08,
        1.1951628599778148e-08,
        -1.7543241719747647e-11,
        -1.0091543710600413e-09,
        4.162792991842583e-10,
        -8.56390702649298e-11,
        6.067215101604758e-14,
        7.1624989648114856e-12,
        -2.933186643771437e-12,
    ),
    (
        0.004133597883597883,
        -0.0026813271604938273,
        0.0007716049382716049,
        2.0093878600823047e-06,
        -0.0001073665322636516,
        5.2923448829120125e-05,
        -1.2760635188618728e-05,
        3.423578734096138e-08,
        1.3721957309062934e-06,
        -6.298992138380055e-07,
        1.4280614206064242e-07,
        -2.0477098421990866e-10,
        -1.409252991086752e-08,
        6.228974084922022e-09,
        -1.3670488396617114e-09,
        9.428356159014678e-13,
        1.2872252400089318e-10,
        -5.5645956134363323e-11,
        1.197593554636698e-11,
        -4.1689782251838634e-15,
    ),
    (
        0.0006494341563786008,
        0.00022947209362139917,
        -0.0004691894943952557,
        0.00026772063206283885,
        -7.561801671883977e-05,
        -2.396505113867297e-07,
        1.1082654115347302e-05,
        -5.6749528269915965e-06,
        1.4230900732435883e-06,
        -2.7861080291528143e-11,
        -1.6958404091930278e-07,
        8.099464905388083e-08,
        -1.9111168485973655e-08,
        2.3928620439808118e-12,
        2.0620131815488797e-09,
        -9.460496661855133e-10,
        2.1541049775774907e-10,
        -1.388823336813903e-14,
        -2.1894761681963938e-11,
        9.790998951171684e-12,
    ),
    (
        -0.0008618882909167117,
        0.0007840392217200666,
        -0.0002990724803031902,
        -1.4638452578843418e-06,
        6.641498215465122e-05,
        -3.968365047179435e-05,
        1.1375726970678419e-05,
        2.507497226237533e-10,
        -1.6954149536558305e-06,
        8.907507532205309e-07,
        -2.292934834000805e-07,
        2.956794137544049e-11,
        2.8865829742708783e-08,
        -1.4189739437803219e-08,
        3.4463580499464896e-09,
        -2.3024517174528067e-13,
        -3.9409233028046403e-10,
        1.86023389685045e-10,
        -4.356323005056618e-11,
        1.278600101629623e-15,
    ),
    (
        -0.00033679855336635813,
        -6.972813758365857e-05,
        0.0002772753244959392,
        -0.00019932570516188847,
        6.797780477937208e-05,
        1.419062920643967e-07,
        -1.3594048189768693e-05,
        8.018470256334202e-06,
        -2.291481176508095e-06,
        -3.252473551298454e-10,
        3.4652846491085265e-07,
        -1.8447187191171344e-07,
        4.8240967037894184e-08,
        -1.7989466721743514e-14,
        -6.306194500013523e-09,
        3.162417628774568e-09,
        -7.840924253697429e-10,
        5.192679165254041e-15,
        9.358944242306784e-11,
        -4.513426216163278e-11,
    ),
)
# Above it, C_k = TEMME_ETA[k] / eta^(2k + 1) + sum_j TEMME_INV_L[k][j - 1] / (lambda - 1)^j.
_TEMME_ETA = (-1.0, 1.0, -3.0, 15.0, -105.0, 945.0)
_TEMME_INV_L: tuple[tuple[float, ...], ...] = (
    (1.0,),
    (-0.08333333333333333, -1.0, -1.0),
    (0.003472222222222222, 0.08333333333333333, 2.0833333333333335, 5.0, 3.0),
    (
        0.0026813271604938273,
        -0.003472222222222222,
        -0.1701388888888889,
        -6.416666666666667,
        -26.25,
        -35.0,
        -15.0,
    ),
    (
        -0.00022947209362139917,
        -0.0026813271604938273,
        0.004263117283950618,
        0.5173611111111112,
        26.177083333333332,
        156.91666666666666,
        341.25,
        315.0,
        105.0,
    ),
    (
        -0.0007840392217200666,
        0.00022947209362139917,
        0.005592126414609054,
        -0.0074266975308641976,
        -2.0822337962962965,
        -132.95486111111111,
        -1072.3854166666667,
        -3330.25,
        -4908.75,
        -3465.0,
        -945.0,
    ),
)
TEMME_ETA_SPLIT = 0.5


# Terms of Temme's expansion by dtype: (k terms, Taylor terms in eta). The next term is
# below 3e-11 (float32) and 1e-16 (float64) at a = 300, and the Taylor tail at
# |eta| = 1/2 below 5e-10 and 1e-17 (design 0021).
TEMME_TERMS = {torch.float32: (3, 10), torch.float64: (6, 20)}


def _powers(v: Tensor, first: int, count: int, stride: int = 1) -> Tensor:
    """Return ``v ** (first + stride * i)`` for ``i < count`` in a trailing dim, by products."""
    step = v if stride == 1 else v**stride
    out = [torch.ones_like(v) if first == 0 else v if first == 1 else v**first]
    for _ in range(count - 1):
        out.append(out[-1] * step)
    return torch.stack(out, -1)


class _TemmeAt:
    """Temme's uniform expansion of ``Q(a, x)`` for ``a >= 300``, with ``a`` fixed.

    ``Q = Phi(-eta sqrt(a)) + R`` and ``P = Phi(eta sqrt(a)) - R``, with
    ``R = exp(-a eta^2 / 2) / sqrt(2 pi a) sum_k C_k(eta) / a^k``,
    ``eta^2 / 2 = lambda - 1 - log(lambda)``, ``lambda = x / a`` and the sign of
    ``lambda - 1`` (Temme, 1979; DLMF 8.12). ``TEMME_TERMS`` terms (3 in float32, 6 in
    float64) leave less than the dtype's rounding from ``a = 300``. ``C_k`` is a Taylor
    series in ``eta`` for ``|eta| <= TEMME_ETA_SPLIT`` and its closed form in ``1 / eta``
    and ``1 / (lambda - 1)`` above; each sum is one ``matmul`` of the powers with a table
    of coefficients, so the graph stays small where ``a`` changes at every call. The terms
    that depend only on ``a`` are computed once, outside the root finders.
    """

    def __init__(self, a: Tensor) -> None:
        dtype, device = a.dtype, a.device
        k_terms, n_terms = TEMME_TERMS.get(dtype, TEMME_TERMS[torch.float64])
        self.k_terms, self.n_terms = k_terms, n_terms
        rows = _TEMME_INV_L[:k_terms]
        self.width = len(rows[-1])

        def table(values: list[list[float]]) -> Tensor:
            return torch.tensor(values, dtype=dtype, device=device).T

        self.taylor = table([list(row[:n_terms]) for row in _TEMME_TAYLOR[:k_terms]])
        self.inv_l = table([list(row) + [0.0] * (self.width - len(row)) for row in rows])
        self.eta_coef = torch.tensor(_TEMME_ETA[:k_terms], dtype=dtype, device=device)
        self.a, self.sqrt_a = a, torch.sqrt(a)
        self.a_powers = _powers(1 / a, 0, k_terms)
        self.log_norm = -0.5 * torch.log(2 * math.pi * a)

    def parts(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Return ``eta sqrt(a)``, the sum ``S`` and ``log`` of the prefactor of ``R``."""
        a = self.a
        x = x.clamp(min=torch.finfo(x.dtype).tiny)
        lm1 = (x - a) / a  # x - a is exact where x is near a
        series = lm1.clamp(-0.01, 0.01)
        poly = torch.zeros_like(series)
        for m in range(8, -1, -1):  # lm1 - log1p(lm1) = lm1^2 sum_m (-1)^m lm1^m / (m + 2)
            poly = (-1) ** m / (m + 2) + series * poly
        # Each branch sees only arguments where it is smooth, so that the gradient that
        # torch.where sends through the branch it does not select stays finite (0, not
        # 0 * inf): near x = a, eta = lm1 sqrt(2 poly) has no square root of 0.
        close = lm1.abs() < 0.01
        lm1_far = torch.where(close, torch.ones_like(lm1), lm1)
        x_far = torch.where(close, 2 * a, x)
        low = x_far < a / 2
        log_ratio = torch.log(torch.where(low, x_far, a)) - torch.log(a)
        log1p_far = log1p(torch.where(low, torch.zeros_like(lm1), lm1_far))
        phi_far = torch.where(low, lm1_far - log_ratio, lm1_far - log1p_far)
        eta_far = torch.sqrt(2 * phi_far) * torch.where(lm1_far < 0, -1.0, 1.0)
        phi = torch.where(close, series * series * poly, phi_far)
        eta = torch.where(close, series * torch.sqrt(2 * poly), eta_far)
        near = eta.abs() <= TEMME_ETA_SPLIT
        c_near = _powers(torch.where(near, eta, torch.zeros_like(eta)), 0, self.n_terms)
        inv_e = 1 / torch.where(near, torch.ones_like(eta), eta)
        inv_l = 1 / torch.where(near, torch.ones_like(lm1), lm1)
        c_far = _powers(inv_l, 1, self.width) @ self.inv_l
        c_far = c_far + _powers(inv_e, 1, self.k_terms, 2) * self.eta_coef
        c = torch.where(near[..., None], c_near @ self.taylor, c_far)
        s = (c * self.a_powers).sum(-1)
        return eta * self.sqrt_a, s, -a * phi + self.log_norm

    def lower(self, x: Tensor) -> Tensor:
        """Return ``P(a, x)``, with an absolute error."""
        z, s, log_pref = self.parts(x)
        return normal_cdf(z) - s * torch.exp(log_pref)

    def log_pair(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """Return ``log P`` and ``log Q``, each relative to its normal tail (design 0021).

        Each is the log of the normal tail plus a ``log1p`` of the correction relative to
        it, so both keep their relative accuracy far below the underflow of ``P`` or ``Q``.
        """
        z, s, log_pref = self.parts(x)
        log_tail_q, log_tail_p = log_ndtr_safe(-z), log_ndtr_safe(z)
        # R / Phi(-z) = s / (sqrt(a) M(z)), M the Mills ratio Phi(-z) / pdf(z), since
        # z^2 / 2 = a eta^2 / 2. Where Phi(-z) is the small tail (z > 1.5), log M comes from
        # _log_mills_lower: log_pref - log_tail_q would subtract two numbers of about
        # a eta^2 / 2, whose float32 difference has no correct digit for x >> a.
        half_log_a = 0.5 * torch.log(self.a)
        tail_q, tail_p = z > 1.5, z < -1.5
        z_q = torch.where(tail_q, z, torch.full_like(z, 1.5))
        z_p = torch.where(tail_p, z, torch.full_like(z, -1.5))
        ratio_q = torch.where(
            tail_q,
            -half_log_a - _log_mills_lower(-z_q),
            torch.where(tail_q, torch.zeros_like(z), log_pref - log_tail_q),
        )
        ratio_p = torch.where(
            tail_p,
            -half_log_a - _log_mills_lower(z_p),
            torch.where(tail_p, torch.zeros_like(z), log_pref - log_tail_p),
        )
        log_q = log_tail_q + log1p(s * torch.exp(ratio_q))
        log_p = log_tail_p + log1p(-s * torch.exp(ratio_p))
        return log_p, log_q


GAMMAINC_TERMS = 256
GAMMAINC_SWITCH = 300.0
# Terms per block of the series (design 0009, D5). The 255 terms of gammainc fit in one
# block: two blocks of 128 make the count heads, which evaluate gammainc many times per
# quantile, up to 1.8 times slower at small batches than 0.6.0 (appendix B).
GAMMAINC_BLOCK = 256


# Series terms below the split x <= a + sqrt(a) + 1 for a < 300, by dtype (design 0021):
# there the terms fall under the dtype's rounding within 113 (float32) and 174 (float64)
# terms; above the split, Legendre's continued fraction takes over.
GAMMAINC_SPLIT_TERMS = {torch.float32: 120, torch.float64: 180}


def _gammainc_log_sum(
    a: Tensor, x: Tensor, terms: int = GAMMAINC_TERMS - 1
) -> tuple[Tensor, Tensor]:
    """Return the log of ``sum_n x^n / ((a + 1) ... (a + n))`` and of its last term."""

    def log_step(n: Tensor) -> Tensor:
        # A ratio below the smallest normal number passes no gradient: see the helper.
        return torch.log(no_grad_below_normal(x[..., None] / (a[..., None] + 1 + n)))

    return log_sum_exp_series_blocks(x, log_step, terms, GAMMAINC_BLOCK)


def _split_terms(dtype: torch.dtype) -> int:
    return GAMMAINC_SPLIT_TERMS.get(dtype, GAMMAINC_SPLIT_TERMS[torch.float64])


def _log_gammaincc_cf(ac: Tensor, xc: Tensor, log_norm_q: Tensor) -> Tensor:
    """Return ``log Q(a, x)`` from Legendre's continued fraction, for ``x > a + 1``.

    ``log_norm_q`` is ``log(a)/2 - log(2 pi)/2 - r(a)``, hoisted by the caller.
    ``GAMMAINCC_CF_STEPS`` steps of the modified Lentz method.
    """
    tiny = torch.finfo(ac.dtype).tiny * 1e10
    b = xc + 1 - ac
    c = torch.full_like(b, 1 / tiny)
    d = 1 / b
    h = d
    for i in range(1, GAMMAINCC_CF_STEPS.get(ac.dtype, 16) + 1):
        an = -i * (i - ac)
        b = b + 2
        d = an * d + b
        d = torch.where(d.abs() < tiny, torch.full_like(d, tiny), d)
        c = b + an / c
        c = torch.where(c.abs() < tiny, torch.full_like(c, tiny), c)
        d = 1 / d
        h = h * d * c
    return -ac * phi_ratio(xc, ac) + log_norm_q + torch.log(h)


def gammainc_at(a: Tensor) -> Callable[[Tensor], Tensor]:
    """Return ``x -> gammainc(a, x)`` with every term that depends only on ``a`` computed once.

    Root finders call the result once per step, so hoisting the Stirling remainder, the
    normalisation and the coefficients of Temme's expansion keeps exported graphs small.
    """
    ac = a.clamp(max=GAMMAINC_SWITCH)
    log_norm = -0.5 * torch.log(2 * math.pi * ac) - _stirling_rem_lanczos(ac)
    use_series = a < GAMMAINC_SWITCH
    temme = _TemmeAt(a.clamp(min=GAMMAINC_SWITCH))

    def evaluate(x: Tensor) -> Tensor:
        # P(a, 0) = 0, selected at the end: a stand-in keeps log 0 out of the gradient.
        at_zero = x <= 0
        x = no_grad_below_normal(torch.where(at_zero, torch.ones_like(x), x))
        log_pref = -ac * phi_ratio(x, ac) + log_norm
        log_sum, last = _gammainc_log_sum(ac, x)
        # The terms left out: geometric from the ratio r of the next one, an upper bound
        # since the ratios fall. Where they still grow the peak lies beyond: the result is 1.
        r = x / (ac + GAMMAINC_TERMS)
        growing = r >= 1
        rc = torch.where(growing, torch.full_like(r, 0.5), r)
        log_tail = last + torch.log(no_grad_below_normal(rc)) - log1p(-rc)
        # Where the terms grow the result is 1, and the tail would overflow exp.
        log_tail = torch.where(growing, torch.full_like(r, -math.inf), log_tail)
        log_sum = log_sum + log1p(torch.exp(log_tail - log_sum))
        series = torch.exp((log_pref + log_sum).clamp(max=0.0))  # at most 1, as in betainc
        series = torch.where(growing, torch.ones_like(series), series)
        # Below a = 300 the expansion runs at x = a, where it is smooth (see _TemmeAt.parts).
        large = temme.lower(torch.where(use_series, temme.a, x))
        return torch.where(at_zero, torch.zeros_like(x), torch.where(use_series, series, large))

    return evaluate


def gammainc(a: Tensor, x: Tensor) -> Tensor:
    """Return the regularised lower incomplete gamma function ``P(a, x)``, ONNX-safe.

    For ``a < 300``: centred prefactor ``-a phi(x/a) - log(2 pi a)/2 - r(a)`` times the power
    series ``sum_n x^n / ((a + 1) ... (a + n))``, 256 terms with one ``log`` per term ratio,
    summed in log space (:func:`log_sum_exp_series_blocks`), plus the terms left out as a
    geometric series in the ratio of the next one, which bounds them since the ratios
    fall. Where the terms still grow at the end, the peak lies beyond the series, far above
    the mean, and the result is 1. From ``a = 300``, Temme's uniform expansion
    (:class:`_TemmeAt`, design 0021). Absolute error in float64 below 1e-10 for
    ``a < 300`` and 2e-15 from ``a = 300``; in float32 below 3.1e-5, reached far in the
    upper tail, where the prefactor and the log of the sum cancel in the exponent.
    """
    a, x = torch.broadcast_tensors(a, x)  # type: ignore[no-untyped-call]
    return gammainc_at(a)(x)


# Steps of Legendre's continued fraction in log_gammainc_pair, by dtype. Just above the
# split it converges slowest, in about sqrt(a) steps: 16 hold float32 to 6e-6 up to a = 299,
# float64 needs 48 (16 left 3e-6 there; design 0009, F1).
GAMMAINCC_CF_STEPS = {torch.float32: 16, torch.float64: 48}


def log_gammainc_pair(a: Tensor, x: Tensor) -> tuple[Tensor, Tensor]:
    """Return ``log P(a, x)`` and ``log Q(a, x)``, each with relative accuracy in its tail.

    :func:`gammainc` has an absolute error, so ``1 - P`` loses the upper tail. Here, for
    ``a < 300``: where ``x <= a + sqrt(a) + 1``, ``log P`` is the log of the series of
    :func:`gammainc` (never exponentiated) and ``log Q = log1p(-P)``; above, where the
    continued fraction converges in a few steps, ``log Q`` is
    the centred prefactor ``-a phi(x/a) + log(a)/2 - log(2 pi)/2 - r(a)`` plus the log of
    Legendre's continued fraction, ``GAMMAINCC_CF_STEPS`` steps of the modified Lentz
    method, and ``log P = log1p(-Q)``. From ``a = 300``, Temme's uniform expansion
    (:class:`_TemmeAt`, design 0021). Error of either log below 5e-5 in float32 and 1e-11
    in float64 for ``a`` from 0.05 to 299 and ``x`` a normal float (design 0004, P2;
    design 0009, F1): the sum of 120 (float32) or 180 (float64) log terms keeps ``log P``
    to about 1e-12, and
    ``1 - P`` near the split multiplies that by ``P / Q``. From ``a = 300``, 3e-5 in
    float32 and 5e-14 in float64, relative to ``max(1, |log|)``. ONNX-safe.
    """
    a, x = torch.broadcast_tensors(a, x)  # type: ignore[no-untyped-call]
    ac = a.clamp(max=GAMMAINC_SWITCH)
    split = ac + torch.sqrt(ac) + 1
    lower = x <= split
    # Series, used below the split; above, it gets the harmless x = split.
    xs = torch.where(lower, x, split).clamp(min=torch.finfo(x.dtype).tiny)
    rem = _stirling_rem_lanczos(ac)
    log_norm = -0.5 * torch.log(2 * math.pi * ac) - rem
    terms = _split_terms(x.dtype)
    log_p_series = -ac * phi_ratio(xs, ac) + log_norm + _gammainc_log_sum(ac, xs, terms)[0]
    # Continued fraction, used where x > a + 1.
    xc = torch.where(lower, split, x)
    log_q_cf = _log_gammaincc_cf(ac, xc, 0.5 * torch.log(ac) - LOG_SQRT_2PI - rem)
    # Small a below the split: Q is small already near x = 1, where 1 - P loses it.
    small = lower & (ac < 0.5)
    # Elsewhere the branch gets a = x = 1/2, so that its overflow cannot reach a gradient.
    half = torch.full_like(xs, 0.5)
    log_q_small = _log_gammaincc_small_a(torch.where(small, ac, half), torch.where(small, xs, half))
    # The series keeps log P accurate where P is small; only log Q needs the other form.
    log_q_lower = torch.where(small, log_q_small, log1mexp(log_p_series))
    log_p = torch.where(lower, log_p_series, log1mexp(log_q_cf))
    log_q = torch.where(lower, log_q_lower, log_q_cf)
    big = a >= GAMMAINC_SWITCH
    # From a = 300, Temme's expansion; elsewhere it gets a = 300, so it stays finite.
    a_big = a.clamp(min=GAMMAINC_SWITCH)
    # Below a = 300 the expansion runs at x = a, where it is smooth (see _TemmeAt.parts).
    big_log_p, big_log_q = _TemmeAt(a_big).log_pair(torch.where(big, x, a_big))
    return torch.where(big, big_log_p, log_p), torch.where(big, big_log_q, log_q)


GAMMAINCC_SMALL_TERMS = 30


@functools.cache
def _lgamma1p_series() -> tuple[float, ...]:
    """Coefficients of ``lgamma(1 + a) = -gamma a + sum_k (-1)^k zeta(k) a^k / k``."""
    return tuple((-1) ** k * _zeta(k) / k for k in range(2, 42))


def _log_gammaincc_small_a(a: Tensor, x: Tensor) -> Tensor:
    """Return ``log Q(a, x)`` for ``a <= 1/2`` and ``x <= 2.3``, with relative accuracy.

    ``Q = -expm1(a log x - lgamma(1 + a)) - x^a a T / Gamma(1 + a)`` with
    ``T = sum_{n>=1} (-x)^n / (n! (a + n))``: both terms are of order ``a``, so ``Q`` keeps
    its digits where ``1 - P`` would be 0 (``a = 1e-6``). ``lgamma(1 + a)`` comes from its
    zeta series (40 terms, 1e-12 at a = 1/2), where Lanczos is only accurate absolutely.
    """
    poly = torch.zeros_like(a)
    for c in reversed(_lgamma1p_series()):
        poly = c + a * poly
    lg1p = a * (-EULER_GAMMA + a * poly)
    term = torch.ones_like(x)
    t_sum = torch.zeros_like(x)
    for n in range(1, GAMMAINCC_SMALL_TERMS + 1):
        term = term * (-x / n)
        t_sum = t_sum + term / (a + n)
    e = a * torch.log(x) - lg1p
    q = -expm1(e) - torch.exp(e) * a * t_sum
    return torch.log(q.clamp(min=torch.finfo(x.dtype).tiny))


def log1mexp(x: Tensor) -> Tensor:
    """Return ``log(1 - exp(x))`` for ``x <= 0`` (Maechler's split at ``-log 2``)."""
    xc = x.clamp(max=0.0)
    near = xc > -math.log(2.0)
    a = torch.log(-expm1(torch.where(near, xc, torch.full_like(xc, -1.0))))
    b = log1p(-torch.exp(torch.where(near, torch.full_like(xc, -1.0), xc)))
    return torch.where(near, a, b)


# ---------------------------------------------------------------------- beta function

BETAINC_TERMS = 512
# The smallest block that keeps one beta quantile at N = 1 within 1.5 times the latency of
# 0.6.0 in eager mode and .pt2 (design 0009, D5, appendix B). Smaller blocks need less
# memory and more operations. The series of log_betainc_lower and of _betainc_float.
BETAINC_BLOCK = 128
BETAINC_SWITCH = 1000.0
# betainc, per dtype (design 0039): the steps of the continued fraction (a power of 2, for
# the pairwise product), the switch to Paulson's approximation in h = ab/(a + b), and the
# terms of the series where min(a, b) < 1. Other dtypes take the float64 values.
BETAINC_CF_STEPS = {torch.float32: 64, torch.float64: 256}
BETAINC_SWITCHES = {torch.float32: 1000.0, torch.float64: 30000.0}
BETAINC_SERIES_TERMS = {torch.float32: 64, torch.float64: 128}
# TOMS 708's bgrat where b < 1 <= a (design 0040), per dtype: the least a and its terms;
# its Q(b, z) from a series below z = 2 and from Legendre's continued fraction above
# (steps a power of 2, for the pairwise product).
BETAINC_BGRAT_MIN = {torch.float32: 3.0, torch.float64: 8.0}
BETAINC_BGRAT_TERMS = {torch.float32: 4, torch.float64: 8}
BETAINC_BGRAT_Q_SWITCH = 2.0
BETAINC_BGRAT_Q_TERMS = {torch.float32: 12, torch.float64: 20}
BETAINC_BGRAT_Q_STEPS = {torch.float32: 8, torch.float64: 64}
# Terms of the series of lgamma(2 + b) in its lgamma(1 + b), b <= 1 (design 0042).
BETAINC_BGRAT_LGAMMA_TERMS = {torch.float32: 24, torch.float64: 48}


def log_beta_prefactor(
    a: Tensor, b: Tensor, x: Tensor, y: Tensor, rem: Callable[[Tensor], Tensor] = stirling_rem
) -> Tensor:
    """Return ``log(x^a y^b / B(a, b))`` for ``x + y = 1``, centred: no large terms cancel.

    ``rem`` is the Stirling remainder; the series of the incomplete beta function pass
    :func:`_stirling_rem_lanczos`.
    """
    s = a + b
    return (
        -(a * phi_ratio(x, a / s) + b * phi_ratio(y, b / s))
        + 0.5 * (torch.log(a) + torch.log(b) - torch.log(s))  # a * b overflows float32
        - LOG_SQRT_2PI
        - (rem(a) + rem(b) - rem(s))
    )


def _bfrac_coefficients(a: Tensor, b: Tensor, steps: int) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Return the parts of TOMS 708's continued fraction ``bfrac`` that depend on ``a, b``.

    For ``n = 1, ..., steps`` the fraction has the partial numerators ``alpha_n = k_n x^2``
    and denominators ``beta_n = n + l_n x + e_n (1 + lam + n (1 + y))``,
    ``lam = a - (a + b) x``, with ``p = 1 + (n - 1)/a``, ``s = a + 1 + 2(n - 1)``,
    ``t = n/a``: ``k_n = p (p + b/a) (a/s)^2 n (b - n)``, ``l_n = n (b - n)/s`` and
    ``e_n = (1 + t)/(1 + 1/a + 2t)``. Returns ``k``, ``l`` and ``e`` of shape
    ``a.shape + (steps,)`` and ``c1 = 1 + 1/a``.
    """
    n = torch.arange(1, steps + 1, dtype=a.dtype, device=a.device)
    aa, bb = a[..., None], b[..., None]
    p = 1 + (n - 1) / aa
    s = aa + 1 + 2 * (n - 1)
    t = n / aa
    c1 = 1 + 1 / aa
    w = n * (bb - n)
    return p * (p + bb / aa) * (aa / s) ** 2 * w, w / s, (1 + t) / (c1 + 2 * t), c1[..., 0]


def _continuant_product(beta: Tensor, alpha: Tensor) -> tuple[Tensor, Tensor]:
    """Return the first row of ``M_N ... M_1``, ``M_n = [[beta_n, alpha_n], [1, 0]]``.

    The matrices of the recurrences of a continued fraction's numerators and denominators,
    one per step along the last axis, whose length is a power of 2. The product is reduced
    pairwise, in ``log2 N`` levels of the same operations, so that a graph grows with
    ``log N``; each level divides the entries of each product by the largest, a factor
    that cancels in every ratio of entries, so it is detached. Returns the row up to that
    common factor.
    """
    m00, m01 = beta, alpha
    m10, m11 = torch.ones_like(beta), torch.zeros_like(beta)
    while m00.shape[-1] > 1:
        # Later steps multiply from the left.
        e00, e01, e10, e11 = (v[..., 0::2] for v in (m00, m01, m10, m11))
        l00, l01, l10, l11 = (v[..., 1::2] for v in (m00, m01, m10, m11))
        q00 = l00 * e00 + l01 * e10
        q01 = l00 * e01 + l01 * e11
        q10 = l10 * e00 + l11 * e10
        q11 = l10 * e01 + l11 * e11
        scale = torch.maximum(
            torch.maximum(q00.abs(), q01.abs()), torch.maximum(q10.abs(), q11.abs())
        ).detach()
        m00, m01, m10, m11 = q00 / scale, q01 / scale, q10 / scale, q11 / scale
    return m00[..., 0], m01[..., 0]


def _bfrac_value(
    k: Tensor, l_: Tensor, e: Tensor, c1: Tensor, x: Tensor, y: Tensor, lam: Tensor
) -> Tensor:
    """Return the continued fraction of :func:`_bfrac_coefficients` at ``x``, ``lam >= 0``.

    The convergents of ``M_n = [[beta_n, alpha_n], [1, 0]]`` are ``P = M_N ... M_1``
    applied to ``(1, 0)`` (numerators) and ``(c / c1, 1)`` (denominators), ``c = 1 + lam``,
    so the fraction is ``P00 / (P00 c / c1 + P01)``, the product from
    :func:`_continuant_product`.
    """
    n = torch.arange(1, k.shape[-1] + 1, dtype=x.dtype, device=x.device)
    xx, yy, cc = x[..., None], y[..., None], (1 + lam)[..., None]
    m00 = n + l_ * xx + e * (cc + n * (1 + yy))
    m01 = k * (xx * xx)
    p00, p01 = _continuant_product(m00, m01)
    return p00 / (p00 * (1 + lam) / c1 + p01)


def _stirling_series(a: Tensor) -> Tensor:
    """Return the Stirling remainder from seven terms of its asymptotic series, ``a >= 3``.

    Absolute error 8e-10 at ``a = 3`` and below 1e-16 from ``a = 8`` (against mpmath):
    cheaper than
    :func:`stirling_rem` where ``a`` is known to be large (``bgrat``, design 0040).
    """
    inv = 1 / a
    inv2 = inv * inv
    poly = 1 / 156 - inv2 * 3617 / 122400
    for c in (691 / 360360, 1 / 1188, 1 / 1680, 1 / 1260, 1 / 360):
        poly = c - inv2 * poly
    return inv * (1 / 12 - inv2 * poly)


def _bgrat_coefficients(b: Tensor, terms: int) -> list[Tensor]:
    """Return ``d_1, ..., d_terms`` of TOMS 708's ``bgrat`` for the small shape ``b``.

    ``d_n = (b - 1) c_n + (1/n) sum_{i < n} (i b - n) c_i d_{n - i}``,
    ``c_n = 1 / (2n + 1)!``: the coefficients of the expansion in ``(log x)^2 / 4``.
    """
    c = [1.0 / math.factorial(2 * n + 1) for n in range(terms + 1)]
    d: list[Tensor] = []
    for n in range(1, terms + 1):
        s = torch.zeros_like(b)
        for i in range(1, n):
            s = s + (i * b - n) * c[i] * d[n - i - 1]
        d.append((b - 1) * c[n] + s / n)
    return d


@functools.cache
def _lgamma2p_series() -> tuple[float, ...]:
    """Coefficients of ``lgamma(2 + b) = (1 - gamma) b + sum_k (-1)^k (zeta(k) - 1) b^k / k``.

    ``k = 2, ..., 49``; ``zeta(k) - 1`` summed from 2, without the rounding of ``zeta(k)``.
    """
    m = 64
    fm = float(m)
    out = []
    for k in range(2, 50):
        head = sum(float(j) ** -k for j in range(2, m))
        tail = fm ** (1 - k) / (k - 1) + 0.5 * fm**-k + k / 12 * fm ** (-k - 1)
        tail -= k * (k + 1) * (k + 2) / 720 * fm ** (-k - 3)
        out.append((-1) ** k * (head + tail) / k)
    return tuple(out)


def _lgamma1p(b: Tensor) -> Tensor:
    """Return ``lgamma(1 + b)`` for ``0 < b <= 1``, relative near ``b = 0`` (design 0042).

    ``lgamma(2 + b) - log1p(b)``, the first from its series in ``zeta(k) - 1``, whose terms
    fall as ``2^-k`` up to ``b = 1``: 24 terms in float32, 48 in float64 (3e-15 there).
    They are summed along one axis, so that the graph does not grow with them, and the
    powers are ``exp(k log b)``, several times faster than ``pow`` in eager mode.
    """
    terms = BETAINC_BGRAT_LGAMMA_TERMS.get(b.dtype, 48)
    k = torch.arange(2, terms + 2, dtype=b.dtype, device=b.device)
    c = torch.tensor(_lgamma2p_series()[:terms], dtype=b.dtype, device=b.device)
    powers = torch.exp(torch.log(b)[..., None] * k)
    return (1 - EULER_GAMMA) * b + (powers * c).sum(-1) - log1p(b)


def _log_gammaincc_below_one(b: Tensor, z: Tensor, lgamma1p_b: Tensor, lgamma_b: Tensor) -> Tensor:
    """Return ``log Q(b, z)`` for ``0 < b < 1``, with relative accuracy (design 0040).

    Below ``z = 2``: ``Q = -expm1(e) - e^e b T``, ``e = b log z - lgamma(1 + b)``,
    ``T = sum_{n >= 1} (-z)^n / (n! (b + n))``, both terms of order ``b`` where ``Q`` is
    (as :func:`_log_gammaincc_small_a`). From ``z = 2``: Legendre's continued fraction,
    ``Gamma(b, z) = z^b e^-z / (b_0 + a_1 / (b_1 + ...))``, ``b_n = z + 2n + 1 - b``,
    ``a_n = -n (n - b)``, its convergents by :func:`_continuant_product`.
    ``lgamma1p_b`` and ``lgamma_b`` are hoisted by the caller.
    """
    dtype = z.dtype
    above = z >= BETAINC_BGRAT_Q_SWITCH
    zt = torch.where(above, torch.ones_like(z), z)
    # The terms along one axis, so that the graph does not grow with them; z^n as
    # exp(n log z), several times faster than pow in eager mode.
    terms = BETAINC_BGRAT_Q_TERMS.get(dtype, 20)
    n = torch.arange(1, terms + 1, dtype=dtype, device=z.device)
    c = torch.tensor(
        [(-1) ** i / math.factorial(i) for i in range(1, terms + 1)], dtype=dtype, device=z.device
    )
    log_zt = torch.log(zt)
    t_sum = (torch.exp(log_zt[..., None] * n) * c / (b[..., None] + n)).sum(-1)
    e = b * log_zt - lgamma1p_b
    q = -expm1(e) - torch.exp(e) * b * t_sum
    log_q_series = torch.log(q.clamp(min=torch.finfo(dtype).tiny))
    zc = torch.where(above, z, torch.full_like(z, BETAINC_BGRAT_Q_SWITCH))
    k = torch.arange(1, BETAINC_BGRAT_Q_STEPS.get(dtype, 64) + 1, dtype=dtype, device=z.device)
    bb = b[..., None]
    p00, p01 = _continuant_product(zc[..., None] + 2 * k + 1 - bb, -k * (k - bb))
    frac = (zc + 1 - b) + p01 / p00
    log_q_cf = -zc + b * torch.log(zc) - lgamma_b - torch.log(frac)
    return torch.where(above, log_q_cf, log_q_series)


def _bgrat_log(
    a: Tensor,
    b: Tensor,
    log_m: Tensor,
    lgamma1p_b: Tensor,
    lgamma_b: Tensor,
    d: list[Tensor],
    y: Tensor,
) -> Tensor:
    """Return ``log I_x(a, b)`` by TOMS 708's ``bgrat``, ``a`` large, ``b < 1``, ``y = 1 - x``.

    With ``nu = a + (b - 1)/2`` and ``z = -nu log x``, the expansion of DiDonato and Morris
    in the limit where ``nu (-log x)`` follows a gamma distribution:
    ``I_x(a, b) = M (Q(b, z) + r sum_n d_n J_n)``, ``M = Gamma(a + b) / (Gamma(a) nu^b)``
    (``exp(log_m)``), ``r = z^b e^-z / Gamma(b)``, ``J_n`` by its recurrence in
    ``(log x)^2 / 4`` and ``1 / (4 nu^2)``. ``Q`` keeps its relative accuracy in its upper
    tail (:func:`_log_gammaincc_below_one`), so does the result, in ``log``.
    """
    nu = a + (b - 1) / 2
    log_x = log1p(-y)
    z = -nu * log_x
    log_q = _log_gammaincc_below_one(b, z, lgamma1p_b, lgamma_b)
    ratio = torch.exp(-z + b * torch.log(z) - lgamma_b - log_q)  # r / Q
    t = log_x * log_x / 4
    v = 1 / (4 * nu * nu)
    k = torch.ones_like(z)  # J_n r / Q
    power = torch.ones_like(z)
    total = torch.ones_like(z)
    for n, dn in enumerate(d, start=1):
        k = ((b + 2 * n - 2) * (b + 2 * n - 1) * k + (z + b + 2 * n - 1) * ratio * power) * v
        power = power * t
        total = total + dn * k
    return log_m + log_q + torch.log(total)


def betainc_at(
    a: Tensor,
    b: Tensor,
    series_only: bool = False,
    *,
    a_at_least_one: bool = False,
    b_at_least_one: bool = False,
) -> Callable[[Tensor, Tensor], Tensor]:
    """Return ``(x, y) -> betainc(a, b, x, y)`` with the terms of ``a`` and ``b`` computed once.

    The prefactor's terms, the coefficients of the continued fraction in both orientations
    (the side depends on ``x``) and the shapes of the series are prepared, so a root finder
    evaluates only the terms that depend on ``x``. ``series_only`` is for callers whose
    ``min(a, b)`` is below 1 by construction and who never need a small ``I`` beyond
    ``x = 1/2`` (the Student's t, ``b = 1/2``, whose far tails come from
    :func:`log_betainc_lower`): only the series is built, without ``bgrat``, which would
    otherwise replace it beyond 1/2 for a large ``a``.

    ``b_at_least_one`` and ``a_at_least_one`` are for callers whose shapes are at least 1
    by construction (design 0042): ``bgrat``, which applies only where ``b < 1``, is not
    built for ``b_at_least_one``, nor the series for both. The result is the same where
    the shapes hold; elsewhere it comes from the methods that are built.
    """
    steps = BETAINC_CF_STEPS.get(a.dtype, 256)
    switch = BETAINC_SWITCHES.get(a.dtype, 30000.0)
    terms = BETAINC_SERIES_TERMS.get(a.dtype, 128)
    ab = a + b
    use_series = series_only or not (a_at_least_one and b_at_least_one)
    use_bgrat = not series_only and not b_at_least_one
    if series_only:
        small = torch.ones_like(a, dtype=torch.bool)
    elif use_series:
        small = torch.minimum(a, b) < 1
    else:
        small = torch.zeros_like(a, dtype=torch.bool)
    big = (a * b / ab > switch) & ~small
    mid = ~small & ~big
    one = torch.ones_like(a)
    # The prefactor x^a y^b / B(a, b) of the series and of the continued fraction, the same
    # with (a, x) and (b, y) exchanged: computed once. Stand-in shapes where Paulson applies.
    pa, pb = torch.where(big, one, a), torch.where(big, one, b)
    ps = pa + pb
    rem = _stirling_rem_lanczos(pa) + _stirling_rem_lanczos(pb) - _stirling_rem_lanczos(ps)
    half_log = 0.5 * (torch.log(pa) + torch.log(pb) - torch.log(ps)) - LOG_SQRT_2PI - rem
    two = torch.full_like(a, 2.0)
    ca, cb = torch.where(mid, a, two), torch.where(mid, b, two)  # continued fraction
    cab = ca + cb
    if not series_only:
        cf_ab, cf_ba = _bfrac_coefficients(ca, cb, steps), _bfrac_coefficients(cb, ca, steps)
    if use_series:
        sa, sb = torch.where(small, a, one), torch.where(small, b, one)  # series
        ss = sa + sb
    if use_bgrat:
        # bgrat where a >= BETAINC_BGRAT_MIN > 1 > b: stand-in shapes elsewhere.
        grat = (b < 1) & (a >= BETAINC_BGRAT_MIN.get(a.dtype, 8.0))
        ga = torch.where(grat, a, torch.full_like(a, 10.0))
        gb = torch.where(grat, b, torch.full_like(a, 0.5))
        g_nu = ga + (gb - 1) / 2
        g_log_m = (
            (ga - 0.5) * log1p(gb / ga)
            - gb
            + gb * log1p((gb + 1) / (2 * g_nu))
            + (_stirling_series(ga + gb) - _stirling_series(ga))
        )
        g_lgamma1p = _lgamma1p(gb)
        g_lgamma = g_lgamma1p - torch.log(gb)
        g_d = _bgrat_coefficients(gb, BETAINC_BGRAT_TERMS.get(a.dtype, 8))
    c1, c2 = 1 / (9 * a), 1 / (9 * b)  # Paulson
    log_ba = torch.log(b) - torch.log(a)

    def _series(x: Tensor, y: Tensor, log_pref: Tensor) -> Tensor:
        """Return the series 2F1(a + b, 1; a + 1; x), after the symmetry at x > 1/2."""
        swap = x > 0.5
        qa = torch.where(swap, sb, sa)
        qx = torch.where(swap, y, x)

        def log_step(n: Tensor) -> Tensor:
            ratio = qx[..., None] * ((ss[..., None] + n) / (qa[..., None] + 1 + n))
            return torch.log(no_grad_below_normal(ratio))

        log_sum, last = log_sum_exp_series_blocks(qx, log_step, terms - 1, terms)
        # The terms left out, as a geometric series in the ratio r of the next one: the
        # ratios change slowly that far out. Where the terms still grow (r >= 1) the peak
        # lies beyond the series and the result is 1.
        nxt = float(terms - 1)
        r = qx * ((ss + nxt) / (qa + 1 + nxt))
        growing = r >= 1
        rc = torch.where(growing, torch.full_like(r, 0.5), r)
        log_tail = last + torch.log(no_grad_below_normal(rc)) - log1p(-rc)
        # Where the terms grow the result is 1, and the tail would overflow exp.
        log_tail = torch.where(growing, torch.full_like(r, -math.inf), log_tail)
        log_sum = log_sum + log1p(torch.exp(log_tail - log_sum))
        # The exponent clamped, not the result: exp may overflow where the clamp would
        # then pass 0 * inf to the gradient.
        vs = torch.exp((log_pref - torch.log(qa) + log_sum).clamp(max=0.0))
        vs = torch.where(growing, torch.ones_like(vs), vs)
        return torch.where(swap, 1 - vs, vs)

    def evaluate(x: Tensor, y: Tensor) -> Tensor:
        # I_0 = 0 and I_1 = 1, selected at the end: stand-ins keep log 0 out of the
        # gradient, and below the smallest normal number x and y pass none.
        at_zero, at_one = x <= 0, y <= 0
        ends = at_zero | at_one
        half = torch.full_like(x, 0.5)
        x = no_grad_below_normal(torch.where(ends, half, x))
        y = no_grad_below_normal(torch.where(ends, half, y))
        log_pref = -(pa * phi_ratio(x, pa / ps) + pb * phi_ratio(y, pb / ps)) + half_log
        if series_only:
            series = _series(x, y, log_pref)
            return torch.where(at_zero, torch.zeros_like(series), torch.where(at_one, 1.0, series))

        # Where a is large and b below 1, I_x(a, b) beyond x = 1/2 from bgrat, with its
        # relative accuracy, not as 1 - I_y(b, a) from the series. Where b is the large
        # shape, the series keeps the relative accuracy of I below 1/2, and beyond it I
        # is near 1.
        if use_bgrat:
            use = grat & (y < 0.5)
            yg = torch.where(use, y, torch.full_like(x, 0.25))
            w = torch.exp(_bgrat_log(ga, gb, g_log_m, g_lgamma1p, g_lgamma, g_d, yg))

        # The continued fraction from the side of the mean x lies on: I_x(a, b) below it
        # (lam = a - (a + b) x > 0), 1 - I_y(b, a) above, each with its relative accuracy.
        # lam comes from x below 1/2 and from y above, where each carries its digits.
        clam = torch.where(x <= 0.5, ca - cab * x, cab * y - cb)
        flip = clam < 0
        fl = flip[..., None]
        k, l_, e = (torch.where(fl, w, v) for v, w in zip(cf_ab[:3], cf_ba[:3], strict=True))
        cf_c1 = torch.where(flip, cf_ba[3], cf_ab[3])
        fx, fy = torch.where(flip, y, x), torch.where(flip, x, y)
        v = torch.exp(log_pref) * _bfrac_value(k, l_, e, cf_c1, fx, fy, clam.abs())
        frac = torch.where(flip, 1 - v, v)

        # I_x(a, b) = P(F(2a, 2b) <= b x / (a y)), with the cube-root normal approximation.
        # Near the mean the log of the ratio comes from t = b x / (a y) - 1 = -lam / (a y),
        # lam = a - (a + b) x formed from x below 1/2 and from y above, where each carries
        # its digits: the four logs round by |log b| eps each, which z multiplies by
        # sqrt(9h), 1.6e-4 in float32 at a = 1e7, b = 8e4. Beyond |t| = 1/2, |z| > 19.
        # near is decided without a division: a y underflows for small shapes, and its
        # zero would pass 0 * inf to the gradient. Where |t| < 1/2, a y is close to b x.
        lam = torch.where(x <= 0.5, a - ab * x, ab * y - b)
        den = a * y
        near = big & (lam.abs() < 0.5 * den)
        t = -lam / torch.where(near, den, torch.ones_like(den))
        direct = log_ba + torch.log(x) - torch.log(y)
        centred = log1p(torch.where(near, t, torch.zeros_like(t)))
        lf3 = (torch.where(near, centred, direct) / 3).clamp(-30.0, 30.0)
        f3 = torch.exp(lf3)
        z = ((1 - c2) * expm1(lf3) + (c1 - c2)) / torch.sqrt(c2 * f3 * f3 + c1)
        out = torch.where(big, normal_cdf(z), frac)
        if use_series:
            series = _series(x, y, log_pref)
            if use_bgrat:
                series = torch.where(use, w, series)
            out = torch.where(small, series, out)
        return torch.where(at_zero, torch.zeros_like(out), torch.where(at_one, 1.0, out))

    return evaluate


def log_betainc_lower(a: Tensor, b: Tensor, x: Tensor, y: Tensor) -> Tensor:
    """Return ``log I_x(a, b)`` for ``x <= 1/2``; ``y`` is ``1 - x``.

    The positive series that :func:`betainc` sums where ``min(a, b) < 1``, here without
    the symmetry and with 512 terms in blocks of 128, summed in log space, so values far
    below the smallest float keep their relative accuracy. At ``x <= 1/2`` the
    ratio of consecutive terms stays below ``1/2`` and the series converges well within
    its terms; larger ``x`` is outside the contract.
    """
    s = a + b
    log_pref = log_beta_prefactor(a, b, x, y, _stirling_rem_lanczos) - torch.log(a)

    def log_step(n: Tensor) -> Tensor:
        return torch.log(x[..., None] * ((s[..., None] + n) / (a[..., None] + 1 + n)))

    log_sum, _ = log_sum_exp_series_blocks(x, log_step, BETAINC_TERMS - 1, BETAINC_BLOCK)
    return log_pref + log_sum


def betainc(
    a: Tensor,
    b: Tensor,
    x: Tensor,
    y: Tensor,
    series_only: bool = False,
    *,
    a_at_least_one: bool = False,
    b_at_least_one: bool = False,
) -> Tensor:
    """Return the regularised incomplete beta function ``I_x(a, b)``; ``y`` is ``1 - x``.

    Passing ``1 - x`` separately keeps it exact when the caller knows it. Three methods
    share the centred prefactor ``x^a y^b / B(a, b)`` (design 0039):

    - ``min(a, b) >= 1`` and ``h = ab / (a + b)`` up to a switch (1000 in float32, 3e4 in
      float64): the continued fraction of TOMS 708's ``bfrac`` (DiDonato and Morris),
      from the side of the mean where ``x`` lies, ``I_x(a, b)`` below it and
      ``1 - I_{1-x}(b, a)`` above, so a tail keeps its relative accuracy instead of
      rounding to 0 in ``1 - I``. Its ``lam = a - (a + b) x`` comes from ``x`` below 1/2
      and from ``y`` above. 64 steps in float32 and 256 in float64, multiplied as 2x2
      matrices in a pairwise tree.
    - ``min(a, b) < 1``: the positive series ``2F1(a + b, 1; a + 1; x)`` after the
      symmetry ``I_x(a, b) = 1 - I_{1-x}(b, a)`` at ``x > 1/2``, 64 terms in float32 and
      128 in float64, plus the terms left out as a geometric series in the ratio of the
      next one, as in :func:`gammainc`. Except, for ``b < 1`` and ``a`` from 3 (float32)
      or 8 (float64), at ``x > 1/2``: TOMS 708's ``bgrat``, the expansion in the limit
      where ``(a + (b - 1)/2)(-log x)`` follows a gamma distribution (design 0040), so the
      lower tail of a large ``a`` beyond 1/2 keeps its relative accuracy instead of being
      ``1 - I``.
    - Above the switch: Paulson's normal approximation, centred with ``expm1``; near the
      mean its log ratio ``log(bx / (ay))`` is ``log1p(t)``, ``t = -lam / (a y)``.

    Absolute error in float64 <= 2e-7, from Paulson's approximation just above the
    switch; the continued fraction and the series stay below 2e-12 on the grids of design
    0039. In float32, for
    ``min(a, b) < 1e5``, <= 1.3e-5 within 9 standard deviations of the mean, again from
    Paulson's approximation, and <= 1.2e-5 for any ``x``. Below the switch a result
    below 1/2 keeps its relative accuracy (where a shape is below 1, 2e-13 in float64 and
    1.3e-5 in float32, shapes down to 1e-30; design 0040), except for ``b < 1`` beyond
    ``x = 1/2`` with ``a`` below the least ``a`` of ``bgrat`` (3 in float32, 8 in
    float64): there it is ``1 - I``, accurate in float64 to 2.1e-14 absolute, so a lower
    tail below that is lost. ``series_only`` (see :func:`betainc_at`) builds the
    series alone; ``a_at_least_one`` and ``b_at_least_one`` leave out the methods that such
    shapes never select.
    """
    a, b, x, y = torch.broadcast_tensors(a, b, x, y)  # type: ignore[no-untyped-call]
    return betainc_at(
        a, b, series_only, a_at_least_one=a_at_least_one, b_at_least_one=b_at_least_one
    )(x, y)


# ---------------------------------------------------------------------- Weibull moments


def _zeta(n: int) -> float:
    """Riemann zeta(n) for n >= 2 in float64 (direct sum plus Euler-Maclaurin tail)."""
    m = 64
    head = sum(float(k) ** -n for k in range(1, m))
    fm = float(m)
    tail = fm ** (1 - n) / (n - 1) + 0.5 * fm**-n + n / 12 * fm ** (-n - 1)
    return head + tail - n * (n + 1) * (n + 2) / 720 * fm ** (-n - 3)


# lgamma(1 + 2t) - 2 lgamma(1 + t) = sum_n (-1)^n zeta(n) (2^n - 2) / n * t^n, n >= 2.
_WEIBULL_SERIES = tuple((-1) ** n * _zeta(n) * (2**n - 2) / n for n in range(2, 50))


def weibull_moments(k: Tensor) -> tuple[Tensor, Tensor]:
    """Return ``Gamma(1 + 1/k)`` and ``sqrt(Gamma(1 + 2/k) - Gamma(1 + 1/k)^2)``.

    The variance factor is ``exp(2 lgamma(1 + 1/k)) * expm1(D)`` with
    ``D = lgamma(1 + 2/k) - 2 lgamma(1 + 1/k)`` from a zeta series for ``k >= 4``, so it
    does not cancel for large ``k``. Relative error in float32 below 7e-6 for ``k >= 0.1``
    and 1.5e-5 down to ``k = 0.05``, where the error of ``lgamma(1 + 2/k)`` grows with
    the value.
    """
    t = 1 / k
    lg1 = lgamma(1 + t)
    ts = t.clamp(max=0.25)
    series = torch.zeros_like(ts)
    for c in reversed(_WEIBULL_SERIES):
        series = (series + c) * ts
    series = series * ts
    direct = lgamma(1 + 2 * t) - 2 * lg1
    d = torch.where(k >= 4, series, direct)
    return torch.exp(lg1), torch.exp(lg1) * torch.sqrt(expm1(d))


# ---------------------------------------------------------------------- Student's t (Python)


# Von Mises (Hill 1977, ACM 518, as in scipy.stats.vonmises): a series below the switch,
# a normal approximation in sin(x / 2) above. Measured against quadrature, the cdf error is
# <= 3e-6 at the switch and falls with the concentration; 52 terms reach float64 below it.
VONMISES_TERMS = 52
VONMISES_SWITCH = 50.0
# I0(k) e^-k (2 pi k)^1/2 = sum_m c_m (8k)^-m and I1/I0 = 1 - sum_m d_m k^-m, for large k.
_I0E_ASYMPTOTIC = (1.0, 1.0, 9 / 2, 225 / 6, 11025 / 24, 893025 / 120)
_BESSEL_RATIO_ASYMPTOTIC = (1 / 2, 1 / 8, 1 / 8, 25 / 128, 13 / 32)


def wrap_angle(x: Tensor) -> Tensor:
    """Return ``x`` wrapped to ``[-pi, pi)``, ONNX-safe (``floor``; ONNX has no ``atan2``)."""
    return x - (2 * math.pi) * torch.floor((x + math.pi) / (2 * math.pi))


def _vonmises_split(k: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Mask of the series branch, and ``k`` made harmless for each branch."""
    small = k < VONMISES_SWITCH
    return (
        small,
        torch.where(small, k, torch.ones_like(k)),
        torch.where(small, torch.full_like(k, VONMISES_SWITCH), k),
    )


def _bessel_ratios(k: Tensor) -> list[Tensor]:
    """Return ``r_n = I_n(k) / I_{n-1}(k)`` for ``n = TERMS, ..., 1`` (backward recurrence)."""
    r = torch.zeros_like(k)
    out = []
    for n in range(VONMISES_TERMS, 0, -1):
        r = 1 / (2 * n / k + r)
        out.append(r)
    return out


def _vonmises_series_at(ks: Tensor) -> Callable[..., Tensor]:
    """Return ``d -> 1/2 + d/(2 pi) + sum_n c_n sin(n d) / pi``, Hill's series for ``ks``.

    ``c_n = r_1 ... r_n / n`` with the Bessel ratios ``r_n = I_n / I_(n-1)`` depend only on
    ``ks``, so they are formed once into a trailing dim of ``VONMISES_TERMS``; one
    evaluation is then a product with ``sin(n d)`` and a sum, a few nodes of an exported
    graph rather than 52 unrolled terms (design 0023, D1).
    """
    ratios = _bessel_ratios(ks)[::-1]  # r_1, ..., r_TERMS
    coeffs, prod = [], torch.ones_like(ks)
    for order, r in enumerate(ratios, start=1):
        prod = prod * r
        coeffs.append(prod / order)
    c = torch.stack(coeffs, -1)
    n = torch.arange(1, VONMISES_TERMS + 1, dtype=ks.dtype, device=ks.device)

    def evaluate(d: Tensor, half: Tensor | float = 0.5) -> Tensor:
        """Return the series at ``d``; ``half - q`` in place of ``1/2`` gives ``F(d) - q``."""
        v = (c * torch.sin(d[..., None] * n)).sum(-1)
        return (half + d / (2 * math.pi)) + v / math.pi

    return evaluate


def _vonmises_normal_b(kb: Tensor) -> Tensor:
    """Return ``b = sqrt(2 / pi) / i0e(k)`` of the normal branch, ``F(d) = Phi(b sin(d/2))``."""
    t = 1 / (8 * kb)
    i0e_scaled = torch.zeros_like(kb)
    for c in reversed(_I0E_ASYMPTOTIC):
        i0e_scaled = c + t * i0e_scaled
    # i0e(k) = i0e_scaled / sqrt(2 pi k).
    return 2 * torch.sqrt(kb) / i0e_scaled


def vonmises_cdf_at(k: Tensor) -> Callable[[Tensor], Tensor]:
    """Return ``d -> P(-pi < D <= d)`` for ``D ~ VonMises(0, k)`` and ``d`` in ``[-pi, pi]``.

    Hill's algorithm: the series of :func:`_vonmises_series_at` below ``VONMISES_SWITCH``,
    ``Phi(b sin(d / 2))`` above. The terms that depend only on ``k`` are computed once, so
    a root finder evaluates only those of ``d``.
    """
    small, ks, kb = _vonmises_split(k)
    series_at = _vonmises_series_at(ks)
    b = _vonmises_normal_b(kb)

    def evaluate(d: Tensor) -> Tensor:
        normal = ndtr(b * torch.sin(d / 2))
        return torch.where(small, series_at(d), normal).clamp(0.0, 1.0)

    return evaluate


VONMISES_NEWTON_STEPS = 6


def vonmises_quantile(k: Tensor, q: Tensor, z: Tensor) -> Tensor:
    """Return ``d`` in ``[-pi, pi]`` with ``P(-pi < D <= d) = q``, ``D ~ VonMises(0, k)``.

    ``z`` is the standard normal quantile of ``q``: from Python for served levels, from
    :func:`ndtri` for noise. Above ``VONMISES_SWITCH`` the cdf is ``Phi(b sin(d / 2))``, so
    the quantile is closed form, ``2 asin(z / b)``. Below, safeguarded Newton on the series
    (design 0023, D1): ``VONMISES_NEWTON_STEPS`` evaluations, the slope from the density
    ``exp(-2k sin^2(d/2)) / (2 pi i0e(k))`` (always positive, unlike the derivative of the
    series in its rounding noise), and the evaluated point with the smallest residual as
    the result (:func:`newton_bisect` with ``best``). The start is the normal approximation
    with the exact ``i0e(k)``, or the bound ``-pi + q / f(-pi)`` where it is smaller, at
    or beyond the root because the cdf is convex on ``[-pi, 0]``. Levels above 1/2 are
    solved at ``1 - q`` and mirrored, ``F(-d) = 1 - F(d)``: in float32 the series rounds
    at the ulp of 1 near ``F = 1``. Gradients follow the implicit function theorem
    (:func:`implicit_gradient`).
    """
    small, ks, kb = _vonmises_split(k)
    # Above the switch: invert Phi(b sin(d / 2)) = q, and the bound where it is out of range.
    arg = z / _vonmises_normal_b(kb)
    inside = arg.abs() < 1
    safe = torch.where(inside, arg, torch.zeros_like(arg))
    edge = torch.where(arg < 0, torch.full_like(arg, -math.pi), torch.full_like(arg, math.pi))
    closed = torch.where(inside, 2 * torch.asin(safe), edge)

    # Below: the lower half by symmetry, F(-d) = 1 - F(d). In float32 the series near
    # F = 1 rounds at the ulp of 1, near F = 0 its sum loses less (design 0023, D1).
    upper = q > 0.5
    qm = torch.where(upper, 1 - q, q)
    zm = -z.abs()
    series_at = _vonmises_series_at(ks)
    with torch.no_grad():
        log_i0e = log_bessel_iv_scaled(0.0, ks)
        log_norm = math.log(2 * math.pi) + log_i0e
        start_arg = zm * math.sqrt(math.pi / 2) * torch.exp(log_i0e)
        start = 2 * torch.asin(start_arg.clamp(-1.0, 1.0))
        # F >= f(-pi) (d + pi) on [-pi, 0], where F is convex: a bound beyond the root.
        linear = -math.pi + torch.exp(torch.log(qm) + 2 * ks + log_norm).clamp(max=math.pi)
        start = torch.minimum(start, linear)

        def fn(d: Tensor) -> tuple[Tensor, Tensor]:
            half = torch.sin(d / 2)
            return series_at(d, 0.5 - qm), torch.exp(-2 * ks * half * half - log_norm)

        lo = torch.full_like(ks, -math.pi)
        d = newton_bisect(fn, lo, torch.zeros_like(ks), start, VONMISES_NEWTON_STEPS, best=True)
    d = implicit_gradient(d, series_at, qm)
    d = torch.where(upper, -d, d)
    return torch.where(small, d, closed)


# ------------------------------------------------- ranked probability score (design 0026)


def sin_minus_x(x: Tensor) -> Tensor:
    """Return ``sin(x) - x`` to relative accuracy, a nested series below ``|x| = 1``."""
    small = x.abs() < 1
    xs = torch.where(small, x, torch.zeros_like(x))
    x2 = xs * xs
    acc = torch.ones_like(x)
    for k in (8, 7, 6, 5, 4, 3, 2):
        acc = 1 - x2 / ((2 * k) * (2 * k + 1)) * acc
    xb = torch.where(small, torch.ones_like(x), x)
    return torch.where(small, -xs * x2 / 6 * acc, torch.sin(xb) - xb)


def parseval_rps(
    y: Tensor,
    mean: Tensor,
    var: Tensor,
    offset: Callable[[Tensor], Tensor],
    log_rho: Callable[[Tensor], Tensor],
    residual: Callable[[Tensor], Tensor],
    *,
    nodes: int,
    tail: float,
    tail_scale: Tensor | float,
    upper: Tensor | None = None,
    spread: float = 2.0,
    c_max: Tensor | None = None,
) -> Tensor:
    """Return the ranked probability score of a distribution on ``0, 1, 2, ...`` at ``y``.

    For an integer ``m``, ``sum_k (F(k) - 1{m <= k})^2`` is, by Parseval's identity,
    ``(1/pi) int_0^pi |phi(theta) - e^(i m theta)|^2 / (4 sin^2(theta/2)) dtheta`` with
    ``phi = rho e^(i alpha)`` the characteristic function. The integrand is
    ``(1 - rho)^2 + 4 rho sin^2(psi/2)``, two non-negative terms, with
    ``psi = alpha - m theta = offset(m) theta + residual(theta)``: ``offset(m)`` is
    ``mean - m`` formed by the caller without cancellation, ``residual`` the rest of the
    phase to relative accuracy, and ``log_rho`` takes ``sin^2(theta/2)``; each takes and
    returns tensors with a trailing dim of nodes (``offset``: without it). The map
    ``tan(theta/2) = c tan(omega)``, ``c = min(1, spread / sd)``, keeps the integrand
    periodic, so the midpoint rule on ``nodes`` points converges geometrically; ``c_max``
    caps ``c`` near a singularity of ``phi``. A real
    target interpolates linearly between integers. A target beyond the window where each
    tail is below ``exp(-tail)`` by Bernstein's inequality (variance ``var``, scale
    ``tail_scale``), or beyond ``upper``, scores the window's edge plus the distance.
    """
    with torch.no_grad():
        reach = tail * tail_scale
        h = reach + torch.sqrt(reach * reach + 2 * tail * var)
        hi = torch.floor(mean + h)
        if upper is not None:
            hi = torch.minimum(hi, upper)
        lo = torch.minimum(torch.clamp(torch.ceil(mean - h), min=0.0), hi)
        sd = torch.sqrt(var)
        wide = sd > spread
        c = torch.where(
            wide, spread / torch.where(wide, sd, torch.ones_like(sd)), torch.ones_like(sd)
        )
        if c_max is not None:
            c = torch.minimum(c, c_max)
    yc = torch.minimum(torch.maximum(y, lo), hi)
    extra = (y - yc).abs()
    m = torch.floor(yc)
    t = (yc - m)[..., None]
    omega = [(j + 0.5) * (math.pi / 2) / nodes for j in range(nodes)]
    tan = torch.tensor([math.tan(o) for o in omega], dtype=y.dtype, device=y.device)
    weight = torch.tensor([1 / math.sin(o) ** 2 for o in omega], dtype=y.dtype, device=y.device)
    tt = c[..., None] * tan
    theta = 2 * torch.atan(tt)
    lr = log_rho(tt * tt / (1 + tt * tt))
    rho, gap = torch.exp(lr), -torch.expm1(lr)
    psi = offset(m)[..., None] * theta + residual(theta)
    base = gap * gap
    at_m = base + 4 * rho * torch.sin(psi / 2) ** 2
    at_next = base + 4 * rho * torch.sin((psi - theta) / 2) ** 2
    integrand = ((1 - t) * at_m + t * at_next) * weight
    return integrand.sum(-1) / (4 * nodes * c) + extra


# ---------------------------------------------------------------- circular CRPS (design 0026)

_CRPS_ORDER = 8  # terms of each large-concentration expansion (float64 error 3.6e-12 at 50)
_CRPS_TINY = 1e-18  # floor of k on the series branch: d(1/k)/dk overflows float32 below 1e-19
_ODD_ORDERS = tuple(range(1, VONMISES_TERMS + 1, 2))
# sum over odd n > VONMISES_TERMS of 1 / n^2, where A_n = I_n / I_0 is negligible.
_CRPS_TAIL = math.pi**2 / 8 - math.fsum(1.0 / (n * n) for n in _ODD_ORDERS)
_PI_LO = 1.2246467991473532e-16  # pi - float64(pi)


def _double_factorial(n: int) -> int:
    return math.prod(range(n, 0, -2)) if n > 0 else 1


def _circular_crps_coefficients() -> tuple[tuple[float, ...], ...]:
    """Exact coefficients of the large-concentration expansions, as floats.

    ``C``: ``i0e(k) sqrt(2 pi k) = sum_m c_m / (8k)^m``. ``M``: the series of
    ``E[Theta 1{Theta > b}]`` in ``s = sin(theta / 2)``. ``R``: ``E d(X, X') / 2 =
    R(1/k) / sqrt(pi k)`` (sympy, design 0026). ``Q``: the incomplete gamma terms of
    ``P(Theta > b)``, flattened row by row.
    """
    from fractions import Fraction

    order = _CRPS_ORDER
    c_i0 = [
        float(Fraction(_double_factorial(2 * m - 1) ** 2, math.factorial(m)) / 8**m)
        for m in range(order)
    ]
    m_coef = [
        float(Fraction(4**k * math.factorial(k - 1), k * math.comb(2 * k, k)))
        for k in range(1, order + 1)
    ]
    r_coef = [
        float(c)
        for c in (
            Fraction(1),
            Fraction(11, 48),
            Fraction(509, 2560),
            Fraction(16277, 57344),
            Fraction(865969, 1572864),
            Fraction(123474557, 92274688),
            Fraction(13603962985, 3489660928),
            Fraction(56838845067, 4294967296),
            Fraction(479571447557699, 9345848836096),
        )
    ]
    beta = [float(Fraction(math.comb(2 * j, j), 4**j)) for j in range(order)]
    q_coef = [
        beta[j] * math.prod(r + 0.5 for r in range(i + 1, j))
        for j in range(order)
        for i in range(j)
    ]
    return tuple(c_i0), tuple(m_coef), tuple(r_coef), tuple(q_coef)


_CRPS_C, _CRPS_M, _CRPS_R, _CRPS_Q = _circular_crps_coefficients()


def _crps_q(j: int, i: int) -> float:
    return _CRPS_Q[j * (j - 1) // 2 + i]


def _horner(coeffs: Sequence[float], t: Tensor) -> Tensor:
    out = torch.zeros_like(t)
    for c in reversed(coeffs):
        out = c + t * out
    return out


def _vonmises_crps_series(ks: Tensor, a: Tensor) -> Tensor:
    """``(4/pi) [sum_odd (1/2 (1 - A_n)^2 + 2 A_n sin^2(n a / 2)) / n^2 + T / 2]``, k < 50.

    Every term is non-negative. ``1 / (2n/k + r)`` rather than ``k / (2n + k r)``: the
    second's gradient in ``k`` cancels where ``r`` is close to 1.
    """
    inv = 2 / ks
    r = torch.zeros_like(ks)
    ratios = []
    for order in range(VONMISES_TERMS, 0, -1):
        r = 1 / (order * inv + r)
        ratios.append(r)
    log_a = torch.cumsum(torch.log(torch.stack(ratios[::-1], -1)), -1)[..., 0::2]
    n = torch.tensor(_ODD_ORDERS, dtype=ks.dtype, device=ks.device)
    amp = torch.exp(log_a)
    # 1 - A_n: the backward of expm1 is grad * (result + 1), which cancels for A_n small.
    gap = torch.where(log_a < -0.5, 1 - amp, -torch.expm1(log_a))
    half = torch.sin(a[..., None] * n / 2)
    terms = (0.5 * gap * gap + 2 * amp * half * half) / (n * n)
    return (4 / math.pi) * (terms.sum(-1) + 0.5 * _CRPS_TAIL)


def _vonmises_crps_large(kb: Tensor, a: Tensor) -> Tensor:
    """``G(b) - D(k)`` for ``k >= 50``, from expansions in ``s = sin(theta / 2)``.

    ``b = min(a, pi - a)``; beyond ``pi / 2``, ``d(theta, a) = pi - d(theta, a - pi)``.
    ``G(b) = E|Theta - b| = b (1 - 2Q) + 2 E[Theta 1{Theta > b}]`` and
    ``D = E d(X, X') / 2``, exact but for terms of order ``exp(-k)``.
    """
    flip = a > math.pi / 2
    # pi - a with pi in two parts: pi_hi - a is exact on [pi/2, pi] (Sterbenz), so b keeps
    # its relative accuracy near the antipode.
    pi_hi = float(torch.tensor(math.pi, dtype=a.dtype))
    pi_lo = (math.pi - pi_hi) + _PI_LO
    b = torch.where(flip, (pi_hi - a) + pi_lo, a)
    sb = torch.sin(b / 2)
    u = sb * sb
    z = 2 * torch.sqrt(kb) * sb
    x = 0.5 * z * z
    e = 0.5 / kb
    c_norm = _horner(_CRPS_C, 1 / kb)
    ex = torch.exp(-x)
    order = _CRPS_ORDER
    poly_m = torch.zeros_like(kb)
    for j in range(order - 1, -1, -1):
        inner = _horner([_CRPS_M[j + i] for i in range(order - j)], e)
        poly_m = inner * e / math.factorial(j) + u * poly_m
    m1 = ex * torch.sqrt(kb / (2 * math.pi)) / c_norm * poly_m
    poly_q = torch.zeros_like(kb)
    for i in range(order - 2, -1, -1):
        inner = _horner([_crps_q(j, i) for j in range(i + 1, order)], e)
        poly_q = inner * e + u * poly_q
    q = ndtr(-z) + ex * (z / SQRT_2) / (2 * math.sqrt(math.pi) * c_norm) * poly_q
    g_b = b * (1 - 2 * q) + 2 * m1
    g = torch.where(flip, math.pi - g_b, g_b)
    d = _horner(_CRPS_R, 1 / kb) / (math.sqrt(math.pi) * torch.sqrt(kb))
    return g - d


def vonmises_crps(a: Tensor, k: Tensor) -> Tensor:
    """Return the circular CRPS of a von Mises distribution, in radians.

    ``E d(X, y) - E d(X, X') / 2`` with ``d`` the arc distance (Grimit et al., 2006), for
    ``a = |y - loc|`` wrapped to ``[0, pi]`` and concentration ``k``. Below
    ``VONMISES_SWITCH`` the Fourier series of ``|theta|`` with the Bessel ratios of the
    backward recurrence, every term non-negative; above, expansions in ``1/k`` with
    exact coefficients (design 0026). Relative error about 1e-6 in float32.
    """
    small = k < VONMISES_SWITCH
    ks = torch.where(small, k, torch.ones_like(k))
    ks = torch.where(ks > _CRPS_TINY, ks, torch.full_like(ks, _CRPS_TINY))
    kb = torch.where(small, torch.full_like(k, VONMISES_SWITCH), k)
    return torch.where(small, _vonmises_crps_series(ks, a), _vonmises_crps_large(kb, a))


def log_bessel_ratio(k: Tensor) -> Tensor:
    """Return ``log(I1(k) / I0(k))``, ONNX-safe and without cancellation for large ``k``."""
    small, ks, kb = _vonmises_split(k)
    # The recurrence on s_n = 1 - r_n gives log1p(-s_1), which keeps the relative accuracy
    # that log(r_1) loses for r_1 near 1 (one rounding of r_1 is 6e-6 of log r_1 at k = 50).
    gap = torch.ones_like(ks)
    for n in range(VONMISES_TERMS, 0, -1):
        c = 2 * n / ks
        gap = (c - gap) / (c + 1 - gap)
    t = 1 / kb
    delta = torch.zeros_like(kb)
    for d in reversed(_BESSEL_RATIO_ASYMPTOTIC):
        delta = t * (d + delta)
    ratio = _bessel_ratios(ks)[-1]
    # Each form where it keeps relative accuracy: log r_1 for small r_1, log1p(-s_1) near 1.
    series = torch.where(ratio < 0.5, torch.log(ratio), log1p(-gap))
    return torch.where(small, series, log1p(-delta))


# ---------------------------------------------------------------------- Bessel I of any order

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


def _stirling_rem_float(a: float) -> float:
    if a >= 10:
        inv2 = 1 / (a * a)
        return (1 / 12 - inv2 * (1 / 360 - inv2 * (1 / 1260 - inv2 / 1680))) / a
    return math.lgamma(a) - ((a - 0.5) * math.log(a) - a + LOG_SQRT_2PI)


def _digamma_half_step_float(x: float) -> float:
    """Return ``digamma(x + 1/2) - digamma(x) > 0`` without cancellation, in Python.

    Upward shifts add the positive terms ``1/(x + j) - 1/(x + j + 1/2)``; from 10, the
    difference of the asymptotic series, with ``log1p(1/(2x)) + 1/(2x (2x + 1))`` for its
    leading terms.
    """
    shift = 0.0
    while x < DIGAMMA_SHIFT:
        shift += 0.5 / (x * (x + 0.5))
        x += 1
    out = math.log1p(0.5 / x) + 1 / (2 * x * (2 * x + 1))
    for n, c in enumerate(_DIGAMMA_SERIES, start=1):
        out += c * ((x + 0.5) ** (-2 * n) - x ** (-2 * n))
    return out + shift


def _u_minus_log1p_float(u: float) -> float:
    """Return ``u - log1p(u) >= 0`` for ``0 < u``, from its series below 0.1."""
    if u >= 0.1:
        return u - math.log1p(u)
    out, term = 0.0, -u
    for n in range(2, 24):
        term *= -u
        out += term / n
    return out


def student_t_entropy_float(df: float) -> float:
    """Return the entropy of the standard Student's t distribution with ``df`` > 0.

    ``(df + 1)/2 (digamma((df + 1)/2) - digamma(df/2)) + log(sqrt(df) B(df/2, 1/2))``.
    The difference of digammas comes from :func:`_digamma_half_step_float`; from
    ``df = 40`` the beta term from Stirling's formula,
    ``log(2 pi)/2 + x (u - log1p(u)) + rem(x) - rem(x + 1/2)`` with ``x = df/2``,
    ``u = 1/(2x)``, so that nothing cancels as ``df`` grows to the normal's
    ``log(2 pi e)/2`` (design 0027).
    """
    x = df / 2
    if x < 2 * DIGAMMA_SHIFT:  # rem's series has 4 terms: 1.6e-15 from x = 20
        beta = 0.5 * math.log(df) + math.lgamma(x) + 0.5 * math.log(math.pi) - math.lgamma(x + 0.5)
    else:
        beta = (
            LOG_SQRT_2PI
            + x * _u_minus_log1p_float(0.5 / x)
            + (_stirling_rem_float(x) - _stirling_rem_float(x + 0.5))
        )
    return (df + 1) / 2 * _digamma_half_step_float(x) + beta


def multivariate_student_t_entropy_float(df: float, n: int) -> float:
    """Return the entropy of the standard ``n``-variate Student's t with ``df`` > 0.

    ``(df + n)/2 (digamma((df + n)/2) - digamma(df/2)) + n/2 log(df pi)
    + lgamma(df/2) - lgamma((df + n)/2)``, the joint entropy for an identity scale;
    ``n = 1`` is :func:`student_t_entropy_float`. The difference of digammas is a sum
    of ``n/2`` positive steps ``1/(x + j)``, with :func:`_digamma_half_step_float` for
    odd ``n``.
    From ``df = 40`` the rest comes from Stirling's formula as
    ``n/2 (log(2 pi) + 1) - (x + n/2 - 1/2) log1p(n/(2x)) + rem(x) - rem(x + n/2)``,
    ``x = df/2``, so that the terms of size ``n log df`` never cancel (design 0027).
    """
    x, h = df / 2, n / 2
    if n % 2:
        steps = _digamma_half_step_float(x) + sum(1 / (x + 0.5 + j) for j in range(n // 2))
    else:
        steps = sum(1 / (x + j) for j in range(n // 2))
    if x < 2 * DIGAMMA_SHIFT:
        rest = h * math.log(df * math.pi) + math.lgamma(x) - math.lgamma(x + h)
    else:
        rest = (
            h * (2 * LOG_SQRT_2PI + 1)
            - (x + h - 0.5) * math.log1p(h / x)
            + (_stirling_rem_float(x) - _stirling_rem_float(x + h))
        )
    return (x + h) * steps + rest


_EIN_FLOAT_SWITCH = 1.0
_E1_CF_FLOAT_STEPS = 80


def _ein_series_float(x: float) -> float:
    """Return ``Ein(x) = sum_k (-1)^(k+1) x^k / (k k!)`` for ``0 <= x <= 4``."""
    out, term, k = 0.0, 1.0, 1
    while True:
        term *= x / k
        add = term / k if k % 2 else -term / k
        out += add
        if abs(add) < 1e-17 * max(abs(out), 1e-300):
            return out
        k += 1


def e1_cf_float(x: float) -> float:
    """Return ``exp(x) E1(x)`` for ``x > 1`` from 80 steps of its continued fraction."""
    f = x + (2 * _E1_CF_FLOAT_STEPS + 1)
    for k in range(_E1_CF_FLOAT_STEPS, 0, -1):
        f = x + (2 * k - 1) - k * k / f
    return 1 / f


def ein_float(x: float) -> float:
    """Return ``Ein(x) = E1(x) + log x + gamma`` for ``x >= 0`` in Python."""
    if x <= 4.0:
        return _ein_series_float(x)
    return math.log(x) + EULER_GAMMA + math.exp(-x) * e1_cf_float(x)


def e1_float(x: float) -> float:
    """Return the exponential integral ``E1(x)`` for ``x > 0`` in Python."""
    if x <= _EIN_FLOAT_SWITCH:
        return _ein_series_float(x) - EULER_GAMMA - math.log(x)
    return math.exp(-x) * e1_cf_float(x)


def _phi_ratio_float(num: float, den: float) -> float:
    r = num / den
    return (r - 1) - (math.log1p(r - 1) if r >= 0.5 else math.log(num) - math.log(den))


def _log_beta_prefactor_float(a: float, b: float, x: float, y: float) -> float:
    s = a + b
    return (
        -(a * _phi_ratio_float(x, a / s) + b * _phi_ratio_float(y, b / s))
        + 0.5 * math.log(a * b / s)
        - LOG_SQRT_2PI
        - (_stirling_rem_float(a) + _stirling_rem_float(b) - _stirling_rem_float(s))
    )


def _betainc_float(a: float, b: float, x: float, y: float) -> float:
    """Return the scalar float64 ``I_x(a, b)`` by the series and Paulson's approximation.

    The algorithm of :func:`betainc` before design 0039, which it keeps where
    ``min(a, b) < 1``, the shapes of its callers (``a = 1/2``); the series stops once its
    terms no longer change the sum.
    """
    if x <= 0.0:
        return 0.0
    if y <= 0.0:
        return 1.0
    if a * b / (a + b) > BETAINC_SWITCH:
        c1, c2 = 1 / (9 * a), 1 / (9 * b)
        lf3 = min(max((math.log(b / a) + math.log(x) - math.log(y)) / 3, -30.0), 30.0)
        f3 = math.exp(lf3)
        z = ((1 - c2) * math.expm1(lf3) + (c1 - c2)) / math.sqrt(c2 * f3 * f3 + c1)
        return 0.5 * math.erfc(-z / math.sqrt(2))
    swap = x > 0.5
    if swap:
        a, b, x, y = b, a, y, x
    log_pref = _log_beta_prefactor_float(a, b, x, y) - math.log(a)
    s = a + b
    total, term = 1.0, 0.0
    for n in range(BETAINC_TERMS - 1):
        term += math.log(x * (s + n) / (a + 1 + n))
        if term > 700:  # far above the mean: I = 1
            total = math.inf
            break
        total += math.exp(term)
        if term < math.log(total) - 40:
            break
    v = 1.0 if total == math.inf else min(math.exp(log_pref + math.log(total)), 1.0)
    return 1 - v if swap else v


# Chebyshev form of the standard Student's t cdf for a fixed df (design 0021). Coefficients
# come from STUDENT_T_CHEB_NODES points; a dtype keeps the terms above its tolerance, at most
# STUDENT_T_CHEB_MAX_DEGREE + 1, and None (use the exact cdf) when that is not enough.
STUDENT_T_CHEB_NODES = 96
STUDENT_T_CHEB_MAX_DEGREE = 40
STUDENT_T_CHEB_TOL = {torch.float32: 1e-8, torch.float64: 1e-14}


def _betacf_float(a: float, b: float, x: float) -> float:
    """Return the continued fraction of ``I_x(a, b) = x^a (1 - x)^b / (a B(a, b)) * cf``.

    The modified Lentz method on the even and odd terms of the classical fraction; it
    converges quickly for ``x < (a + 1) / (a + b + 2)`` and keeps relative accuracy.
    """
    tiny = 1e-300
    c, d = 1.0, 1.0 - (a + b) * x / (a + 1)
    d = 1 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 2000):
        m2 = 2 * m
        for num in (
            m * (b - m) * x / ((a + m2 - 1) * (a + m2)),
            -(a + m) * (a + b + m) * x / ((a + m2) * (a + m2 + 1)),
        ):
            d = 1 + num * d
            d = 1 / (d if abs(d) > tiny else tiny)
            c = 1 + num / c
            c = c if abs(c) > tiny else tiny
            h *= d * c
        if abs(d * c - 1) < 1e-17:
            break
    return h


def _student_t_h_float(u: float, df: float) -> float:
    """Return ``h(u) = F(t) / w^(df/2)`` for ``u in (-1, 0)``, ``w = 1 - u^2``.

    ``t = u sqrt(df / w)`` is the point with ``u = t / sqrt(df + t^2)``. With ``x = w`` and
    ``a = df / 2``, ``F(t) = I_x(a, 1/2) / 2``, so ``h = |u| cf / (2 a B(a, 1/2))`` from the
    continued fraction of :func:`_betacf_float`, which keeps relative accuracy and never
    forms ``w^a``. Beyond its range of fast convergence, ``F = (1 - I_{u^2}(1/2, a)) / 2``
    is not small and ``w^a >= ((a + 1) / (a + 5/2))^a > e^-1.5``.
    """
    w = (1 - u) * (1 + u)
    a = df / 2
    if w < (a + 1) / (a + 2.5):
        log_b = math.lgamma(a) + math.lgamma(0.5) - math.lgamma(a + 0.5)
        return abs(u) * _betacf_float(a, 0.5, w) / (2 * a) * math.exp(-log_b)
    return 0.5 * (1 - _betainc_float(0.5, a, u * u, w)) / math.pow(w, a)


@functools.lru_cache(maxsize=1024)
def _student_t_cheb_all(df: float) -> tuple[float, ...]:
    """All Chebyshev coefficients of ``h(u(s))``, ``u = (s - 1) / 2``, on ``s in [-1, 1]``."""
    n = STUDENT_T_CHEB_NODES
    nodes = [math.cos(math.pi * (j + 0.5) / n) for j in range(n)]
    values = [_student_t_h_float((s - 1) / 2, df) for s in nodes]
    coeffs = []
    for k in range(n):
        c = sum(v * math.cos(math.pi * k * (j + 0.5) / n) for j, v in enumerate(values))
        coeffs.append(c * (1 if k == 0 else 2) / n)
    return tuple(coeffs)


def student_t_cdf_chebyshev(df: float, dtype: torch.dtype) -> tuple[float, ...] | None:
    """Return the Chebyshev coefficients of :func:`student_t_cdf_cheb` for ``df`` and a dtype.

    The degree is the smallest after which the coefficients stay below a quarter of the
    dtype's tolerance (``STUDENT_T_CHEB_TOL``), the absolute error of the cdf. ``None`` when more
    than ``STUDENT_T_CHEB_MAX_DEGREE + 1`` terms would be needed: for large ``df``, where
    ``h`` dips by many orders of magnitude, the exact cdf is used instead.
    """
    coeffs = _student_t_cheb_all(float(df))
    tol = STUDENT_T_CHEB_TOL.get(dtype, STUDENT_T_CHEB_TOL[torch.float64])
    # The coefficients fall geometrically to a floor of rounding, about 1e-16: the degree
    # is where the next six are all below a quarter of the tolerance.
    for k in range(STUDENT_T_CHEB_MAX_DEGREE + 2):
        if max(abs(c) for c in coeffs[k : k + 6]) < tol / 4:
            return coeffs[:k]
    return None


def student_t_cdf_cheb(z: Tensor, df: float, coeffs: Sequence[float]) -> Tensor:
    """Return the standard Student's t cdf at ``z`` from its Chebyshev form, ONNX-safe.

    For ``z <= 0``, ``F(z) = w^(df/2) h(u)`` with ``w = df / (df + z^2)`` and
    ``u = -|z| / sqrt(df + z^2)``: ``h`` is analytic on ``[-1, 0]``, so its Chebyshev series
    in ``s = 2u + 1`` converges geometrically, and the factor ``w^(df/2)``, formed in log
    space, carries the polynomial tail. ``F(z) = 1 - F(-z)`` above 0. The series meets the
    tolerance that chose the coefficients (:func:`student_t_cdf_chebyshev`), 1e-8 in
    float32 and 1e-14 in float64; evaluated in float32, the rounding of ``w^(df/2)`` adds
    up to 4e-7 in absolute terms (at ``df = 1000``).
    """
    a = z.abs()
    zz = a * a
    log_w = -log1p(zz / df)
    s = 1 - 2 * a / torch.sqrt(df + zz)  # 2u + 1; at z^2 = inf it is 1, where w^(df/2) = 0
    lower = torch.exp(df / 2 * log_w) * _student_t_h(s, coeffs)
    return torch.where(z <= 0, lower, 1 - lower)


def _student_t_h(s: Tensor, coeffs: Sequence[float]) -> Tensor:
    """Return the Chebyshev series of ``h`` at ``s = 2u + 1`` (Clenshaw's recurrence)."""
    two_s = 2 * s
    b1 = torch.zeros_like(s)
    b2 = torch.zeros_like(s)
    for c in reversed(coeffs[1:]):
        b1, b2 = c + two_s * b1 - b2, b1
    return coeffs[0] + s * b1 - b2


def student_t_log_w(t: Tensor, df: float) -> tuple[Tensor, Tensor]:
    """Return ``log(df / (df + t^2))`` and ``t / sqrt(df + t^2)`` for ``t >= 0``.

    Beyond ``t = sqrt(df)`` both come from ``r = sqrt(df) / t``, so ``t^2``, which
    overflows float32 from 1.8e19, is never formed (design 0023, D2). Each branch gets a
    harmless input elsewhere, so its gradient never enters the other.
    """
    root = math.sqrt(df)
    big = t > root
    ts = torch.where(big, torch.full_like(t, root), t)
    # log r, not log(root / t): the reciprocal's gradient is 0 * inf in float32 at 1e37.
    log_r = math.log(root) - torch.log(torch.where(big, t, torch.full_like(t, root)))
    r = torch.exp(log_r)  # <= 1
    log_w = torch.where(big, 2 * log_r - log1p(r * r), -log1p(ts * ts / df))
    ratio = torch.where(big, 1 / torch.sqrt(1 + r * r), ts / torch.sqrt(df + ts * ts))
    return log_w, ratio


def student_t_log_tail_cheb(t: Tensor, df: float, coeffs: Sequence[float]) -> Tensor:
    """Return ``log P(T > t)`` for ``t >= 0`` from the Chebyshev form, ONNX-safe.

    ``(df/2) log w + log h(s)`` with the ``h`` of :func:`student_t_cdf_cheb`. ``h`` stays
    above 0.009 on ``[-1, 0]`` for ``df <= 1900``, so the absolute tolerance of its
    series is a relative one of the tail. The error of ``log P`` stays below
    ``1.5e-6 * max(1, |log P|)`` in float32 and
    ``5e-14 * max(1, |log P|)`` in float64: the tail keeps its relative accuracy far
    below the smallest float, where the series of
    :func:`betainc` underflows (design 0023, D2), and far out, where ``|log P|`` is large,
    the rounding of ``(df/2) log w`` dominates.
    """
    log_w, ratio = student_t_log_w(t, df)
    return df / 2 * log_w + torch.log(_student_t_h(1 - 2 * ratio, coeffs))


def _student_t_below_float(t: float, q: float, df: float) -> bool:
    """Return whether ``F(t) < q`` for ``t <= 0`` and ``q < 1/2``, with ``F`` the t cdf.

    Far from the median, ``log F = a log w + log |u| + log cf - log(2a B(a, 1/2))``, with
    ``w = df / (df + t^2)``, ``a = df / 2`` and the continued fraction of
    :func:`_betacf_float`, compared with ``log q``: it keeps its relative accuracy far
    below the smallest float, where ``1 - I`` of the symmetric series is rounding noise.
    ``a log w = -a log1p(t^2 / df)`` and ``log B`` from Stirling's formula keep it centred
    for large ``df``. Near the median, ``1 - 2F = I_{u^2}(1/2, a)`` is compared with
    ``1 - 2q``, exact for ``q >= 1/4``, so that levels next to 1/2 keep their digits.
    """
    a = df / 2
    t2 = t * t
    s = df + t2
    w = df / s
    if w < (a + 1) / (a + 2.5):
        log_b = (
            math.lgamma(0.5)
            - 0.5 * math.log(a)
            - a * math.log1p(0.5 / a)
            + 0.5
            + _stirling_rem_float(a)
            - _stirling_rem_float(a + 0.5)
        )
        log_f = (
            -a * math.log1p(t2 / df)
            - 0.5 * math.log1p(df / t2)
            + math.log(_betacf_float(a, 0.5, w))
            - math.log(2 * a)
            - log_b
        )
        return log_f < math.log(q)
    return _betainc_float(0.5, a, t2 / s, w) > 1 - 2 * q


@functools.lru_cache(maxsize=4096)
def student_t_ppf(q: float, df: float) -> float:
    """Return the Student's t quantile as a Python float (a constant of the hyper-parameter).

    ``q > 1/2`` is the mirror of ``1 - q``, which is exact. Below, bisection on
    ``u = asinh(t)`` over ``[-340, 0]``, 110 steps, on the float64 cdf of
    :func:`_student_t_below_float`, which keeps its relative accuracy in the far tail.
    Relative error of the exact quantile of the float ``q`` below 1e-13 for ``df`` from 0.3
    to 1e4 and 5e-12 up to 1e6, where the float64 cdf loses digits, for every ``q`` whose
    quantile is below ``sinh(340)`` in size.
    """
    if q > 0.5:
        return -student_t_ppf(1 - q, df)
    if q == 0.5:
        return 0.0
    lo, hi = -340.0, 0.0
    for _ in range(110):
        mid = 0.5 * (lo + hi)
        if _student_t_below_float(math.sinh(mid), q, df):
            lo = mid
        else:
            hi = mid
    return math.sinh(0.5 * (lo + hi))


# ---------------------------------------------------------------------- counts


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


def levels_last(
    quantile_at: Callable[[dict[str, Tensor], Tensor], Tensor],
    p: dict[str, Tensor],
    ref: Tensor,
    noise: Tensor,
) -> Tensor:
    """Apply ``quantile_at`` (levels in a trailing dim) to noise with leading sample dims.

    ``noise`` has shape ``[*sample_shape, *ref.shape]``; the result has the same shape.
    """
    ndim = ref.ndim
    n = noise.ndim - ndim
    u = noise.permute(*range(n, noise.ndim), *range(n)).reshape(*ref.shape, -1)
    q = quantile_at(p, u).reshape(*ref.shape, *noise.shape[:n])
    return q.permute(*range(ndim, noise.ndim), *range(ndim))
