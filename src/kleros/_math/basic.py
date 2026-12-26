"""Elementary helpers: constants, ``expm1``, ``log1p``, clamps, series sums."""

import math
import statistics
from collections.abc import Callable

import torch
from torch import Tensor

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


def log1mexp(x: Tensor) -> Tensor:
    """Return ``log(1 - exp(x))`` for ``x <= 0`` (Maechler's split at ``-log 2``)."""
    xc = x.clamp(max=0.0)
    near = xc > -math.log(2.0)
    a = torch.log(-expm1(torch.where(near, xc, torch.full_like(xc, -1.0))))
    b = log1p(-torch.exp(torch.where(near, torch.full_like(xc, -1.0), xc)))
    return torch.where(near, a, b)


def _zeta(n: int) -> float:
    """Riemann zeta(n) for n >= 2 in float64 (direct sum plus Euler-Maclaurin tail)."""
    m = 64
    head = sum(float(k) ** -n for k in range(1, m))
    fm = float(m)
    tail = fm ** (1 - n) / (n - 1) + 0.5 * fm**-n + n / 12 * fm ** (-n - 1)
    return head + tail - n * (n + 1) * (n + 2) / 720 * fm ** (-n - 3)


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
