"""The standard normal distribution: ``ndtr``, its log and its inverse."""

import math

import torch
from torch import Tensor

from kleros._math.basic import LOG_HALF, LOG_SQRT_2PI, SQRT_2, log1p, normal_cdf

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
