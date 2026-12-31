"""The gamma function, its logarithm and the regularised incomplete gamma function."""

import functools
import math
from collections.abc import Callable

import torch
from torch import Tensor

from kleros._math.basic import (
    EULER_GAMMA,
    LOG_SQRT_2PI,
    _zeta,
    expm1,
    log1mexp,
    log1p,
    log_sum_exp_series_blocks,
    normal_cdf,
    phi_ratio,
)
from kleros._math.normal import _log_mills_lower, log_ndtr_safe
from kleros._math.roots import no_grad_below_normal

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

# Below this |x/a - 1|, eta^2 / 2 = lm1 - log1p(lm1) comes from its series in lm1 (nine
# terms, whose tail is below 2e-10 of the sum at 0.1); above, from the difference, which
# loses digits near the switch: up to 2.4e-6 of its value at 0.1 in float32 and 2.6e-5
# at 0.01, where the error of gammainc reached 3.3e-6. float64 keeps 0.01, where the
# tail is below 2e-19 (design 0021, D4, amended).
TEMME_LM1_SERIES = {torch.float32: 0.1, torch.float64: 0.01}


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
    ``lambda - 1`` (Temme, 1979; DLMF 8.12), from its series in ``lambda - 1`` below
    ``TEMME_LM1_SERIES`` (0.1 in float32, 0.01 in float64). ``TEMME_TERMS`` terms (3 in
    float32, 6 in float64) leave less than the dtype's rounding from ``a = 300``. ``C_k``
    is a Taylor series in ``eta`` for ``|eta| <= TEMME_ETA_SPLIT`` and its closed form in
    ``1 / eta`` and ``1 / (lambda - 1)`` above; each sum is one ``matmul`` of the powers
    with a table of coefficients, so the graph stays small where ``a`` changes at every
    call. The terms that depend only on ``a`` are computed once, outside the root
    finders.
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
        self.lm1_series = TEMME_LM1_SERIES.get(dtype, TEMME_LM1_SERIES[torch.float64])
        self.a, self.sqrt_a = a, torch.sqrt(a)
        self.a_powers = _powers(1 / a, 0, k_terms)
        self.log_norm = -0.5 * torch.log(2 * math.pi * a)

    def parts(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Return ``eta sqrt(a)``, the sum ``S`` and ``log`` of the prefactor of ``R``."""
        a = self.a
        x = x.clamp(min=torch.finfo(x.dtype).tiny)
        lm1 = (x - a) / a  # x - a is exact where x is near a
        series = lm1.clamp(-self.lm1_series, self.lm1_series)
        poly = torch.zeros_like(series)
        for m in range(8, -1, -1):  # lm1 - log1p(lm1) = lm1^2 sum_m (-1)^m lm1^m / (m + 2)
            poly = (-1) ** m / (m + 2) + series * poly
        # Each branch sees only arguments where it is smooth, so that the gradient that
        # torch.where sends through the branch it does not select stays finite (0, not
        # 0 * inf): near x = a, eta = lm1 sqrt(2 poly) has no square root of 0.
        close = lm1.abs() < self.lm1_series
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
    upper tail, where the prefactor and the log of the sum cancel in the exponent, and
    below 3e-7 from ``a = 300``.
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
    ``1 - P`` near the split multiplies that by ``P / Q``. From ``a = 300``, 3e-6 in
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
