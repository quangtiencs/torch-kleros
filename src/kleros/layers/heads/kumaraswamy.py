"""Kumaraswamy distribution head."""

import math
from collections.abc import Sequence

import torch
from torch import Tensor

from kleros import _math
from kleros._typing import Noise, Params
from kleros.layers.heads._base import DistributionHead, ParamSpec
from kleros.layers.heads.dagum import (
    _BERNOULLI_OVER_FACTORIAL,
    _GAMMA_LOG_V_MIN,
    _beta_tails,
    _gamma_expansion,
    _hurwitz_zeta,
)

__all__ = ["IndependentKumaraswamy"]

_EULER_GAMMA = 0.5772156649015329


def _log_beta(a: Tensor, b: Tensor) -> Tensor:
    """Return ``log B(a, b)``, centred with Stirling's formula.

    ``-a log1p(b/a) - b log1p(a/b) + (log s - log a - log b)/2 + log sqrt(2 pi)``
    plus the Stirling remainders, ``s = a + b``: no ``lgamma`` larger than the result
    cancels.
    """
    s = a + b
    # a log(a/s) = -a log1p(b/a): exact where one is far smaller than the other, where
    # the ratio a/s rounds near 1.
    return (
        -a * _math.log1p(b / a)
        - b * _math.log1p(a / b)
        + 0.5 * (torch.log(s) - torch.log(a) - torch.log(b))
        + _math.LOG_SQRT_2PI
        + _math.stirling_rem(a)
        + _math.stirling_rem(b)
        - _math.stirling_rem(s)
    )


def _log_moment(b: Tensor, r: Tensor) -> Tensor:
    """Return ``log E[Y^r] = log(r b / (r + b)) + log B(r, b)`` of the head.

    ``E[Y^r] = Gamma(1 + r) Gamma(1 + b) / Gamma(1 + b + r)``, with ``r`` a multiple of
    ``c = 1/concentration1`` and ``b`` = ``concentration0``.
    """
    return torch.log(r) + torch.log(b) - torch.log(r + b) + _log_beta(r, b)


# ---------------------------------------------------------------- standard deviation

# Var / mean^2 = expm1(D), D = sum_k f(1 + k) - f(1 + b + k) with
# f(x) = -log1p(-(c / (x + c))^2), the second differences of lgamma with step c at 1 and
# 1 + b. Each difference is log1p of a product of positive factors, so D keeps its
# accuracy as b or c vanishes, where the second differences would cancel. Up to
# c = _SD_SERIES_UPTO: _SD_DIRECT terms, then sum_j c^2j (zeta(2j, X) - zeta(2j, X + b)) / j,
# X = 1 + N + c, with (c / X)^2 <= 0.024: _SD_POWERS powers reach 1e-16 of the first.
_SD_SERIES_UPTO = 2.0
_SD_DIRECT = 10
_SD_POWERS = 10


def _power_difference(n: int, x: Tensor, ratio: Tensor) -> Tensor:
    """Return ``x^-n - (x + b)^-n = x^-n * -expm1(-n log1p(b/x))``, ``ratio = b/x``."""
    return x ** (-n) * -_math.expm1(-n * _math.log1p(ratio))


def _hurwitz_zeta_difference(s: int, x: Tensor, b: Tensor) -> Tensor:
    """Return ``zeta(s, x) - zeta(s, x + b)`` for ``x >= 11``, ``b > 0``.

    Euler-Maclaurin for each, the two expansions subtracted power by power with
    :func:`_power_difference`, so that nothing cancels when ``b`` is small.
    """
    ratio = b / x
    out = _power_difference(s - 1, x, ratio) / (s - 1) + 0.5 * _power_difference(s, x, ratio)
    rising = float(s)  # s (s + 1) ... (s + 2m - 2)
    for m, coeff in enumerate(_BERNOULLI_OVER_FACTORIAL, start=1):
        out = out + coeff * rising * _power_difference(s + 2 * m - 1, x, ratio)
        rising *= (s + 2 * m - 1) * (s + 2 * m)
    return out


# Above c = 2 and below b = _SD_TAYLOR_BELOW: D in powers of b, whose terms shrink as
# b^n / n, so _SD_TAYLOR_TERMS of them reach 1e-17. The Hurwitz zeta functions start
# _SD_SHIFT terms on, at 1 + c + 8 >= 11, where Euler-Maclaurin holds.
_SD_TAYLOR_BELOW = 0.1
_SD_TAYLOR_TERMS = 16
_SD_SHIFT = 8


def _hurwitz_zeta_from_three(s: int, x: Tensor) -> Tensor:
    """Return ``zeta(s, x)``, ``x >= 3``: ``_SD_SHIFT`` terms, then Euler-Maclaurin."""
    out = _hurwitz_zeta(s, x + _SD_SHIFT)
    for k in range(_SD_SHIFT):
        out = out + (x + k) ** (-s)
    return out


def _log_variance_ratio_small_b(b: Tensor, c: Tensor) -> Tensor:
    """Return ``D = g(0) - g(b)`` in powers of ``b``, ``c > 2``, ``b <= 0.1``.

    ``g(x) = lgamma(1 + x + 2c) - 2 lgamma(1 + x + c) + lgamma(1 + x)``, so
    ``D = -b g'(0) - sum_{n>=2} (-b)^n / n * z_n`` with
    ``z_n = zeta(n) - 2 zeta(n, 1 + c) + zeta(n, 1 + 2c)`` and
    ``g'(0) = psi(1 + 2c) - 2 psi(1 + c) - gamma``. ``D`` vanishes with ``b``, where the
    logs of the moments would cancel; each term of the series keeps its sign.
    """
    first = _math.digamma(1 + 2 * c) - 2 * _math.digamma(1 + c) - _EULER_GAMMA
    total = -b * first
    power = -b
    for n in range(2, _SD_TAYLOR_TERMS + 1):
        power = power * -b
        bracket = (
            _math._zeta(n)
            - 2 * _hurwitz_zeta_from_three(n, 1 + c)
            + _hurwitz_zeta_from_three(n, 1 + 2 * c)
        )
        total = total - power * bracket / n
    return total


def _log_variance_ratio(b: Tensor, c: Tensor) -> Tensor:
    """Return ``D = log(E[Y^2] / mean^2)`` on the branch that keeps its accuracy.

    Up to ``c = 2``, the series of positive terms; above it, the logs of the moments,
    or below ``b = 0.1``, where those cancel, the powers of ``b``.
    """
    series_at = c <= _SD_SERIES_UPTO
    cs = torch.where(series_at, c, torch.ones_like(c))
    total = torch.zeros_like(b)
    for k in range(_SD_DIRECT):
        x = 1.0 + k
        u1, u2 = cs / (x + cs), cs / (x + b + cs)
        ratio = cs * b * (u1 + u2) * (x + cs) / ((x + b + cs) * x * (x + 2 * cs))
        total = total + _math.log1p(ratio)
    tail_at = 1.0 + _SD_DIRECT + cs
    c2, power = cs * cs, torch.ones_like(cs)
    for j in range(1, _SD_POWERS + 1):
        power = power * c2
        total = total + power * _hurwitz_zeta_difference(2 * j, tail_at, b) / j
    taylor_at = ~series_at & (b <= _SD_TAYLOR_BELOW)
    direct_at = ~series_at & ~taylor_at
    big_c = torch.full_like(c, 2 * _SD_SERIES_UPTO)
    ct = torch.where(taylor_at, c, big_c)
    bt = torch.where(taylor_at, b, torch.full_like(b, _SD_TAYLOR_BELOW))
    taylor = _log_variance_ratio_small_b(bt, ct)
    cd = torch.where(direct_at, c, big_c)
    bd = torch.where(direct_at, b, torch.ones_like(b))
    direct = _log_moment(bd, 2 * cd) - 2 * _log_moment(bd, cd)
    return torch.where(series_at, total, torch.where(taylor_at, taylor, direct))


# ---------------------------------------------------------------- tails

# From concentration0 = _GAMMA_FROM (and 1/concentration1 small enough against it, see
# _expansion_valid), the tails in w = -log(1 - u) as the expansion of _gamma_expansion.
_GAMMA_FROM = 10.0


def _expansion_valid(b: Tensor, c: Tensor, log_v: Tensor) -> Tensor:
    """Where the expansion in ``1/b`` converges fast: ``b >= 10``, ``c <= b^(2/3)``.

    Its terms shrink as ``c (c + 2k)^2 / (24 b^2 k)`` for large ``c``, so ``c`` must
    stay below ``b^(2/3)``; and it is a series in ``L/b = -log v``, so ``log v >= -1``,
    as for the Dagum head (design 0031, D5). ``v`` is ``(1 - l)^(1/b)`` for the tails
    and ``1 - k^a`` for the excess; beyond, the beta series converges fast.
    """
    return (b >= _GAMMA_FROM) & (c <= b ** (2.0 / 3.0)) & (log_v >= _GAMMA_LOG_V_MIN)


class IndependentKumaraswamy(DistributionHead):
    r"""Kumaraswamy distribution head for targets in the unit interval.

    Maps the network output to the two shapes of an independent Kumaraswamy
    distribution for every element of the target. It covers the shapes of the beta
    distribution (proportions, rates, shares) with a closed-form cdf and quantile
    function, so quantiles and samples need no root finding.

    Read more in the :ref:`User Guide <heads-kumaraswamy>`.

    Parameters
    ----------
    event_shape : int or tuple of int, default=()
        Shape of one target. ``()`` means one scalar target per sample.
    min_positive : float, default=1e-6
        Floor of ``concentration1`` and ``concentration0``.

    Attributes
    ----------
    input_size : int
        Number of raw features the head expects, ``2 * prod(event_shape)``.

    Raises
    ------
    ValueError
        If ``event_shape`` or ``min_positive`` is invalid.

    See Also
    --------
    IndependentBeta : The beta distribution, with a conjugate KL divergence; its
        quantiles need root finding.

    Notes
    -----
    The support is :math:`0 < y < 1`. The cdf and density of one element are

    .. math::

        F(y) = 1 - (1 - y^a)^b, \qquad p(y) = a b \, y^{a - 1} (1 - y^a)^{b - 1},

    with :math:`a` = ``concentration1`` and :math:`b` = ``concentration0``, both
    ``"positive_exp"`` with no role, as in :class:`torch.distributions.Kumaraswamy`;
    raw outputs of 0 give the uniform distribution. The head has no standardisation.
    :math:`\log(1 - y^a)` is ``log1mexp(a log y)``, so the density and both tails of the
    cdf keep their relative accuracy. Quantiles are closed form,
    :math:`(1 - (1 - q)^{1/b})^{1/a}`, from :math:`\log(1 - q)` in Python; samples are
    the quantiles of uniform draws, so ``rsample`` is available.

    With :math:`c = 1/a`, :math:`E[Y^r] = \Gamma(1 + r c) \Gamma(1 + b) /
    \Gamma(1 + b + r c)`, written with :math:`\log B` centred by Stirling's formula. The
    standard deviation is :math:`\mathrm{mean} \sqrt{\mathrm{expm1}(D)}`, :math:`D` the
    difference of the second differences of :math:`\log \Gamma` with step :math:`c` at 1
    and at :math:`1 + b`: up to :math:`c = 2` (``concentration1`` from 1/2) a sum of
    positive terms, above it the difference of the logs of the moments, or below
    ``concentration0 = 0.1``, where those would cancel, a series in powers of
    :math:`b`. So it keeps its accuracy as :math:`b` or :math:`c` vanishes.

    :meth:`~kleros.layers.DistributionHead.entropy` is
    :math:`1 - 1/b + (1 - c)(\psi(b + 1) + \gamma) - \log(a b)` [2]_.

    :meth:`~kleros.layers.DistributionHead.expected_excess` over :math:`0 < k < 1` is
    one positive term, :math:`\mathrm{mean} \cdot I_{1 - k^a}(b + 1, c)`, and the tail
    means at level :math:`\ell` are

    .. math::

        \mathrm{mean} \, \frac{I_v(b, 1 + c)}{1 - \ell}, \qquad
        \mathrm{mean} \, \frac{I_{1 - v}(1 + c, b)}{\ell}, \qquad
        v = (1 - \ell)^{1/b},

    with :math:`I` the regularised incomplete beta function by its positive series in
    log space, on the side where it converges. From ``concentration0 = 10``, where the
    series would need about :math:`b` terms, while :math:`c \le b^{2/3}` and
    :math:`-\log v \le 1` (for the excess, :math:`-\log(1 - k^a) \le 1`), the same
    integrals in :math:`w = -\log(1 - u)` are an expansion in incomplete gamma
    functions, as for :class:`IndependentDagum`: a series in :math:`-\log v` that
    converges only below :math:`2\pi`, so the beta series, fast there, serves beyond
    (design 0031, D5).

    Over ``concentration1`` and ``concentration0`` from 0.01 to 1e4 and levels from
    1e-6 to :math:`1 - 10^{-6}`, the mean and the standard deviation are within 5e-12
    (float64) and 2e-5 (float32) of the value, the entropy within 2e-15 and 4e-6
    (relative to :math:`\max(1, |H|)`), the tail means within 1e-11 and 6e-5, and the
    excess at the quantiles within 3e-11 and 1e-4 (float32: ``concentration1`` up to
    100), and the same below them, where :math:`F(k)` under the dtype's eps leaves
    :math:`\mathrm{mean} - k`. Above it the float32 excess loses up to
    ``4e-6 * concentration1``: with :math:`c` small and :math:`1 - k^a` near 1,
    :math:`I` is the complement of a value near 1.

    The evaluation (:ref:`evaluation`) rates the head stable to raw outputs of scale 10:
    at scale 30, one row in a thousand has a gradient that is not finite, where
    ``concentration0`` reaches 1e34 and ``concentration1`` its floor. The gradient of
    the log density with respect to ``concentration1`` is about :math:`b / a` there,
    beyond the range of float32; the loss itself stays finite.

    The head has no closed-form KL divergence. Its CRPS has a closed form through the
    excess and the means of the minimum and maximum of two draws, but in float32 its
    error grows with ``concentration1`` (2.7e-3 at 1e4), so it is not implemented, by
    decision (``SPEC.md`` §9.5), and ``crps`` raises ``NotImplementedError``.

    References
    ----------
    .. [1] Kumaraswamy, P. (1980). A generalized probability density function for
       double-bounded random processes. *Journal of Hydrology* 46(1–2), 79–88.
       :doi:`10.1016/0022-1694(80)90036-0`
    .. [2] Jones, M. C. (2009). Kumaraswamy's distribution: a beta-type distribution
       with some tractability advantages. *Statistical Methodology* 6(1), 70–81.
       :doi:`10.1016/j.stamet.2008.04.001`

    Examples
    --------
    >>> import torch
    >>> import kleros
    >>> head = kleros.layers.IndependentKumaraswamy(event_shape=1)
    >>> head.input_size
    2
    >>> # raw 0: the uniform distribution
    >>> params = head(torch.zeros(3, head.input_size))
    >>> head.quantiles(params, (0.1, 0.5, 0.9))[0]
    tensor([[0.1000, 0.5000, 0.9000]])
    >>> head.mean(params)[0]
    tensor([0.5000])
    """

    has_entropy = True
    has_cvar = True
    has_rsample = True

    def __init__(
        self, *, event_shape: int | Sequence[int] = (), min_positive: float = 1e-6
    ) -> None:
        super().__init__(event_shape=event_shape, min_positive=min_positive)

    def param_specs(self) -> dict[str, ParamSpec]:
        """Declare ``concentration1`` and ``concentration0``, of shape ``event_shape``.

        Both are unitless and use the log link ``"positive_exp"``, with no role, so the
        head has no standardisation; raw 0 gives the uniform distribution.

        Returns
        -------
        dict of str to ParamSpec
            The two distribution parameters, in raw-layout order.

        See Also
        --------
        DistributionHead.param_specs : The contract of this method.

        Examples
        --------
        >>> import kleros
        >>> list(kleros.layers.IndependentKumaraswamy().param_specs())
        ['concentration1', 'concentration0']
        """
        e = self.event_shape
        return {
            "concentration1": ParamSpec(e, "positive_exp"),
            "concentration0": ParamSpec(e, "positive_exp"),
        }

    def _in_support(self, y: Tensor) -> Tensor:
        return torch.isfinite(y) & (y > 0) & (y < 1)

    def _log_y(self, y: Tensor) -> tuple[Tensor, Tensor]:
        """Return ``log y`` for ``y`` in ``(0, 1)``, a stand-in ``1/2`` elsewhere."""
        inside = (y > 0) & (y < 1)
        return torch.log(torch.where(inside, y, torch.full_like(y, 0.5))), inside

    def _log_prob(self, p: Params, y: Tensor) -> Tensor:
        a, b = p["concentration1"], p["concentration0"]
        log_y, inside = self._log_y(y)
        lp = torch.log(a) + torch.log(b) + (a - 1) * log_y + (b - 1) * _math.log1mexp(a * log_y)
        return torch.where(inside, lp, torch.full_like(lp, -torch.inf))

    def _cdf(self, p: Params, y: Tensor) -> Tensor:
        a, b = p["concentration1"], p["concentration0"]
        log_y, inside = self._log_y(y)
        c = -_math.expm1(b * _math.log1mexp(a * log_y))
        return torch.where(inside, c, torch.where(y >= 1, torch.ones_like(c), torch.zeros_like(c)))

    def _mean(self, p: Params) -> Tensor:
        b, c = p["concentration0"], 1 / p["concentration1"]
        return torch.exp(_log_moment(b, c))

    def _stddev(self, p: Params) -> Tensor:
        b, c = p["concentration0"], 1 / p["concentration1"]
        return self._mean(p) * torch.sqrt(_math.expm1(_log_variance_ratio(b, c)))

    def _entropy(self, p: Params) -> Tensor:
        a, b = p["concentration1"], p["concentration0"]
        harmonic = _math.digamma(b + 1) + _EULER_GAMMA
        return 1 - 1 / b + (1 - 1 / a) * harmonic - torch.log(a) - torch.log(b)

    def _integrals(
        self, p: Params, log_v: Tensor, log_w: Tensor, big_l: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Return the logs of ``int_l^1 Q`` and ``int_0^l Q`` for ``l = 1 - v^b``.

        From ``log v``, ``log w = log(1 - v)`` and ``L = -log(1 - l) = -b log v``.
        """
        b, c = p["concentration0"], 1 / p["concentration1"]
        big = _expansion_valid(b, c, log_v)
        one = torch.ones_like(b)
        # Each branch gets parameters on its own side, so that neither reaches a gradient.
        bs, cs = torch.where(big, one, b), torch.where(big, one, c)
        half = torch.full_like(log_v, -math.log(2.0))
        lv, lw = torch.where(big, half, log_v), torch.where(big, half, log_w)
        upper_i, lower_i = _beta_tails(bs, 1 + cs, _log_beta(bs, 1 + cs), lv, lw)
        log_mean = _log_moment(bs, cs)
        bg = torch.where(big, b, torch.full_like(b, _GAMMA_FROM))
        cg = torch.where(big, c, one)
        # (-expm1(-w/b))^c e^-w = g(w/b) e^(-w (1 + c/(2b))) with sigma = c.
        upper_g, lower_g = _gamma_expansion(bg, cg, cg / 2, torch.where(big, big_l, one))
        upper = torch.where(big, upper_g, log_mean + upper_i)
        lower = torch.where(big, lower_g, log_mean + lower_i)
        return upper, lower

    def _expected_excess(self, p: Params, k: Tensor) -> Tensor:
        # mean * I_{1-k^a}(b + 1, c), one positive term (design 0031, D5); k <= 0:
        # mean - k; k >= 1: 0.
        a, b = p["concentration1"], p["concentration0"]
        c = 1 / a
        log_k, inside = self._log_y(k)
        log_ka = a * log_k  # log(k^a); log(1 - k^a) = log1mexp
        log_x = _math.log1mexp(log_ka)
        big = _expansion_valid(b, c, log_x)
        one = torch.ones_like(b)
        bs, cs = torch.where(big, one, b), torch.where(big, one, c)
        half = torch.full_like(log_x, -math.log(2.0))
        lx, lk = torch.where(big, half, log_x), torch.where(big, half, log_ka)
        log_i, _ = _beta_tails(bs + 1, cs, _log_beta(bs + 1, cs), lx, lk)
        series = _log_moment(bs, cs) + log_i
        # In t = -b log(1 - s), s = y^a: (c/b) times the integral above T = -b log(1 - k^a)
        # of g(t/b) e^(-t (1 + (c + 1)/(2b))) with sigma = c - 1.
        bg = torch.where(big, b, torch.full_like(b, _GAMMA_FROM))
        cg = torch.where(big, c, one)
        big_t = torch.where(big, -bg * log_x, one)
        above, _ = _gamma_expansion(bg, cg - 1, (cg + 1) / 2, big_t)
        expansion = torch.log(cg) - torch.log(bg) + above
        out = torch.exp(torch.where(big, expansion, series))
        mean = self._mean(p)
        # Below F(k) ~ b k^a = eps the excess is mean - k to the dtype's precision, as the
        # rest, int_0^k F <= k F(k), is. There T = b k^a can fall below the smallest normal
        # float, which the expansion floors, and tiny^c with c = 1/a small is far from 0
        # (0.17 in float32 at a = 50): the expansion would lose a sixth of the excess.
        negligible = log_ka + torch.log(b) < math.log(torch.finfo(k.dtype).eps)
        out = torch.where(inside & ~negligible, out, mean - k)
        return torch.where(k < 1, out, torch.zeros_like(out))

    def _tail_means(self, p: Params, levels: list[float], upper: bool) -> Tensor:
        b = p["concentration0"]
        out = []
        for level in levels:
            log_s = math.log1p(-level)  # log(1 - l)
            log_v = log_s / b
            log_w = _math.log1mexp(log_v)
            hi, lo = self._integrals(p, log_v, log_w, torch.full_like(b, -log_s))
            if upper:
                out.append(torch.exp(hi - log_s))
            else:
                out.append(torch.exp(lo - math.log(level)))
        return torch.stack(out, -1)

    def _from_log_survival(self, p: Params, log_s: Tensor) -> Tensor:
        """Return the quantile at ``1 - q = e^log_s``, ``exp(log1mexp(log_s/b) / a)``."""
        log_y = _math.log1mexp(log_s / p["concentration0"]) / p["concentration1"]
        return torch.exp(log_y)

    def _quantiles(self, p: Params, levels: list[float]) -> Tensor:
        like = p["concentration1"]
        log_s = torch.tensor([math.log1p(-q) for q in levels], dtype=like.dtype, device=like.device)
        return self._from_log_survival({k: v[..., None] for k, v in p.items()}, log_s)

    def _safe_value(self, p: Params) -> Tensor:
        # The median, inside (0, 1) for every distribution parameter.
        y = self._from_log_survival(p, torch.full_like(p["concentration1"], -math.log(2.0)))
        return _math.clamp_open_unit(y)

    def _draw_noise(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        device: torch.device,
        generator: torch.Generator | None,
    ) -> Noise:
        # log(1 - u) for a uniform u, the log survival level that the quantile takes.
        return torch.log(_math.open_uniform(shape, dtype, device, generator))

    def _transform_noise(self, p: Params, noise: Noise) -> Tensor:
        assert isinstance(noise, Tensor)
        return self._from_log_survival(p, noise)

    def _to_support(self, y: Tensor) -> Tensor:
        # The open unit interval: draws that round to 0 or 1 stay inside.
        return _math.clamp_open_unit(y)

    def _to_torch(self, p: Params) -> torch.distributions.Distribution:
        return torch.distributions.Kumaraswamy(
            p["concentration1"], p["concentration0"], validate_args=False
        )
