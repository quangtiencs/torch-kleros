"""Student's t distribution head."""

import functools
import math
from collections.abc import Sequence

import torch
from torch import Tensor

from kleros import _math
from kleros._typing import Noise, Params
from kleros.layers.heads._location_scale import _LocationScaleHead

__all__ = ["IndependentStudentT"]


def standard_cdf(z: Tensor, df: float) -> Tensor:
    """Return the cdf of the standard Student's t with ``df`` degrees of freedom.

    The tail ``exp(standard_log_tail(|z|))``, mirrored above 0, where it comes from the
    Chebyshev form (float32 up to ``df`` of about 1900, float64 up to about 270) or, in
    float32, from Hill's transform: it keeps the relative accuracy of the lower tail and
    never forms ``z^2``. Elsewhere the incomplete beta function, whose ``1 - I`` cancels
    in float64 only far below the float64 rounding of the cdf. The float32 series alone
    lost 4e-6 to that cancellation for large ``df`` (3.8e-6 instead of 2e-31 at
    ``z = -12``, ``df = 1000``).
    """
    chebyshev = _math.student_t_cdf_chebyshev(df, z.dtype) is not None
    if chebyshev or (z.dtype != torch.float64 and df >= HILL_DF):
        tail = torch.exp(standard_log_tail(z.abs(), df))
        return torch.where(z > 0, 1 - tail, tail)
    # x = df / (df + z^2) and 1 - x, each without cancellation or overflow of z^2.
    z2 = z * z
    x = 1 / (1 + z2 / df)
    y = 1 / (1 + df / z2)
    half = torch.full_like(z, 0.5)
    tail = 0.5 * _math.betainc(torch.full_like(z, df / 2), half, x, y, series_only=True)
    return torch.where(z > 0, 1 - tail, tail)


# From this df on, the tail at t^2 < df comes from Hill's normal transform: there the
# series of betainc needs its symmetry, 1 - I, which cancels once the tail is small.
HILL_DF = 10.0


def _hill_log_tail(t: Tensor, df: float | Tensor) -> Tensor:
    """Return ``log P(T > t)`` by Hill's transform to a normal score (ACM 395).

    Relative error of the tail below 6e-8 for ``df >= 10`` and ``t^2 <= df``.
    """
    a = df - 0.5
    b = 48.0 * a * a
    y = a * torch.log1p(t * t / df)
    poly = ((((-0.4 * y - 3.3) * y - 24.0) * y - 85.5) / (0.8 * y * y + 100.0 + b) + y + 3.0) / b
    z = (poly + 1.0) * torch.sqrt(y.clamp(min=torch.finfo(t.dtype).tiny))
    return _math.log_ndtr_safe(-z)


def standard_log_tail(t: Tensor, df: float) -> Tensor:
    """Return ``log P(T > t)`` for ``t >= 0``, with relative accuracy far in the tail.

    Where :func:`_math.student_t_cdf_chebyshev` has coefficients for ``df`` and the dtype
    (float32 up to ``df`` of about 1900, float64 up to about 270): the Chebyshev form
    (:func:`_math.student_t_log_tail_cheb`), which never underflows (design 0023, D2).
    Otherwise, below ``HILL_DF``: the series of betainc, floored at the smallest normal
    float. From ``HILL_DF`` on: Hill's transform at ``t^2 < df`` and the series without its
    symmetry, in log space, beyond; neither underflows. Each branch gets a harmless input
    elsewhere, so that its gradient never enters the sum. ONNX-safe.
    """
    coeffs = _math.student_t_cdf_chebyshev(df, t.dtype)
    if coeffs is not None:
        return _math.student_t_log_tail_cheb(t, df, coeffs)
    if df < HILL_DF:
        return torch.log(_series_tail(t, df).clamp(min=torch.finfo(t.dtype).tiny))
    half = torch.full_like(t, 0.5)
    a = torch.full_like(t, df / 2)
    root = math.sqrt(df)
    inner = t < root
    t_in = torch.where(inner, t, torch.zeros_like(t))
    t_out = torch.where(inner, torch.full_like(t, root), t)
    x = 1 / (1 + t_out * t_out / df)
    y = 1 / (1 + df / (t_out * t_out))
    series = _math.log_betainc_lower(a, half, x, y) + math.log(0.5)
    return torch.where(inner, _hill_log_tail(t_in, df), series)


def _series_tail(t: Tensor, df: float) -> Tensor:
    """Return ``P(T > t)`` from the series of betainc, with its symmetry at ``t^2 < df``."""
    x = 1 / (1 + t * t / df)
    y = 1 / (1 + df / (t * t))
    return 0.5 * _math.betainc(
        torch.full_like(t, df / 2), torch.full_like(t, 0.5), x, y, series_only=True
    )


def standard_tail(t: Tensor, df: float) -> Tensor:
    """Return ``P(T > t)`` for ``t >= 0``, with relative accuracy far in the tail.

    See :func:`standard_log_tail`: its Chebyshev form wherever it has coefficients, 100
    times faster than the series (design 0023, D2); elsewhere, below ``HILL_DF``, the
    series of betainc alone, which does not floor the tail at the smallest normal float.
    """
    if df < HILL_DF and _math.student_t_cdf_chebyshev(df, t.dtype) is None:
        return _series_tail(t, df)
    return torch.exp(standard_log_tail(t, df))


STUDENT_T_SCORE_STEPS = 8
# Newton steps on the Chebyshev tail: 4 reach its accuracy from the start below; 6 and 8
# change nothing (design 0023, D2).
STUDENT_T_CHEB_SCORE_STEPS = 4
# Below this |z| the CRPS takes 2 F(z) - 1 from its series: the incomplete beta function
# has no finite gradient at z = 0, where a masked target sits.
_CRPS_SERIES = 1e-3


def crps_constants(df: float) -> tuple[float | None, float]:
    """Return ``K1`` and ``K0`` of the CRPS, ``|z| (2 F(|z|) - 1) + K1 expm1(...) + K0``.

    ``K1 = 2 df c / (df - 1)`` with ``c`` the density at 0, and ``K0`` the score at
    ``z = 0``, ``K1 (1 - B(1/2, df - 1/2) / B(1/2, df / 2))``. Both have a removable
    singularity at ``df = 1``, where ``K1`` is ``None`` and ``K0`` is ``2 log 2 / pi``.
    """
    log_c = math.lgamma((df + 1) / 2) - math.lgamma(df / 2) - 0.5 * math.log(df * math.pi)
    if abs(df - 1) < 1e-8:
        return None, 2 * df * math.exp(log_c) * math.log(2.0)
    k1 = 2 * df * math.exp(log_c) / (df - 1)
    log_ratio = (
        math.lgamma(df - 0.5) + math.lgamma((df + 1) / 2) - math.lgamma(df) - math.lgamma(df / 2)
    )
    return k1, -k1 * math.expm1(log_ratio)


def standard_from_log_tail(log_tail: Tensor, df: float) -> Tensor:
    """Return ``t >= 0`` with ``log P(T > t) = log_tail``, by safeguarded Newton.

    Newton runs on ``u = asinh t``, which is linear near the median and logarithmic in the
    tail, over ``[0, asinh(max float)]``. The power-law bound
    ``P(T > t) <= c t^-df`` overshoots when ``df`` is large, so for ``df > 1/2`` the start
    also tries the inverse of the leading term of Hill's transform,
    ``sqrt(df expm1(z^2 / (df - 1/2)))`` with ``z`` the normal quantile: it takes the
    smaller of the two, and at least ``z``. The tail comes from :func:`standard_log_tail`;
    the slope is ``cosh(u) f(t) / P(T > t)``, formed without ``t^2``. With the Chebyshev
    tail, which is cheap and never underflows, four steps reach its accuracy (design 0023,
    D2); with the series of betainc, eight.
    """
    info = torch.finfo(log_tail.dtype)
    log_norm = math.lgamma((df + 1) / 2) - math.lgamma(df / 2) - 0.5 * math.log(df * math.pi)
    log_c = log_norm + (df - 1) / 2 * math.log(df)
    lo = torch.zeros_like(log_tail)
    hi = torch.full_like(log_tail, math.log(info.max) + math.log(2.0))
    lt = log_tail.clamp(max=math.log(0.5))
    z = -_math.ndtri_log(lt, _math.log1mexp(lt))
    guess = torch.exp(((log_c - lt) / df).clamp(max=math.log(info.max) / 2))
    if df > 0.5:
        arg = (z * z / (df - 0.5)).clamp(max=math.log(info.max) / 2)
        guess = torch.minimum(guess, math.sqrt(df) * torch.sqrt(_math.expm1(arg)))
    start = torch.asinh(torch.maximum(z, guess * (lt < math.log(0.05))))
    cheb = _math.student_t_cdf_chebyshev(df, log_tail.dtype) is not None
    steps = STUDENT_T_CHEB_SCORE_STEPS if cheb else STUDENT_T_SCORE_STEPS

    def fn(u: Tensor) -> tuple[Tensor, Tensor]:
        t = torch.sinh(u)
        log_tail_u = standard_log_tail(t, df)
        log_w, _ = _math.student_t_log_w(t, df)
        # log cosh(u), without the overflow of cosh
        log_cosh = u.abs() + _math.log1p(torch.exp(-2 * u.abs())) - math.log(2.0)
        log_df = log_cosh + log_norm + (df + 1) / 2 * log_w
        return log_tail - log_tail_u, torch.exp(log_df - log_tail_u)

    return torch.sinh(_math.newton_bisect(fn, lo, hi, start, steps))


class IndependentStudentT(_LocationScaleHead):
    r"""Student's t distribution head with fixed degrees of freedom.

    Maps the network output to the location and scale of an independent Student's t
    distribution for every element of the target. Its heavy tails make the fit robust to
    outliers: one wild target moves the fit far less than under a normal head.

    Read more in the :ref:`User Guide <heads-student-t>`.

    Parameters
    ----------
    df : float
        Degrees of freedom :math:`\nu > 0`. Fixed, not learned.
    event_shape : int or tuple of int, default=()
        Shape of one target. ``()`` means one scalar target per sample.
    target_loc, target_scale : float or Tensor of shape event_shape, default=None
        Standardisation statistics. ``None`` means 0 and 1. See
        :meth:`~kleros.layers.DistributionHead.estimate_target_stats_`.
    min_positive : float, default=1e-6
        Floor of ``scale``, relative to ``target_scale``.

    Attributes
    ----------
    df : float
        Degrees of freedom.
    input_size : int
        Number of raw features the head expects, ``2 * prod(event_shape)``.

    Raises
    ------
    ValueError
        If ``df <= 0`` or is not finite, or another argument is invalid.

    See Also
    --------
    IndependentNormal : Lighter tails; the limit as ``df`` goes to infinity.
    IndependentLaplace : Exponential tails, a sharp peak at the median.

    Notes
    -----
    The density of one element is

    .. math::

        p(y) = \frac{\Gamma(\frac{\nu + 1}{2})}
                    {\Gamma(\frac{\nu}{2}) \sqrt{\nu \pi} \, \sigma}
               \left(1 + \frac{1}{\nu}
               \left(\frac{y - \mu}{\sigma}\right)^2\right)^{-\frac{\nu + 1}{2}}

    with :math:`\mu` = ``loc`` (``"real"``, role ``"location"``) and :math:`\sigma` =
    ``scale`` (``"positive"``, role ``"scale"``). The mean ``loc`` exists for
    :math:`\nu > 1` and the standard deviation :math:`\sigma \sqrt{\nu / (\nu - 2)}` for
    :math:`\nu > 2`; otherwise they raise ``ValueError`` and are not served. Quantiles
    are closed form, ``loc + scale * t_q``, with ``t_q`` computed once in Python by
    bisection on a float64 cdf (relative error below 1e-12 at every level), so exported
    graphs contain only arithmetic. The cdf is the tail beyond :math:`|z|`, mirrored
    above the median, from the ONNX-safe Chebyshev form of design 0021 where it has
    coefficients (float32 up to ``df`` of about 1900, float64 up to about 270) and, beyond,
    from Hill's transform in float32 and the incomplete beta function
    :math:`\tfrac12 I_x(\nu/2, \tfrac12)`, :math:`x = \nu / (\nu + z^2)`, in float64.
    Absolute error below 6e-7 in float32 and 1e-13 in float64; the float32 lower tail
    keeps a relative accuracy of 3e-5. No extra is needed.
    ``rsample`` is available. ``df`` is fixed: a learned ``df`` would need the gradient of
    the incomplete beta function with respect to ``df``.

    :meth:`~kleros.layers.DistributionHead.crps` has a closed form for
    :math:`\nu > \tfrac12`:

    .. math::

        \mathrm{CRPS} = \sigma \left( z \, (2 T(z) - 1)
            + \frac{2 \, t(z) \, (\nu + z^2)}{\nu - 1}
            - \frac{2 \sqrt{\nu} \, B(\tfrac12, \nu - \tfrac12)}
                   {(\nu - 1) \, B(\tfrac12, \tfrac{\nu}{2})^2} \right)

    with :math:`T` and :math:`t` the standard cdf and density [1]_. The source states it
    for :math:`\nu > 1`; it continues to :math:`\tfrac12 < \nu \le 1`, where the mean
    does not exist but the score does, with the Cauchy score as its limit at
    :math:`\nu = 1`. The library writes the last two terms as one ``expm1``, so that
    nothing cancels near 1. For :math:`\nu \le \tfrac12` the score is infinite and
    ``crps`` raises ``ValueError``. :class:`~kleros.losses.CRPSLoss` trains the head with
    it. The score costs one incomplete beta function per element, from its Chebyshev
    form: with its gradient, 0.65 ms for 4000 elements on one thread, about 4 times the
    likelihood.

    :meth:`~kleros.layers.DistributionHead.entropy` is :math:`\log \sigma + H(\nu)`, with
    :math:`H(\nu) = \frac{\nu + 1}{2} (\psi(\frac{\nu + 1}{2}) - \psi(\frac{\nu}{2}))
    + \log(\sqrt{\nu} B(\frac{\nu}{2}, \frac{1}{2}))` computed once in Python, accurate to
    5e-15 for every ``df``. For ``df > 1`` the conditional values at risk are
    :math:`\mu + \sigma \frac{\nu + z_\alpha^2}{\nu - 1} f(z_\alpha) / (1 - \alpha)` above
    and the same with :math:`-` and :math:`/ \alpha` below, and the excess over :math:`k` is
    :math:`\sigma (\frac{\nu + z^2}{\nu - 1} f(z) - z \bar F(z))`, whose terms cancel by a
    factor of at most ``df``; for ``df <= 1`` they are infinite and raise ``ValueError``.

    References
    ----------
    .. [1] Jordan, A., Krueger, F. and Lerch, S. (2019). Evaluating probabilistic
       forecasts with scoringRules. Journal of Statistical Software, 90(12), 1-37.
       :doi:`10.18637/jss.v090.i12`

    Examples
    --------
    >>> import torch
    >>> import kleros
    >>> head = kleros.layers.IndependentStudentT(event_shape=1, df=4.0)
    >>> head.input_size
    2
    >>> # raw is unconstrained; the head applies each constraint, e.g. scale > 0
    >>> params = head(torch.zeros(8, head.input_size))
    >>> head.log_prob(params, torch.zeros(8, 1)).shape
    torch.Size([8, 1])
    """

    has_crps = True
    has_entropy = True
    has_cvar = True

    def __init__(
        self,
        *,
        df: float,
        event_shape: int | Sequence[int] = (),
        target_loc: float | Tensor | None = None,
        target_scale: float | Tensor | None = None,
        min_positive: float = 1e-6,
    ) -> None:
        df = float(df)
        if not (math.isfinite(df) and df > 0):
            raise ValueError(f"IndependentStudentT needs a finite df > 0, got df={df!r}")
        self.df = df
        nu = df
        self._log_norm = (
            math.lgamma((nu + 1) / 2) - math.lgamma(nu / 2) - 0.5 * math.log(nu * math.pi)
        )
        self._crps_constants = crps_constants(nu) if nu > 0.5 else None
        self._entropy_constant = _math.student_t_entropy_float(nu)
        super().__init__(
            event_shape=event_shape,
            target_loc=target_loc,
            target_scale=target_scale,
            min_positive=min_positive,
        )

    def _signature_kwargs(self) -> dict[str, object]:
        return {**super()._signature_kwargs(), "df": self.df}

    def supported_summaries(self) -> tuple[str, ...]:
        """Return the non-quantile summaries that exist for this ``df``.

        The mean exists for ``df > 1`` and the standard deviation for ``df > 2``.
        Quantiles and the entropy exist for every ``df``.

        Returns
        -------
        tuple of str
            A subset of ``("mean", "stddev")``, then ``"entropy"``.

        See Also
        --------
        DistributionHead.supported_summaries : The contract of this method.

        Examples
        --------
        >>> import kleros
        >>> kleros.layers.IndependentStudentT(df=1.5).supported_summaries()
        ('mean', 'entropy')
        """
        names = (("mean", self.df > 1), ("stddev", self.df > 2))
        return tuple(name for name, ok in names if ok) + self._entropy_summary()

    def default_summaries(self) -> tuple[str, ...]:
        """Return ``("mean",)``, or nothing when the mean does not exist (``df <= 1``).

        Quantiles stay available as defaults for every ``df``.

        Returns
        -------
        tuple of str
            The summaries that ``export_onnx`` serves by default.

        See Also
        --------
        DistributionHead.default_summaries : The contract of this method.

        Examples
        --------
        >>> import kleros
        >>> kleros.layers.IndependentStudentT(df=1.0).default_summaries()
        ()
        """
        return ("mean",) if self.df > 1 else ()

    def _standard_log_prob(self, z: Tensor) -> Tensor:
        return self._log_norm - (self.df + 1) / 2 * torch.log1p(z * z / self.df)

    def _standard_cdf(self, z: Tensor) -> Tensor:
        return standard_cdf(z, self.df)

    def _standard_quantiles(self, levels: list[float]) -> list[float]:
        return [_math.student_t_ppf(q, self.df) for q in levels]

    def _standard_log_cdf_pair(self, z: Tensor) -> tuple[Tensor, Tensor]:
        # The tail beyond |z| keeps its relative accuracy (standard_log_tail); only where
        # it falls back to the series of betainc below HILL_DF (float64 beyond df = 200)
        # does it underflow at the smallest normal float, which caps the score.
        log_tail = standard_log_tail(z.abs(), self.df)
        body = _math.log1mexp(log_tail)
        negative = z < 0
        return torch.where(negative, log_tail, body), torch.where(negative, body, log_tail)

    def _standard_from_log_pair(self, log_f: Tensor, log_s: Tensor) -> Tensor:
        lower = log_f < log_s
        t = standard_from_log_tail(torch.where(lower, log_f, log_s), self.df)
        return torch.where(lower, -t, t)

    def _stddev(self, p: Params) -> Tensor:
        return p["scale"] * math.sqrt(self.df / (self.df - 2))

    def _crps(self, p: Params, y: Tensor) -> Tensor:
        nu = self.df
        if self._crps_constants is None:
            raise ValueError(
                f"the CRPS of IndependentStudentT is infinite for df <= 1/2, got df={nu!r}; "
                "use df > 1/2, or train with kleros.losses.NLLLoss(head)"
            )
        k1, k0 = self._crps_constants
        scale = p["scale"]
        d = (y - p["loc"]).abs()
        z = d / scale
        # |z| (2 F(|z|) - 1), with 2 F - 1 = 1 - 2 F(-|z|) from the incomplete beta
        # function, and from its series 2 c z (1 - (nu + 1) z^2 / (6 nu)) next to 0.
        small = z < _CRPS_SERIES
        zs = torch.where(small, torch.ones_like(z), z)
        density = math.exp(self._log_norm)
        series = 2 * density * z * (1 - (nu + 1) / (6 * nu) * z * z)
        odd = torch.where(small, series, 1 - 2 * standard_tail(zs, nu))
        # 2 f(z) (nu + z^2) / (nu - 1) minus the same at 0, so that nothing cancels as
        # nu goes to 1: K1 expm1(-(nu - 1) L / 2), whose limit at nu = 1 is -c L.
        log_term = torch.log1p(z * z / nu)
        if k1 is None:
            spread = -nu * density * log_term
        else:
            spread = k1 * torch.expm1(-(nu - 1) / 2 * log_term)
        return d * odd + scale * (spread + k0)

    def _entropy(self, p: Params) -> Tensor:
        return torch.log(p["scale"]) + self._entropy_constant

    def _check_cvar(self) -> None:
        if self.df <= 1:
            raise ValueError(
                f"IndependentStudentT has no mean for df <= 1, got df={self.df!r}, so its "
                "expected excess and conditional values at risk are infinite; use df > 1"
            )

    def _standard_excess(self, z: Tensor) -> Tensor:
        # E[(T - z)+] = max(-z, 0) + g(|z|), g(a) = (nu + a^2) / (nu - 1) f(a) - a P(T > a).
        # The two terms of g cancel by a factor of at most nu (design 0027).
        self._check_cvar()
        nu = self.df
        # |z| as a where, not abs: abs has slope 0 at 0, where the slope is -1/2.
        a = torch.where(z >= 0, z, -z)
        # (nu + a^2) f(a) = c nu (1 + a^2/nu)^(-(nu - 1)/2): no a^2 times an underflowed
        # density, which gives nan in float32 from a = 2e19.
        c = math.exp(self._log_norm)
        spread = c * nu / (nu - 1) * torch.exp(-(nu - 1) / 2 * torch.log1p(a * a / nu))
        # P(T > a) from its series 1/2 - c a (1 - (nu + 1) a^2 / (6 nu)) next to 0, where
        # the incomplete beta function has no finite gradient (as in the CRPS).
        small = a < _CRPS_SERIES
        safe = torch.where(small, torch.ones_like(a), a)
        near = torch.where(small, a, torch.zeros_like(a))  # no inf from a^2 off the branch
        series = 0.5 - c * near * (1 - (nu + 1) / (6 * nu) * near * near)
        tail = torch.where(small, series, standard_tail(safe, nu))
        g = spread - a * tail
        return torch.relu(-z) + g.clamp(min=0)

    def _standard_tail_means(self, levels: list[float], upper: bool) -> list[float]:
        # (nu + z^2) / (nu - 1) f(z) / (1 - q) above, its mirror below: in Python.
        self._check_cvar()
        nu = self.df
        out = []
        for q, z in zip(levels, self._standard_quantiles(levels), strict=True):
            f = math.exp(self._log_norm - (nu + 1) / 2 * math.log1p(z * z / nu))
            c = (nu + z * z) / (nu - 1) * f
            out.append(c / (1 - q) if upper else -c / q)
        return out

    def _draw_noise(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        device: torch.device,
        generator: torch.Generator | None,
    ) -> Noise:
        # t = z / sqrt(chi2_df / df), with chi2_df / df ~ Gamma(df/2, rate=df/2).
        half = torch.tensor(self.df / 2, dtype=dtype, device=device)
        g = torch.distributions.Gamma(half, half).rsample(shape, generator=generator)
        z = torch.randn(shape, dtype=dtype, device=device, generator=generator)
        return z * torch.rsqrt(g)

    def _to_torch(self, p: Params) -> torch.distributions.Distribution:
        return torch.distributions.StudentT(self.df, p["loc"], p["scale"])


@functools.cache
def standard_student_t(df: float) -> IndependentStudentT:
    """Return a shared :class:`IndependentStudentT` with ``df``, for its standard constants."""
    return IndependentStudentT(df=df)
