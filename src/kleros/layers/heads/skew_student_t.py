"""Skew-Student's t distribution head (Fernandez and Steel, 1998)."""

import math
from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor

from kleros import _math
from kleros._typing import Noise, Params
from kleros.layers.heads._base import DistributionHead, ParamSpec
from kleros.layers.heads.student_t import (
    crps_constants,
    standard_from_log_tail,
    standard_log_tail,
    standard_student_t,
    standard_tail,
)

__all__ = ["IndependentSkewStudentT"]

# Below this |x| the CRPS takes 2 T(|x|) - 1 from its series, as IndependentStudentT does:
# the tail has no finite gradient at x = 0, where a masked target sits.
_CRPS_SERIES = 1e-3
# Below this w the expected excess takes A(w) from its power series (30 terms, ratios at
# most 1/4): w P(0 < T < w) - K (1 - ...) halves, and 1/2 - P(T > w) loses digits.
_A_SERIES = 0.5
_A_TERMS = 30
# Beyond |u| = 1e4 sqrt(nu) the density takes log1p(u^2 / nu) from log |u|, formed from
# log |y - loc|, log scale and log asymmetry: u * u overflows float32 from |u| of 1.8e19,
# which an asymmetry far from 1 reaches, where the log density is still small (design 0041).
_LOG_FAR = math.log(1e4)


class IndependentSkewStudentT(DistributionHead):
    r"""Skew-Student's t distribution head with fixed degrees of freedom.

    Maps the network output to the location, scale and asymmetry of an independent
    two-piece Student's t distribution [1]_ for every element of the target. It combines
    heavy tails with learned skewness: ``asymmetry > 1`` gives a heavier right tail,
    ``asymmetry < 1`` a heavier left tail, and ``asymmetry = 1`` recovers
    :class:`IndependentStudentT`.

    Read more in the :ref:`User Guide <heads-skew-student-t>`.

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
        Floor of ``scale`` (relative to ``target_scale``) and of ``asymmetry``.

    Attributes
    ----------
    df : float
        Degrees of freedom.
    input_size : int
        Number of raw features the head expects, ``3 * prod(event_shape)``.

    Raises
    ------
    ValueError
        If ``df <= 0`` or is not finite, or another argument is invalid; from
        :meth:`~kleros.layers.DistributionHead.crps`, if ``df <= 1``.

    See Also
    --------
    IndependentStudentT : The symmetric case, ``asymmetry = 1``.
    IndependentAsymmetricLaplace : Two-piece exponential tails, closed-form quantiles.
    IndependentJohnsonSU : Skewness and tail weight learned separately.

    Notes
    -----
    The density of one element (Fernandez and Steel [1]_) is

    .. math::

        p(y) = \frac{1}{\sigma} \frac{2 \gamma}{1 + \gamma^2}
        \begin{cases}
            t_\nu(z / \gamma) & z \ge 0 \\
            t_\nu(\gamma z) & z < 0
        \end{cases}, \qquad z = \frac{y - \mu}{\sigma}

    with :math:`\mu` = ``loc`` (``"real"``, role ``"location"``), :math:`\sigma` =
    ``scale`` (``"positive"``, role ``"scale"``), :math:`\gamma` = ``asymmetry``
    (``"positive_exp"``, no role), and :math:`t_\nu` the standard Student's t density.
    ``loc`` is the mode and the :math:`p_0`-quantile with
    :math:`p_0 = 1 / (1 + \gamma^2)`, not the median.

    With :math:`M_1 = \mathrm{E}[|T_\nu|] = 2 \nu \, t_\nu(0) / (\nu - 1)` for
    :math:`\nu > 1` and :math:`M_2 = \nu / (\nu - 2)` for :math:`\nu > 2`, the mean is
    :math:`\mu + \sigma M_1 (\gamma - \gamma^{-1})` (exists for :math:`\nu > 1`) and the
    variance is :math:`\sigma^2 ((M_2 - M_1^2)(\gamma - \gamma^{-1})^2 + M_2)` (exists
    for :math:`\nu > 2`), a sum of non-negative terms. Otherwise ``mean`` and ``stddev``
    raise ``ValueError`` and are not served.

    The cdf is :math:`2 p_0 \, T_\nu(\gamma z)` for :math:`z < 0` and
    :math:`1 - 2 (1 - p_0) \, T_\nu(-z / \gamma)` for :math:`z \ge 0`, ONNX-safe: the
    Student's t tail comes from a Chebyshev series fitted once for ``df`` (float32 up to
    ``df`` of about 1900, float64 up to about 270), the incomplete beta function otherwise.
    Quantiles invert the active half-t tail by safeguarded Newton in ``asinh(t)``, four
    steps on the Chebyshev tail and eight on the incomplete beta function (special
    tier), with implicit-function gradients. Samples draw a standard Student's t and a
    uniform side indicator, so ``rsample`` does not exist. ``to_torch`` raises
    ``NotImplementedError``.

    :meth:`~kleros.layers.DistributionHead.crps` has a closed form for ``df > 1``,
    where the mean exists, and raises ``ValueError`` for ``df <= 1``. With
    :math:`z = (y - \mu) / \sigma` and, on the side of ``y``, the half-scale
    :math:`s` (:math:`\gamma` above :math:`\mu`, :math:`1 / \gamma` below), the
    probability :math:`w` of that side and :math:`x = z / s`,

    .. math::

        \mathrm{CRPS} = (y - \mu)(2 F(y) - 1) + \sigma \Bigl(2 s w K_1
            \bigl((1 + x^2 / \nu)^{-(\nu - 1) / 2} - 1\bigr)
            + 2 K_0 \bigl(p_0^2 / \gamma + (1 - p_0)^2 \gamma\bigr)\Bigr)

    with :math:`K_1 = \mathrm{E}|T_\nu|` and :math:`K_0` the score of the standard
    Student's t at its centre, as in :class:`IndependentStudentT`, whose score it
    is at :math:`\gamma = 1`. Only the first term grows with :math:`|y - \mu|`; the
    second, computed with ``expm1`` and ``log1p``, is bounded by :math:`2 s w K_1`,
    and the third is the score at :math:`\mu`. In float32 the error is at most 2e-6
    of the score for ``df`` from 1.5 to 30, :math:`\gamma` from 0.1 to 10 and
    relative spreads down to 1e-6; the score costs about 3.5 times the NLL.

    :meth:`~kleros.layers.DistributionHead.entropy` is
    :math:`\log \sigma + \log((1 + \gamma^2) / (2\gamma)) + H(\nu)`, :math:`H(\nu)`
    the entropy of the standard Student's t, for every ``df``. With
    :math:`c = 2\gamma / (1 + \gamma^2)` and :math:`z = (k - \mu)/\sigma`,
    :meth:`~kleros.layers.DistributionHead.expected_excess` is
    :math:`\sigma c \gamma^2 e(z / \gamma)` for :math:`z \ge 0`, :math:`e` the
    excess of the standard Student's t, and for :math:`z < 0`, with
    :math:`w = -\gamma z`,
    :math:`\sigma c (\gamma^2 M_1 / 2 + w / 2 + A(w) / \gamma^2)`, where
    :math:`A(w) = \int_0^w (w - v) t_\nu(v) dv = w P(0 < T < w) - (M_1/2)
    (1 - (1 + w^2/\nu)^{-(\nu - 1)/2})`, from its power series below
    :math:`w = 1/2`: positive terms, so no tail is the mean minus the other, also where
    :math:`A(w) / \gamma^2` dominates for an asymmetry far from 1. The deficit is the
    same with :math:`\gamma` replaced by :math:`1/\gamma`. ``upper_cvar`` and
    ``lower_cvar`` are the quantile plus the excess over the tail mass (Rockafellar and
    Uryasev). All three need ``df > 1`` and raise ``ValueError`` otherwise.

    References
    ----------
    .. [1] Fernandez, C. and Steel, M. F. J. (1998). On Bayesian modeling of fat tails
       and skewness. *Journal of the American Statistical Association* 93(441), 359-371.
       :doi:`10.1080/01621459.1998.10474117`

    Examples
    --------
    >>> import torch
    >>> import kleros
    >>> head = kleros.layers.IndependentSkewStudentT(event_shape=1, df=4.0)
    >>> head.input_size
    3
    >>> # raw is unconstrained; the head keeps scale > 0 and asymmetry > 0
    >>> params = head(torch.zeros(4, head.input_size))
    >>> sorted(params)
    ['asymmetry', 'loc', 'scale']
    >>> head.log_prob(params, torch.zeros(4, 1)).shape
    torch.Size([4, 1])
    """

    _noise_names = ("u", "t")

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
            raise ValueError(f"IndependentSkewStudentT needs a finite df > 0, got df={df!r}")
        self.df = df
        nu = df
        self._log_norm = (
            math.lgamma((nu + 1) / 2) - math.lgamma(nu / 2) - 0.5 * math.log(nu * math.pi)
        )
        self._m1 = 2 * nu * math.exp(self._log_norm) / (nu - 1) if nu > 1 else math.nan
        self._m2 = nu / (nu - 2) if nu > 2 else math.nan
        self._crps_constants = crps_constants(nu) if nu > 1 else None
        # A(w) = int_0^w (w - v) t(v) dv = f(0) w^2 sum_n b_n w^(2n) / ((2n + 1)(2n + 2)),
        # (1 + v^2/nu)^(-(nu + 1)/2) = sum_n b_n v^(2n): term ratios at most w^2 for nu >= 1.
        coef, b_n = [], 1.0
        for n in range(_A_TERMS):
            coef.append(b_n / ((2 * n + 1) * (2 * n + 2)))
            b_n *= -((nu + 1) / 2 + n) / ((n + 1) * nu)
        self._area_series = tuple(coef)
        super().__init__(
            event_shape=event_shape,
            target_loc=target_loc,
            target_scale=target_scale,
            min_positive=min_positive,
        )

    def _signature_kwargs(self) -> dict[str, object]:
        return {**super()._signature_kwargs(), "df": self.df}

    def param_specs(self) -> dict[str, ParamSpec]:
        """Declare ``loc``, ``scale`` and ``asymmetry``, each of shape ``event_shape``.

        ``asymmetry`` is unitless and spans orders of magnitude, so it uses the log link
        ``"positive_exp"`` and has no role.

        Returns
        -------
        dict of str to ParamSpec
            The three distribution parameters, in raw-layout order.

        See Also
        --------
        DistributionHead.param_specs : The contract of this method.

        Examples
        --------
        >>> import kleros
        >>> head = kleros.layers.IndependentSkewStudentT(df=4.0)
        >>> head.param_specs()["asymmetry"]
        ParamSpec(shape=(), constraint='positive_exp', role=None)
        """
        e = self.event_shape
        return {
            "loc": ParamSpec(e, "real", role="location"),
            "scale": ParamSpec(e, "positive", role="scale"),
            "asymmetry": ParamSpec(e, "positive_exp"),
        }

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
        >>> kleros.layers.IndependentSkewStudentT(df=1.5).supported_summaries()
        ('mean', 'entropy')
        """
        moments = (("mean", self.df > 1), ("stddev", self.df > 2))
        return tuple(name for name, ok in moments if ok) + self._entropy_summary()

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
        >>> kleros.layers.IndependentSkewStudentT(df=1.0).default_summaries()
        ()
        """
        return ("mean",) if self.df > 1 else ()

    @staticmethod
    def _log_p0(log_g: Tensor) -> tuple[Tensor, Tensor]:
        """Return ``log p0`` and ``log(1 - p0)`` with ``p0 = 1 / (1 + g^2)``."""
        return -F.softplus(2 * log_g), -F.softplus(-2 * log_g)

    def _log_prob(self, p: Params, y: Tensor) -> Tensor:
        scale, g = p["scale"], p["asymmetry"]
        log_g = torch.log(g)
        d = y - p["loc"]
        log_scale = torch.log(scale)
        # log |u| = log |z| -+ log g; far from loc, log1p(u^2 / nu) = 2 log |u| - log nu
        # + log1p(nu / u^2), with neither u nor u^2 formed. Safe arguments on both sides,
        # so that no inf of the side not taken reaches the gradient.
        positive = d >= 0
        with torch.no_grad():
            log_abs_u = torch.log(d.abs()) - log_scale + torch.where(positive, -log_g, log_g)
            far = log_abs_u - 0.5 * math.log(self.df) > _LOG_FAR
        d_far = torch.where(far, d, torch.ones_like(d))
        log_u = torch.log(d_far.abs()) - log_scale + torch.where(positive, -log_g, log_g)
        log_u = torch.where(far, log_u, torch.full_like(log_u, _LOG_FAR))
        log_far = 2 * log_u - math.log(self.df) + torch.log1p(self.df * torch.exp(-2 * log_u))
        z = torch.where(far, torch.zeros_like(d), d) / scale
        u = torch.where(positive, z / g, z * g)
        log_kernel = torch.where(far, log_far, torch.log1p(u * u / self.df))
        # log(2 g / (1 + g^2)) = log 2 + log g - softplus(2 log g), safe for all g > 0.
        log_prefactor = math.log(2.0) + log_g - F.softplus(2 * log_g)
        return log_prefactor - log_scale + self._log_norm - (self.df + 1) / 2 * log_kernel

    def _cdf_values(self, loc: Tensor, scale: Tensor, g: Tensor, y: Tensor) -> Tensor:
        log_p0, log_1mp0 = self._log_p0(torch.log(g))
        z = (y - loc) / scale
        # The lower tail in log space keeps its relative accuracy far from loc.
        log_lower = math.log(2.0) + log_p0 + standard_log_tail((-z * g).clamp(min=0.0), self.df)
        lower = torch.exp(log_lower)
        upper = 1 - 2 * torch.exp(log_1mp0) * standard_tail((z / g).clamp(min=0.0), self.df)
        return torch.where(z < 0, lower, upper)

    def _cdf(self, p: Params, y: Tensor) -> Tensor:
        return self._cdf_values(p["loc"], p["scale"], p["asymmetry"], y)

    def _crps(self, p: Params, y: Tensor) -> Tensor:
        nu = self.df
        if self._crps_constants is None:
            raise ValueError(
                "the CRPS of IndependentSkewStudentT needs df > 1, where the mean exists; "
                f"got df={nu!r}. Use df > 1, or train with kleros.losses.NLLLoss(head)"
            )
        k1, k0 = self._crps_constants
        assert k1 is not None  # None only at df = 1
        scale, g = p["scale"], p["asymmetry"]
        log_g = torch.log(g)
        log_p0, log_1mp0 = self._log_p0(log_g)
        diff = y - p["loc"]
        z = diff / scale
        right = z >= 0
        # On the target's side: half-scale s (g above loc, 1/g below), probability w of
        # the side, and the standard Student's t argument x = z / s.
        log_sw = torch.where(right, log_g + log_1mp0, log_p0 - log_g)
        w = torch.exp(torch.where(right, log_1mp0, log_p0))
        ax = torch.where(right, z / g, -z * g)
        # 2 T(|x|) - 1 from the Chebyshev tail, and from its series next to 0.
        small = ax < _CRPS_SERIES
        xs = torch.where(small, torch.ones_like(ax), ax)
        # The series from a safe argument too: ax * ax overflows for extreme asymmetry,
        # and the zero gradient where sends into it would meet inf.
        axs = torch.where(small, ax, torch.zeros_like(ax))
        series = 2 * math.exp(self._log_norm) * axs * (1 - (nu + 1) / (6 * nu) * axs * axs)
        odd = torch.where(small, series, 1 - 2 * torch.exp(standard_log_tail(xs, nu)))
        # 2 F(y) - 1 = (2 p0 - 1) +- 2 w odd, with 2 p0 - 1 = -tanh(log g). The signed
        # (y - loc) (2 F - 1) keeps the derivative 2 F - 1 in y also at y = loc.
        two_f = -torch.tanh(log_g) + torch.where(right, 2 * w * odd, -2 * w * odd)
        # The density term minus its value at loc, at most 0 and bounded by 2 s w K1; the
        # score at loc, 2 K0 (p0^2 / g + (1 - p0)^2 g), a sum of positive terms.
        spread = 2 * torch.exp(log_sw) * k1 * torch.expm1(-(nu - 1) / 2 * torch.log1p(ax * ax / nu))
        centre = 2 * k0 * (torch.exp(2 * log_p0 - log_g) + torch.exp(2 * log_1mp0 + log_g))
        # Rounding may leave the score a few ulp below 0 next to loc.
        return (diff * two_f + scale * (spread + centre)).clamp(min=0.0)

    def _mean(self, p: Params) -> Tensor:
        g = p["asymmetry"]
        return p["loc"] + p["scale"] * self._m1 * (g - 1 / g)

    def _stddev(self, p: Params) -> Tensor:
        # Centred: Var(Z) = (M2 - M1^2) (g - 1/g)^2 + M2, sum of two positive terms.
        g = p["asymmetry"]
        diff = g - 1 / g
        var = (self._m2 - self._m1 * self._m1) * diff * diff + self._m2
        return p["scale"] * torch.sqrt(var)

    def _entropy(self, p: Params) -> Tensor:
        # H = log sigma + log((1 + g^2) / (2 g)) + H_t: each half is a Student's t half
        # stretched by g or 1/g, and the stretches weigh in with p0 and 1 - p0.
        log_g = torch.log(p["asymmetry"])
        h_t = standard_student_t(self.df)._entropy_constant
        return torch.log(p["scale"]) + F.softplus(2 * log_g) - math.log(2.0) - log_g + h_t

    def _standard_excess(self, x: Tensor, log_g: Tensor) -> Tensor:
        """Return ``E[(Z - x)+]`` of the standard skew-t ``Z`` with asymmetry ``exp(log_g)``.

        With ``c = 2 g / (1 + g^2)``: above 0, ``c g^2 e(x / g)``, ``e`` the excess of the
        Student's t; below 0, with ``w = -g x``, the sum of positive terms
        ``c (g^2 M1 / 2 + w / 2 + A(w) / g^2)``, ``A(w) = int_0^w (w - v) t(v) dv``
        ``= w P(0 < T < w) - K (1 - (1 + w^2 / nu)^(-(nu - 1) / 2))``, ``K = M1 / 2``.
        """
        if self.df <= 1:
            raise ValueError(
                f"IndependentSkewStudentT has no mean for df <= 1, got df={self.df!r}, so "
                "its expected excess and conditional values at risk are infinite; use df > 1"
            )
        nu = self.df
        t = standard_student_t(nu)
        log_c = math.log(2.0) + log_g - F.softplus(2 * log_g)
        g = torch.exp(log_g)
        above = x >= 0
        u = torch.where(above, x / g, torch.zeros_like(x))
        upper = torch.exp(log_c + 2 * log_g) * t._standard_excess(u)
        # Below 0, w = -g x >= 0 from a safe argument on the other branch.
        w = torch.where(above, torch.zeros_like(x), -x * g)
        density = math.exp(self._log_norm)
        small = w <= _A_SERIES
        ws = torch.where(small, torch.ones_like(w), w)
        near = torch.where(small, w, torch.zeros_like(w))
        sq = near * near
        series = torch.zeros_like(w)
        for c_n in reversed(self._area_series):
            series = series * sq + c_n
        inner = 0.5 - standard_tail(ws, nu)  # P(0 < T < w), from w = 1/2 at least 0.18
        half_m1 = 0.5 * self._m1
        shortfall = -half_m1 * torch.expm1(-(nu - 1) / 2 * torch.log1p(ws * ws / nu))
        area = torch.where(small, density * sq * series, ws * inner - shortfall)
        lower = torch.exp(log_c) * (
            g * g * half_m1 + 0.5 * w + area.clamp(min=0.0) * torch.exp(-2 * log_g)
        )
        return torch.where(above, upper, lower)

    def _expected_excess(self, p: Params, k: Tensor) -> Tensor:
        scale = p["scale"]
        log_g = torch.log(p["asymmetry"])
        return scale * self._standard_excess((k - p["loc"]) / scale, log_g)

    def _expected_deficit(self, p: Params, k: Tensor) -> Tensor:
        # -Y is skew-t with -loc and asymmetry 1/g.
        scale = p["scale"]
        log_g = torch.log(p["asymmetry"])
        return scale * self._standard_excess((p["loc"] - k) / scale, -log_g)

    def _quantiles(self, p: Params, levels: list[float]) -> Tensor:
        loc, scale, g = (p[n][..., None] for n in ("loc", "scale", "asymmetry"))
        log_p0, log_1mp0 = self._log_p0(torch.log(g))
        q = torch.tensor(levels, dtype=loc.dtype, device=loc.device)
        log_q = torch.tensor([math.log(lv) for lv in levels], dtype=loc.dtype, device=loc.device)
        log_1mq = torch.tensor(
            [math.log1p(-lv) for lv in levels], dtype=loc.dtype, device=loc.device
        )
        lower = log_q <= log_p0
        # For q <= p0: log(q / (2 p0)) <= log(0.5); for q > p0: log((1 - q) / (2 (1 - p0))).
        log_tail = torch.where(lower, log_q - log_p0, log_1mq - log_1mp0) - math.log(2.0)
        t = standard_from_log_tail(log_tail, self.df)
        y = torch.where(lower, loc - scale * t / g, loc + scale * g * t)
        return _math.implicit_gradient(y, lambda x: self._cdf_values(loc, scale, g, x), q)

    def _draw_noise(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        device: torch.device,
        generator: torch.Generator | None,
    ) -> Noise:
        u = _math.open_uniform(shape, dtype, device, generator)
        half = torch.tensor(self.df / 2, dtype=dtype, device=device)
        g = torch.distributions.Gamma(half, half).rsample(shape, generator=generator)
        z = torch.randn(shape, dtype=dtype, device=device, generator=generator)
        return {"u": u, "t": z * torch.rsqrt(g)}

    def _transform_noise(self, p: Params, noise: Noise) -> Tensor:
        assert isinstance(noise, dict)
        g = p["asymmetry"]
        p0 = torch.exp(-F.softplus(2 * torch.log(g)))
        abs_t = noise["t"].abs()
        z = torch.where(noise["u"] < p0, -abs_t / g, g * abs_t)
        return p["loc"] + p["scale"] * z
