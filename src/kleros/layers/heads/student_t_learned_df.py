"""Student's t distribution head with learned degrees of freedom (design 0013)."""

import math
from collections.abc import Iterator, Sequence
from contextlib import contextmanager

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from kleros import _math
from kleros._typing import Noise, Params
from kleros.layers.heads._base import ParamSpec
from kleros.layers.heads._location_scale import _LocationScaleHead
from kleros.layers.heads.student_t import _CRPS_SERIES, HILL_DF, _hill_log_tail

__all__ = ["IndependentStudentTLearnedDf"]

# The bounded log link of df (D4): df = DF_MIN + DF_DELTA + exp(theta_eff), with a soft
# ceiling at DF_MAX. DF_DELTA keeps df above 2 when exp underflows, so stddev stays finite.
DF_MIN = 2.0
DF_MAX = 1000.0
DF_DELTA = 1e-6
DF_START = 5.0
_THETA_MAX = math.log(DF_MAX - DF_MIN - DF_DELTA)
# From this df on, the normalising constant comes from its series (D5): the difference of two
# lgamma loses 1.2e-4 nats and 5 % of the gradient in float32 at df = 1000.
_SERIES_FROM = 20.0


def df_from_raw(theta: Tensor) -> Tensor:
    """Return ``df`` in ``(DF_MIN + DF_DELTA, DF_MAX)`` from the head's weight ``theta``."""
    theta_eff = _THETA_MAX - F.softplus(_THETA_MAX - theta)
    return DF_MIN + DF_DELTA + torch.exp(theta_eff)


def raw_from_df(df: float) -> float:
    """Return the weight ``theta`` with ``df_from_raw(theta) == df``."""
    gap = _THETA_MAX - math.log(df - DF_MIN - DF_DELTA)
    return _THETA_MAX - math.log(math.expm1(gap))


def log_norm(df: Tensor) -> Tensor:
    """Return ``lgamma((df + 1) / 2) - lgamma(df / 2) - log(df pi) / 2``, stable in float32.

    Below ``_SERIES_FROM``: the two ``lgamma``. From it on: the series of the gamma ratio,
    ``-log(2 pi) / 2 - 1 / (4 df) + 1 / (24 df^3) - 1 / (20 df^5)``, within 1.2e-10 in value
    and derivative. Each branch gets a harmless argument where the other is used.
    """
    big = df >= _SERIES_FROM
    small = torch.where(big, torch.full_like(df, DF_START), df)
    large = torch.where(big, df, torch.full_like(df, _SERIES_FROM))
    direct = (
        torch.lgamma((small + 1) / 2) - torch.lgamma(small / 2) - 0.5 * torch.log(small * math.pi)
    )
    r = 1 / large
    series = -0.5 * math.log(2 * math.pi) + r * (-0.25 + r * r * (1 / 24 - r * r / 20))
    return torch.where(big, series, direct)


class IndependentStudentTLearnedDf(_LocationScaleHead):
    r"""Student's t distribution head whose degrees of freedom are learned.

    Maps the network output to the location and scale of an independent Student's t
    distribution for every element of the target, and learns how heavy its tails are: the
    degrees of freedom are a :term:`distribution parameter <distribution parameters>` of
    the head itself, one per element of the target, shared by every row and trained with
    the network.

    Read more in the :ref:`User Guide <heads-student-t-learned-df>`.

    Parameters
    ----------
    event_shape : int or tuple of int, default=()
        Shape of one target. ``()`` means one scalar target per sample.
    target_loc, target_scale : float or Tensor of shape event_shape, default=None
        Standardisation statistics. ``None`` means 0 and 1. See
        :meth:`~kleros.layers.DistributionHead.estimate_target_stats_`.
    min_positive : float, default=1e-6
        Floor of ``scale``, relative to ``target_scale``.

    Attributes
    ----------
    df_raw : torch.nn.Parameter of shape event_shape
        Unconstrained weight of the degrees of freedom; see Notes. It starts at the value
        that gives ``df = 5``.
    df : Tensor of shape event_shape
        Current degrees of freedom, :math:`2 < \nu < 1000`, differentiable in ``df_raw``.
    input_size : int
        Number of raw features the head expects, ``2 * prod(event_shape)``.

    Raises
    ------
    ValueError
        If an argument is invalid, for example ``min_positive <= 0``.

    See Also
    --------
    IndependentStudentT : A fixed ``df``, also below 2; a cdf of tail accuracy.
    IndependentNormal : The limit as ``df`` goes to infinity.

    Notes
    -----
    The density of one element is

    .. math::

        p(y) = \frac{\Gamma(\frac{\nu + 1}{2})}
                    {\Gamma(\frac{\nu}{2}) \sqrt{\nu \pi} \, \sigma}
               \left(1 + \frac{1}{\nu}
               \left(\frac{y - \mu}{\sigma}\right)^2\right)^{-\frac{\nu + 1}{2}}

    with :math:`\mu` = ``loc`` (``"real"``, role ``"location"``) and :math:`\sigma` =
    ``scale`` (``"positive"``, role ``"scale"``) from raw, and :math:`\nu` = ``df``
    (``source="head"``, no role) from the head's weight :math:`\theta` = ``df_raw``:

    .. math::

        \nu = 2 + \delta + \exp\left(\theta_{\max}
              - \operatorname{softplus}(\theta_{\max} - \theta)\right),
        \qquad \theta_{\max} = \log(1000 - 2 - \delta),

    with :math:`\delta = 10^{-6}`. The link is linear in :math:`\log(\nu - 2)` and bends
    smoothly to a ceiling of 1000. The normalising constant comes from its series for
    :math:`\nu \ge 20`, so that its value and its gradient in :math:`\nu` stay accurate in
    float32; the difference of two ``lgamma`` loses all of the gradient there.

    ``mean`` (``loc``) and ``stddev`` (:math:`\sigma \sqrt{\nu / (\nu - 2)}`) exist for every
    value of the weights, because :math:`\nu > 2`. Quantiles are ``loc + scale * t_q`` with
    ``t_q`` from a float64 bisection in Python for the head's current ``df``, one per level
    and element; they have no gradient in ``df``. The exporters freeze ``df``, so the
    exported graph holds ``t_q`` as a constant and only arithmetic. The cdf comes from the
    ONNX-safe incomplete beta function and, in float32, beyond ``z^2 = df`` from its series
    in log space and inside from Hill's transform from ``df = 10``, where ``1 - I`` would
    cancel: absolute error below 7e-7 in float32 and 1e-13 in float64. ``sample`` and
    ``rsample`` draw ``loc + scale * z / sqrt(g)``, ``g ~ Gamma(nu / 2, nu / 2)``, with
    implicit reparameterisation, so samples have a gradient in ``df``;
    :meth:`~kleros.layers.DistributionHead.base_noise` draws standard Student's t noise
    for the head's current ``df``. No extra is needed.

    :meth:`~kleros.layers.DistributionHead.crps` is the closed form of
    :class:`IndependentStudentT` with a tensor ``df``,
    :math:`\sigma[|z|(2F(|z|) - 1) + K_1 (e^{-(\nu - 1)\log(1 + z^2/\nu)/2} - 1) + K_0]`
    with :math:`K_1 = 2\nu f(0)/(\nu - 1)` and the score at 0,
    :math:`K_0 = K_1 (1 - B(\frac12, \nu - \frac12)/B(\frac12, \frac{\nu}{2}))`, whose
    beta ratio comes from the normalising constant at :math:`\nu` and :math:`2\nu - 1`
    and so from its series at large :math:`\nu`. Its gradient in ``df`` is that of the
    incomplete beta function of the cdf, by automatic differentiation (design 0045), so
    :class:`~kleros.losses.CRPSLoss` trains ``df`` too. Against mpmath for ``df`` from
    2.05 to 999 and :math:`|z|` up to 1e4: within 1.2e-11 (float64) and 1e-6 (float32)
    of the score, and its gradient in the weight of ``df`` within 5e-8 and 1.2e-3 of
    the gradient plus a thousandth of the score.

    :meth:`~kleros.layers.DistributionHead.entropy` is
    :math:`\log \sigma + \frac{\nu + 1}{2}(\psi(\frac{\nu + 1}{2}) - \psi(\frac{\nu}{2}))
    + \log(\sqrt{\nu} B(\frac{\nu}{2}, \frac12))`, from Stirling's formula and
    ONNX-safe functions so that it is served and differentiable in ``df``: an error of
    1.5e-7 in float32 and 5e-13 in float64 over the range of ``df``.

    The expected excess is that of :class:`IndependentStudentT` with the tensor ``df``,
    its gradient in ``df`` that of the incomplete beta function of the cdf, by automatic
    differentiation of its series. The conditional values at risk are ``loc + scale * c``
    with the constants of :class:`IndependentStudentT` computed in Python for the current
    ``df``, as the quantiles, and finite since :math:`\nu > 2`. Unlike the quantiles they
    have their gradient in ``df``: that of :math:`t + E[(T - t)^+]/(1 - \alpha)` at the
    fixed quantile :math:`t`, whose derivative in :math:`t` vanishes there (Rockafellar and
    Uryasev); an exported graph holds the constants only. Against mpmath for ``df`` from
    2.1 to 999 (design 0045): the tail means within 1e-12 in float64 and 3e-7 in float32,
    their gradient in the weight of ``df`` within 1e-8 and 5e-4.

    The Fisher information of :math:`\nu` decays as :math:`\nu^{-4}` [1]_, so a learned
    ``df`` above about 30 is a sign of tails close to normal rather than a measured value:
    seeds of the same fit end at quite different values there, with the same likelihood.
    Tails heavier than :math:`\nu = 2` need :class:`IndependentStudentT`.

    References
    ----------
    .. [1] Fonseca, T. C. O., Ferreira, M. A. R. and Migon, H. S. (2008). Objective
       Bayesian analysis for the Student-t regression model. Biometrika, 95(2), 325-333.
       :doi:`10.1093/biomet/asn001`

    Examples
    --------
    >>> import torch
    >>> import kleros
    >>> head = kleros.layers.IndependentStudentTLearnedDf(event_shape=1)
    >>> head.input_size
    2
    >>> head.df.detach()
    tensor([5.])
    >>> params = head(torch.zeros(8, head.input_size))
    >>> sorted(params)
    ['df', 'loc', 'scale']
    >>> head.log_prob(params, torch.zeros(8, 1)).shape
    torch.Size([8, 1])
    """

    has_entropy = True
    has_cvar = True
    has_crps = True

    def __init__(
        self,
        *,
        event_shape: int | Sequence[int] = (),
        target_loc: float | Tensor | None = None,
        target_scale: float | Tensor | None = None,
        min_positive: float = 1e-6,
    ) -> None:
        super().__init__(
            event_shape=event_shape,
            target_loc=target_loc,
            target_scale=target_scale,
            min_positive=min_positive,
        )
        self.df_raw = nn.Parameter(torch.full(self.event_shape, raw_from_df(DF_START)))
        # Python values of df while an exporter runs (D7); None outside.
        self._frozen_df: list[float] | None = None

    def param_specs(self) -> dict[str, ParamSpec]:
        """Declare ``loc`` and ``scale`` (from raw) and ``df`` (owned by the head).

        ``loc`` is ``"real"`` with role ``"location"`` and ``scale`` is ``"positive"`` with
        role ``"scale"``, both of shape ``event_shape``; the raw layout lists all locations,
        then all scales. ``df`` (``event_shape``, ``"positive"``) has ``source="head"``: the
        head's own weight, the same for every row.

        Returns
        -------
        dict of str to ParamSpec
            The three distribution parameters.

        See Also
        --------
        DistributionHead.param_specs : The contract of this method.

        Examples
        --------
        >>> import kleros
        >>> list(kleros.layers.IndependentStudentTLearnedDf().param_specs())
        ['loc', 'scale', 'df']
        """
        e = self.event_shape
        return {
            "loc": ParamSpec(e, "real", role="location"),
            "scale": ParamSpec(e, "positive", role="scale"),
            "df": ParamSpec(e, "positive", source="head"),
        }

    @property
    def df(self) -> Tensor:
        r"""Degrees of freedom of every element, a tensor of shape ``event_shape``.

        It carries the gradient of ``df_raw``, so it is trained with the rest of the
        model; ``params["df"]`` holds the same values, expanded to every row. Values
        above about 30 mean tails close to normal (see the Notes of the class).

        Returns
        -------
        Tensor of shape event_shape
            :math:`\nu`, between 2 and 1000; see the Notes of the class for the link.

        See Also
        --------
        IndependentStudentT : A fixed ``df``.

        Examples
        --------
        >>> import kleros
        >>> head = kleros.layers.IndependentStudentTLearnedDf(event_shape=2)
        >>> head.df.detach()
        tensor([5., 5.])
        """
        return df_from_raw(self.df_raw)

    def _unit_params(self, raw: Tensor) -> Params:
        unit = super()._unit_params(raw)
        df = self.df.to(raw.dtype)
        unit["df"] = df.expand(raw.shape[:-1] + df.shape)
        return unit

    # ------------------------------------------------------------------ density

    def _log_prob(self, p: Params, y: Tensor) -> Tensor:
        df, scale = p["df"], p["scale"]
        z = (y - p["loc"]) / scale
        return log_norm(df) - torch.log(scale) - (df + 1) / 2 * torch.log1p(z * z / df)

    def _cdf(self, p: Params, y: Tensor) -> Tensor:
        z = (y - p["loc"]) / p["scale"]
        tail = self._standard_upper_tail(z, p["df"])
        return torch.where(z > 0, 1 - tail, tail)

    def _standard_upper_tail(self, z: Tensor, df: Tensor) -> Tensor:
        """Return ``P(T > |z|)`` of the standard Student's t with a tensor ``df``."""
        # x = df / (df + z^2) and 1 - x, each without cancellation or overflow of z^2.
        z2 = z * z
        x = 1 / (1 + z2 / df)
        rest = 1 / (1 + df / z2)
        half = torch.full_like(z, 0.5)
        tail = 0.5 * _math.betainc(df / 2, half, x, rest, series_only=True)
        if z.dtype != torch.float64:
            # 1 - I of the symmetric series cancels in float32 once the tail is small (3e-5
            # at df = 900), as in standard_log_tail: beyond z^2 = df the series without the
            # symmetry, in log space; inside, Hill's transform from df = 10. In float64 the
            # cancellation stays below the rounding of the cdf.
            outer = z2 >= df
            x_out = torch.where(outer, x, half)
            rest_out = torch.where(outer, rest, half)
            far = 0.5 * torch.exp(_math.log_betainc_lower(df / 2, half, x_out, rest_out))
            hill = (df >= HILL_DF) & ~outer
            t_in = torch.where(hill, z.abs(), torch.zeros_like(z))
            df_in = torch.where(hill, df, torch.full_like(df, HILL_DF))
            near = torch.where(hill, torch.exp(_hill_log_tail(t_in, df_in)), tail)
            tail = torch.where(outer, far, near)
        return tail

    def _stddev(self, p: Params) -> Tensor:
        df = p["df"]
        return p["scale"] * torch.sqrt(df / (df - 2))

    def _entropy(self, p: Params) -> Tensor:
        # log scale + (x + 1/2)(psi(x + 1/2) - psi(x)) + log(sqrt(df) B(x, 1/2)), x = df/2,
        # from Stirling's formula and ONNX-safe functions (served): the beta term is
        # log(2 pi)/2 + x phi((x + 1/2)/x) + rem(x) - rem(x + 1/2), as in
        # _math.student_t_entropy_float, and the digammas differ by
        # log1p(1/(2x)) + 1/(2x) - 1/(2x + 1) + rem'(x + 1/2) - rem'(x) (design 0027).
        x = p["df"] / 2
        h = x + 0.5
        rem, drem = _math.stirling_rem, _math.stirling_rem_derivative_safe
        beta = _math.LOG_SQRT_2PI + x * _math.phi_ratio(h, x) + (rem(x) - rem(h))
        steps = _math.log1p(0.5 / x) + 0.5 / x - 1 / (2 * x + 1) + (drem(h) - drem(x))
        return torch.log(p["scale"]) + h * steps + beta

    def _crps(self, p: Params, y: Tensor) -> Tensor:
        # As IndependentStudentT, with a tensor df > 2: |z| (2 F(|z|) - 1) + K1 expm1(...)
        # + K0, K1 = 2 df c / (df - 1), K0 = -K1 expm1(log B(1/2, df - 1/2) / B(1/2, df/2)),
        # the log of the beta ratio as log_norm(df) - log_norm(2 df - 1) plus a logarithm,
        # each log_norm from its series at large df, where lgamma differences cancel.
        df, scale = p["df"], p["scale"]
        d = (y - p["loc"]).abs()
        z = d / scale
        log_c = log_norm(df)
        c = torch.exp(log_c)
        k1 = 2 * df * c / (df - 1)
        log_ratio = log_c - log_norm(2 * df - 1) + 0.5 * torch.log(df / (2 * df - 1))
        k0 = -k1 * torch.expm1(log_ratio)
        small = z < _CRPS_SERIES
        zs = torch.where(small, torch.ones_like(z), z)
        series = 2 * c * z * (1 - (df + 1) / (6 * df) * z * z)
        odd = torch.where(small, series, 1 - 2 * self._standard_upper_tail(zs, df))
        spread = k1 * torch.expm1(-(df - 1) / 2 * torch.log1p(z * z / df))
        return d * odd + scale * (spread + k0)

    # ------------------------------------------------------------------ tails

    def _standard_excess_df(self, z: Tensor, df: Tensor) -> Tensor:
        """Return ``E[(T - z)+]`` of the standard Student's t with a tensor ``df > 2``.

        As :class:`IndependentStudentT`: ``max(-z, 0) + g(|z|)`` with
        ``g(a) = (df + a^2) / (df - 1) f(a) - a P(T > a)``, whose terms cancel by a factor
        of at most ``df``, and the series of ``P(T > a)`` next to 0, where the incomplete
        beta function has no finite gradient in ``a``. Its gradient in ``df`` is that of
        the incomplete beta function, by automatic differentiation of its series (design
        0045).
        """
        a = torch.where(z >= 0, z, -z)
        c = torch.exp(log_norm(df))
        spread = c * df / (df - 1) * torch.exp(-(df - 1) / 2 * torch.log1p(a * a / df))
        small = a < _CRPS_SERIES
        safe = torch.where(small, torch.ones_like(a), a)
        near = torch.where(small, a, torch.zeros_like(a))
        series = 0.5 - c * near * (1 - (df + 1) / (6 * df) * near * near)
        tail = torch.where(small, series, self._standard_upper_tail(safe, df))
        g = spread - a * tail
        return torch.relu(-z) + g.clamp(min=0)

    def _expected_excess(self, p: Params, k: Tensor) -> Tensor:
        scale = p["scale"]
        return scale * self._standard_excess_df((k - p["loc"]) / scale, p["df"])

    def _expected_deficit(self, p: Params, k: Tensor) -> Tensor:
        scale = p["scale"]
        return scale * self._standard_excess_df((p["loc"] - k) / scale, p["df"])

    def _tail_means(self, p: Params, levels: list[float], upper: bool) -> Tensor:
        # loc + scale c, with c = (df + t^2) / (df - 1) f(t) / (1 - level) above and minus
        # that over level below, t the standard quantile: in Python for the head's current
        # df, as the quantiles (design 0013, D7). The quantiles have no gradient in df; the tail
        # means do: c = t + E[(T - t)+] / (1 - level), whose derivative in t vanishes at
        # the quantile (Rockafellar and Uryasev), so its gradient in df at a fixed t is
        # the whole of it. That term adds 0 to the value; it is left out of an exported
        # graph, where df is a constant (design 0045).
        loc = p["loc"]
        consts = []
        ts = []
        for nu in self._df_values():
            log_norm_nu = (
                math.lgamma((nu + 1) / 2) - math.lgamma(nu / 2) - 0.5 * math.log(nu * math.pi)
            )
            row, trow = [], []
            for q in levels:
                t = _math.student_t_ppf(q, nu)
                f = math.exp(log_norm_nu - (nu + 1) / 2 * math.log1p(t * t / nu))
                spread = (nu + t * t) / (nu - 1) * f
                row.append(spread / (1 - q) if upper else -spread / q)
                trow.append(t)
            consts.append(row)
            ts.append(trow)
        shape = self.event_shape + (len(levels),)
        c = torch.tensor(consts, dtype=loc.dtype, device=loc.device).reshape(shape)
        df = p["df"]
        if self._frozen_df is None and torch.is_grad_enabled() and df.requires_grad:
            tq = torch.tensor(ts, dtype=loc.dtype, device=loc.device).reshape(shape)
            dfl = df[..., None].expand(df.shape + (len(levels),))
            mass = torch.tensor(
                [1 / (1 - q) if upper else 1 / q for q in levels],
                dtype=loc.dtype,
                device=loc.device,
            )
            if upper:
                envelope = tq + self._standard_excess_df(tq.expand_as(dfl), dfl) * mass
            else:
                envelope = tq - self._standard_excess_df(-tq.expand_as(dfl), dfl) * mass
            c = c + (envelope - envelope.detach())
        return loc[..., None] + p["scale"][..., None] * c

    # ------------------------------------------------------------------ quantiles

    def _df_values(self) -> list[float]:
        """Return ``df`` as Python floats, frozen while an exporter runs."""
        if self._frozen_df is not None:
            return self._frozen_df
        values: list[float] = self.df.detach().double().cpu().flatten().tolist()
        return values

    def _quantiles(self, p: Params, levels: list[float]) -> Tensor:
        loc = p["loc"]
        t = [[_math.student_t_ppf(q, nu) for q in levels] for nu in self._df_values()]
        tq = torch.tensor(t, dtype=loc.dtype, device=loc.device)
        tq = tq.reshape(self.event_shape + (len(levels),))
        return loc[..., None] + p["scale"][..., None] * tq

    @contextmanager
    def _export_constants(self) -> Iterator[None]:
        """Use the current ``df`` as Python floats inside the block: the exporters enter it.

        The quantiles of an exported graph are then ``loc + scale * t_q`` with a constant
        ``t_q``, and the noise of ``base_noise`` is that of the frozen ``df`` (D7).
        """
        with torch.no_grad():
            self._frozen_df = self.df.detach().double().cpu().flatten().tolist()
        try:
            yield
        finally:
            self._frozen_df = None

    # ------------------------------------------------------------------ sampling

    def _draw_noise(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        device: torch.device,
        generator: torch.Generator | None,
    ) -> Noise:
        # t = z / sqrt(chi2_df / df), with chi2_df / df ~ Gamma(df/2, rate=df/2), for the
        # head's current df: noise depends on no value of p, as for a fixed df.
        values = torch.tensor(self._df_values(), dtype=dtype, device=device)
        half = (values.reshape(self.event_shape) / 2).expand(shape)
        g = torch.distributions.Gamma(half, half).sample(generator=generator)
        z = torch.randn(shape, dtype=dtype, device=device, generator=generator)
        return z * torch.rsqrt(g)

    def _sample_direct(
        self, p: Params, sample_shape: Sequence[int], generator: torch.Generator | None
    ) -> Tensor | None:
        # Implicit reparameterisation of the gamma draw gives samples a gradient in df.
        p, batch = self._check_params(p)
        loc, scale, df = p["loc"], p["scale"], p["df"]
        shape = tuple(int(s) for s in sample_shape) + batch + self.event_shape
        half = (df / 2).expand(shape)
        g = torch.distributions.Gamma(half, half).rsample(generator=generator)
        z = torch.randn(shape, dtype=loc.dtype, device=loc.device, generator=generator)
        return loc + scale * z * torch.rsqrt(g)

    def _to_torch(self, p: Params) -> torch.distributions.Distribution:
        return torch.distributions.StudentT(p["df"], p["loc"], p["scale"])
