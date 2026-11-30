"""Student's t distribution head."""

import math
from collections.abc import Sequence

import torch
from torch import Tensor

from kleros import _math
from kleros._typing import Noise, Params
from kleros.layers.heads._location_scale import _LocationScaleHead

__all__ = ["IndependentStudentT"]


def standard_cdf(z: Tensor, df: float) -> Tensor:
    """Return the cdf of the standard Student's t with ``df`` degrees of freedom."""
    # x = df / (df + z^2) and 1 - x, each without cancellation or overflow of z^2.
    z2 = z * z
    x = 1 / (1 + z2 / df)
    y = 1 / (1 + df / z2)
    half = torch.full_like(z, 0.5)
    tail = 0.5 * _math.betainc(torch.full_like(z, df / 2), half, x, y)
    return torch.where(z > 0, 1 - tail, tail)


def standard_tail(t: Tensor, df: float) -> Tensor:
    """Return ``P(T > t)`` for ``t >= 0``, with relative accuracy far in the tail."""
    x = 1 / (1 + t * t / df)
    y = 1 / (1 + df / (t * t))
    return 0.5 * _math.betainc(torch.full_like(t, df / 2), torch.full_like(t, 0.5), x, y)


STUDENT_T_SCORE_STEPS = 8


def standard_from_log_tail(log_tail: Tensor, df: float) -> Tensor:
    """Return ``t >= 0`` with ``log P(T > t) = log_tail``, by safeguarded Newton.

    Newton runs on ``u = asinh t``, which is linear near the median and logarithmic in the
    tail, over ``[0, asinh(max float)]``. The start is the larger of the normal quantile
    and the power-law tail ``P(T > t) ~ c t^-df``; the slope is
    ``cosh(u) f(t) / P(T > t)``. Eight steps reach the accuracy of the tail.
    """
    info = torch.finfo(log_tail.dtype)
    floor = info.tiny
    log_norm = math.lgamma((df + 1) / 2) - math.lgamma(df / 2) - 0.5 * math.log(df * math.pi)
    log_c = log_norm + (df - 1) / 2 * math.log(df)
    lo = torch.zeros_like(log_tail)
    hi = torch.full_like(log_tail, math.log(info.max) + math.log(2.0))
    lt = log_tail.clamp(max=math.log(0.5))
    z = -_math.ndtri_log(lt, _math.log1mexp(lt))
    power = torch.exp(((log_c - lt) / df).clamp(max=math.log(info.max) / 2))
    start = torch.asinh(torch.maximum(z, power * (lt < math.log(0.05))))

    def fn(u: Tensor) -> tuple[Tensor, Tensor]:
        t = torch.sinh(u)
        log_tail_u = torch.log(standard_tail(t, df).clamp(min=floor))
        log_df = torch.log(torch.cosh(u)) + log_norm - (df + 1) / 2 * torch.log1p(t * t / df)
        return log_tail - log_tail_u, torch.exp(log_df - log_tail_u)

    return torch.sinh(_math.newton_bisect(fn, lo, hi, start, STUDENT_T_SCORE_STEPS))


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
    bisection on a float64 cdf (relative error below 1e-10), so exported graphs contain
    only arithmetic. The cdf, :math:`1 - \tfrac12 I_x(\nu/2, \tfrac12)` with
    :math:`x = \nu / (\nu + z^2)`, mirrored below the median, comes from the ONNX-safe
    incomplete beta function (absolute error below 1e-6 in float32). No extra is needed.
    ``rsample`` is available. ``df`` is fixed: a learned ``df`` would need the gradient of
    the incomplete beta function with respect to ``df``.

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
        Quantiles exist for every ``df``.

        Returns
        -------
        tuple of str
            A subset of ``("mean", "stddev")``.

        See Also
        --------
        DistributionHead.supported_summaries : The contract of this method.

        Examples
        --------
        >>> import kleros
        >>> kleros.layers.IndependentStudentT(df=1.5).supported_summaries()
        ('mean',)
        """
        return tuple(name for name, ok in (("mean", self.df > 1), ("stddev", self.df > 2)) if ok)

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
        # The tail beyond |z| comes from the series of betainc at small x, relative
        # accuracy; it underflows below the smallest normal float, which caps the score.
        tail = standard_tail(z.abs(), self.df).clamp(min=torch.finfo(z.dtype).tiny)
        log_tail = torch.log(tail)
        body = _math.log1p(-tail)
        negative = z < 0
        return torch.where(negative, log_tail, body), torch.where(negative, body, log_tail)

    def _standard_from_log_pair(self, log_f: Tensor, log_s: Tensor) -> Tensor:
        lower = log_f < log_s
        t = standard_from_log_tail(torch.where(lower, log_f, log_s), self.df)
        return torch.where(lower, -t, t)

    def _stddev(self, p: Params) -> Tensor:
        return p["scale"] * math.sqrt(self.df / (self.df - 2))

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
