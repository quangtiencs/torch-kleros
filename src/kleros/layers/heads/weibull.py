"""Weibull distribution head."""

import math
from collections.abc import Sequence

import torch
from torch import Tensor

from kleros import _math
from kleros._typing import Noise, Params
from kleros.layers.heads._base import DistributionHead, ParamSpec

__all__ = ["IndependentWeibull"]


def _scaled_exp(scale: Tensor, t: Tensor) -> Tensor:
    """Return ``scale * exp(t)``, finite wherever the product is.

    The product keeps two roundings; where ``exp(t)`` would overflow or underflow
    (``|t| > 80``), ``exp(log(scale) + t)`` takes over, whose rounding grows with the
    exponent but which no longer meets an infinite or zero factor.
    """
    far = t.abs() > 80
    near = torch.where(far, torch.zeros_like(t), t)
    return torch.where(far, torch.exp(torch.log(scale) + t), scale * torch.exp(near))


class IndependentWeibull(DistributionHead):
    r"""Weibull distribution head for positive targets.

    Maps the network output to the scale and shape of an independent Weibull distribution
    for every element of the target. It is the standard model of lifetimes and waiting
    times: a shape below 1 means early failures, above 1 wear-out, and 1 the exponential
    distribution.

    Read more in the :ref:`User Guide <heads-weibull>`.

    Parameters
    ----------
    event_shape : int or tuple of int, default=()
        Shape of one target. ``()`` means one scalar target per sample.
    target_scale : float or Tensor of shape event_shape, default=None
        Scale-only standardisation statistic. ``None`` means 1. See
        :meth:`~kleros.layers.DistributionHead.estimate_target_stats_`, which sets it to the mean
        of ``y``.
    min_positive : float, default=1e-6
        Floor of ``scale`` (relative to ``target_scale``) and of ``concentration``.

    Attributes
    ----------
    input_size : int
        Number of raw features the head expects, ``2 * prod(event_shape)``.

    Raises
    ------
    TypeError
        If ``target_loc`` is passed: the head is scale-only.
    ValueError
        If ``event_shape``, ``min_positive`` or ``target_scale`` is invalid.

    See Also
    --------
    IndependentGamma : Another flexible family for positive targets.
    IndependentLogNormal : Heavier right tail, multiplicative errors.

    Notes
    -----
    The support is :math:`y > 0`. The density of one element is

    .. math::

        p(y) = \frac{k}{\lambda} z^{k - 1} e^{-z^k}, \qquad z = \frac{y}{\lambda}

    with :math:`\lambda` = ``scale`` (``"positive"``, role ``"scale"``) and :math:`k` =
    ``concentration`` (``"positive_exp"``, no role). Standardisation is scale-only: ``y``
    and ``scale`` are divided by ``target_scale``. The cdf is :math:`1 - e^{-z^k}`, computed
    with an ONNX-safe ``expm1`` so the lower tail keeps relative accuracy. Quantiles are
    closed form, :math:`\lambda (-\log(1 - q))^{1/k}`, finite wherever the quantile is
    (in log space where the power alone would overflow). The mean is
    :math:`\lambda \Gamma(1 + 1/k)` and the standard deviation
    :math:`\lambda \sqrt{\Gamma(1 + 2/k) - \Gamma(1 + 1/k)^2}`, computed without
    cancellation for large ``k`` (relative error below 3e-6 in float32). Samples are
    :math:`\lambda E^{1/k}` with a standard exponential :math:`E`, so ``rsample`` is
    available.

    :meth:`~kleros.layers.DistributionHead.kl_divergence` has a closed form between two
    parameter sets of this head, centred so that it stays accurate when they are close.

    Examples
    --------
    >>> import torch
    >>> import kleros
    >>> y = torch.tensor([[1.0], [2.0], [3.0]])
    >>> head = kleros.layers.IndependentWeibull(event_shape=1).estimate_target_stats_(y)
    >>> head.target_scale
    tensor([2.])
    >>> # raw is unconstrained; the head applies each constraint, e.g. scale > 0
    >>> params = head(torch.zeros(3, head.input_size))
    >>> head.quantiles(params, (0.5, 0.9)).shape
    torch.Size([3, 1, 2])
    """

    has_kl = True

    has_rsample = True

    def __init__(
        self,
        *,
        event_shape: int | Sequence[int] = (),
        target_scale: float | Tensor | None = None,
        min_positive: float = 1e-6,
    ) -> None:
        super().__init__(
            event_shape=event_shape, target_scale=target_scale, min_positive=min_positive
        )

    def param_specs(self) -> dict[str, ParamSpec]:
        """Declare ``scale`` and ``concentration``, both of shape ``event_shape``.

        ``scale`` has role ``"scale"``, so standardisation is scale-only;
        ``concentration`` is unitless and uses the log link ``"positive_exp"``.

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
        >>> list(kleros.layers.IndependentWeibull().param_specs())
        ['scale', 'concentration']
        """
        e = self.event_shape
        return {
            "scale": ParamSpec(e, "positive", role="scale"),
            "concentration": ParamSpec(e, "positive_exp"),
        }

    def _in_support(self, y: Tensor) -> Tensor:
        return torch.isfinite(y) & (y > 0)

    @staticmethod
    def _log_ratio(y: Tensor, scale: Tensor) -> Tensor:
        """Return ``log(y / scale)``, also where ``y / scale`` under- or overflows.

        The ratio is more accurate near 1; ``log y - log scale`` takes over where float32
        rounds the ratio to 0 or infinity (``2e-43 / 4e7`` would give ``-inf``).
        """
        ratio = y / scale
        info = torch.finfo(ratio.dtype)
        representable = (ratio > info.tiny) & (ratio < info.max)
        safe = torch.where(representable, ratio, torch.ones_like(ratio))
        return torch.where(representable, torch.log(safe), torch.log(y) - torch.log(scale))

    def _log_prob(self, p: Params, y: Tensor) -> Tensor:
        scale, k = p["scale"], p["concentration"]
        positive = y > 0
        log_z = self._log_ratio(torch.where(positive, y, scale), scale)
        lp = torch.log(k) - torch.log(scale) + (k - 1) * log_z - torch.exp(k * log_z)
        return torch.where(positive, lp, torch.full_like(lp, -torch.inf))

    def _cdf(self, p: Params, y: Tensor) -> Tensor:
        scale, k = p["scale"], p["concentration"]
        positive = y > 0
        log_z = self._log_ratio(torch.where(positive, y, scale), scale)
        c = -_math.expm1(-torch.exp(k * log_z))
        return torch.where(positive, c, torch.zeros_like(c))

    def _normal_score(self, p: Params, y: Tensor) -> Tensor:
        scale, k = p["scale"], p["concentration"]
        positive = y > 0
        log_z = self._log_ratio(torch.where(positive, y, scale), scale)
        t = k * log_z
        log_s = -torch.exp(t)  # log(1 - F) = -(y / scale)^k
        # log F = log(1 - exp(-e^t)) = t - e^t / 2 + O(e^2t) far in the lower tail, where
        # e^t underflows to 0 in float32 below t = -103 and log1mexp would give -inf.
        far = t < -20.0
        t_far = torch.where(far, t, torch.full_like(t, -20.0))
        log_f = torch.where(far, t_far - 0.5 * torch.exp(t_far), _math.log1mexp(log_s))
        z = _math.ndtri_log(log_f, log_s)
        return torch.where(positive, z, torch.full_like(z, -torch.inf))

    def _from_normal_score(self, p: Params, w: Tensor) -> Tensor:
        # -log(1 - F): -log1p(-Phi(w)) below the median, -log Phi(-w) above.
        lower = w < 0
        log_f = _math.log_ndtr_safe(w)
        minus_log_s = torch.where(
            lower,
            -_math.log1p(-torch.exp(log_f)),
            -_math.log_ndtr_safe(-w),
        )
        # log(-log1p(-F)) = log F + F/2 + O(F^2) far in the lower tail, where F underflows
        # in float32 while (scale F^(1/k)) is still a normal float.
        far = log_f < -20.0
        log_f_far = torch.where(far, log_f, torch.full_like(log_f, -20.0))
        log_m = torch.where(far, log_f_far + 0.5 * torch.exp(log_f_far), torch.log(minus_log_s))
        return _scaled_exp(p["scale"], log_m / p["concentration"])

    def _mean(self, p: Params) -> Tensor:
        return p["scale"] * _math.weibull_moments(p["concentration"])[0]

    def _stddev(self, p: Params) -> Tensor:
        return p["scale"] * _math.weibull_moments(p["concentration"])[1]

    def _quantiles(self, p: Params, levels: list[float]) -> Tensor:
        scale = p["scale"][..., None]
        log_c = torch.tensor(
            [math.log(-math.log1p(-q)) for q in levels], dtype=scale.dtype, device=scale.device
        )
        return _scaled_exp(scale, log_c / p["concentration"][..., None])

    def _safe_value(self, p: Params) -> Tensor:
        return p["scale"]

    def _draw_noise(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        device: torch.device,
        generator: torch.Generator | None,
    ) -> Noise:
        return torch.empty(shape, dtype=dtype, device=device).exponential_(generator=generator)

    def _transform_noise(self, p: Params, noise: Noise) -> Tensor:
        assert isinstance(noise, Tensor)
        return _scaled_exp(p["scale"], torch.log(noise) / p["concentration"])

    def _to_support(self, y: Tensor) -> Tensor:
        # A positive support: draws that round to 0 or overflow stay inside.
        return _math.clamp_positive(y)

    def _to_torch(self, p: Params) -> torch.distributions.Distribution:
        return torch.distributions.Weibull(p["scale"], p["concentration"])

    def _kl(self, p: Params, q: Params) -> Tensor:
        # With s = k2 / k1 and x = k2 log(l1 / l2) + lgamma(1 + s) (Bauckhage, 2013):
        # (exp(x) - 1 - x) + lgamma(1 + s) - log s - gamma (1 - s), zero at p = q.
        k1, k2 = p["concentration"], q["concentration"]
        s = k2 / k1
        lg = torch.lgamma(1 + s)
        x = k2 * self._log_ratio(p["scale"], q["scale"]) + lg
        return _math.expm1_minus(x) + lg - torch.log(s) - _math.EULER_GAMMA * (1 - s)
