"""Right-censored Weibull survival distribution head."""

import math
from collections.abc import Sequence

import torch
from torch import Tensor

from kleros import _math
from kleros._typing import Noise, Params
from kleros.layers.heads._base import DistributionHead, ParamSpec
from kleros.layers.heads._right_censored import (
    check_uncensored,
    uncensored_warnings,
    valid_indicator,
)
from kleros.layers.heads.weibull import IndependentWeibull, _scaled_exp

__all__ = ["IndependentRightCensoredWeibull"]


# Holds no weights: its hooks give the entropy and the tails of the latent time.
_LATENT = IndependentWeibull()


class IndependentRightCensoredWeibull(DistributionHead):
    r"""Right-censored Weibull distribution head for survival times.

    Maps the network output to the scale and shape of an independent Weibull survival
    time distribution for every element of the target, trained with the right-censored
    survival likelihood [1]_. Each target carries a known ``uncensored`` indicator:
    ``1`` when the time ``y`` itself was observed (contributes the log density) and ``0``
    when the target is right-censored at ``y``, known only to exceed it (contributes the
    log survival probability :math:`\log P(T > y)`).

    Read more in the :ref:`User Guide <heads-right-censored>`.

    Parameters
    ----------
    event_shape : int or tuple of int, default=()
        Shape of one target. ``()`` means one scalar target per sample.
    uncensored : float or Tensor of shape event_shape, default=1.0
        Indicator used when ``forward`` gets none (``1`` = observed, ``0`` =
        right-censored). The default ``1.0`` lets inference and export run without an
        indicator input: predictions do not depend on it. During training, pass one
        indicator per target with ``head(raw, uncensored=uncensored)``; the loss warns
        once when no target of a batch is censored, the sign of a forgotten indicator.
        ``None`` requires it on every call, which also rules out export.
    target_scale : float or Tensor of shape event_shape, default=None
        Scale-only standardisation statistic. ``None`` means 1. See
        :meth:`~kleros.layers.DistributionHead.estimate_target_stats_`, which sets it to
        the mean of ``y``.
    min_positive : float, default=1e-6
        Floor of ``scale`` (relative to ``target_scale``) and of ``concentration``.

    Attributes
    ----------
    input_size : int
        Number of raw features the head expects, ``2 * prod(event_shape)``.
    uncensored : Tensor of shape event_shape or None
        The constructor default of the indicator.

    Raises
    ------
    TypeError
        If ``target_loc`` is passed: the head is scale-only.
    ValueError
        If ``uncensored`` is not in ``{0, 1}``, or another argument is invalid.

    See Also
    --------
    IndependentRightCensoredLogNormal : Log-normal survival head with non-monotone hazard.
    IndependentWeibull : Uncensored Weibull head.

    Notes
    -----
    The support is :math:`y > 0` with :math:`e \in \{0, 1\}` = ``uncensored``
    (``source="known"``). With :math:`\lambda` = ``scale`` (``"positive"``, role
    ``"scale"``), :math:`k` = ``concentration`` (``"positive_exp"``, no role) and
    :math:`z = y / \lambda`, the log likelihood is

    .. math::

        \log p(y, e) = e \left(\log k - \log \lambda + (k - 1) \log z\right) - z^k

    which equals the Weibull log density when :math:`e = 1` and the log survival
    function :math:`\log S(y) = -z^k` when :math:`e = 0`. Predictive summaries
    (``mean``, ``stddev``, ``cdf``, ``quantiles``, ``sample``, ``rsample``) are those of
    the latent uncensored survival time :math:`T \sim \mathrm{Weibull}(\lambda, k)`:
    mean :math:`\lambda \Gamma(1 + 1/k)`, quantiles
    :math:`\lambda (-\log(1 - q))^{1/k}` (exact tier), and samples
    :math:`\lambda E^{1/k}` with :math:`E \sim \mathrm{Exp}(1)`. ``rsample`` is
    available. ``to_torch`` raises ``NotImplementedError`` because the right-censored
    likelihood is not a density when ``uncensored = 0``.

    As for :class:`IndependentWeibull`, the evaluation rates the loss "limited": with raw
    outputs beyond about 10, ``concentration`` reaches ``exp(10)`` and
    :math:`z^k = \exp(k \log z)` leaves the float range, so the loss is infinite. Keep
    the raw outputs moderate, for example by starting ``proj`` with ``init_bias_``.

    :meth:`~kleros.layers.DistributionHead.kl_divergence` has a closed form between two
    parameter sets of the latent Weibull distribution.

    :meth:`~kleros.layers.DistributionHead.entropy`,
    :meth:`~kleros.layers.DistributionHead.expected_excess`, ``upper_cvar`` and
    ``lower_cvar`` are those of the latent time :math:`T`, as for :class:`IndependentWeibull`;
    ``uncensored`` does not enter them.

    References
    ----------
    .. [1] Kalbfleisch, J. D. and Prentice, R. L. (2002). *The Statistical Analysis of
       Failure Time Data*, 2nd edition. Wiley. :doi:`10.1002/9781118032985`

    Examples
    --------
    >>> import torch
    >>> import kleros
    >>> head = kleros.layers.IndependentRightCensoredWeibull(event_shape=1)
    >>> raw = torch.zeros(2, head.input_size)
    >>> uncensored = torch.tensor([[1.0], [0.0]])
    >>> params = head(raw, uncensored=uncensored)
    >>> head.log_prob(params, torch.tensor([[1.0], [1.0]])).shape
    torch.Size([2, 1])
    """

    has_kl = True
    has_entropy = True
    has_cvar = True
    has_rsample = True

    def __init__(
        self,
        *,
        event_shape: int | Sequence[int] = (),
        uncensored: float | Tensor | None = 1.0,
        target_scale: float | Tensor | None = None,
        min_positive: float = 1e-6,
    ) -> None:
        check_uncensored(type(self).__name__, uncensored)
        super().__init__(
            event_shape=event_shape, target_scale=target_scale, min_positive=min_positive
        )
        self._register_known_default("uncensored", uncensored)

    def param_specs(self) -> dict[str, ParamSpec]:
        """Declare ``scale``, ``concentration`` and the known ``uncensored`` indicator.

        ``scale`` has role ``"scale"`` (scale-only standardisation), ``concentration``
        uses ``"positive_exp"``, and ``uncensored`` has ``source="known"``.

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
        >>> list(kleros.layers.IndependentRightCensoredWeibull().param_specs())
        ['scale', 'concentration', 'uncensored']
        """
        e = self.event_shape
        return {
            "scale": ParamSpec(e, "positive", role="scale"),
            "concentration": ParamSpec(e, "positive_exp"),
            "uncensored": ParamSpec(e, "real", source="known"),
        }

    def _in_support(self, y: Tensor) -> Tensor:
        return torch.isfinite(y) & (y > 0)

    def _in_support_given(self, p: Params, y: Tensor, observed: Tensor) -> Tensor:
        return self._in_support(y) & valid_indicator(p)

    def _loss_warnings(self, p: Params, y: Tensor, observed: Tensor) -> list[str]:
        return uncensored_warnings(type(self).__name__, p, observed)

    def _log_prob(self, p: Params, y: Tensor) -> Tensor:
        scale, k, unc = p["scale"], p["concentration"], p["uncensored"]
        valid = (y > 0) & valid_indicator(p)
        log_z = IndependentWeibull._log_ratio(torch.where(valid, y, scale), scale)
        z_k = torch.exp(k * log_z)
        lp_obs = torch.log(k) - torch.log(scale) + (k - 1) * log_z - z_k
        lp_cens = -z_k
        lp = torch.where(unc == 1, lp_obs, lp_cens)
        return torch.where(valid, lp, torch.full_like(lp, -torch.inf))

    def _cdf(self, p: Params, y: Tensor) -> Tensor:
        scale, k = p["scale"], p["concentration"]
        positive = y > 0
        log_z = IndependentWeibull._log_ratio(torch.where(positive, y, scale), scale)
        c = -_math.expm1(-torch.exp(k * log_z))
        return torch.where(positive, c, torch.zeros_like(c))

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

    # The entropy and the tails of the latent time T, as for :class:`IndependentWeibull`.

    @staticmethod
    def _latent(p: Params) -> Params:
        return {"scale": p["scale"], "concentration": p["concentration"]}

    def _entropy(self, p: Params) -> Tensor:
        return _LATENT._entropy(self._latent(p))

    def _expected_excess(self, p: Params, k: Tensor) -> Tensor:
        return _LATENT._expected_excess(self._latent(p), k)

    def _tail_means(self, p: Params, levels: list[float], upper: bool) -> Tensor:
        return _LATENT._tail_means(self._latent(p), levels, upper)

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
        return _math.clamp_positive(y)

    def _kl(self, p: Params, q: Params) -> Tensor:
        k1, k2 = p["concentration"], q["concentration"]
        s = k2 / k1
        lg = torch.lgamma(1 + s)
        x = k2 * IndependentWeibull._log_ratio(p["scale"], q["scale"]) + lg
        return _math.expm1_minus(x) + lg - torch.log(s) - _math.EULER_GAMMA * (1 - s)
