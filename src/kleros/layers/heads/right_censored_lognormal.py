"""Right-censored log-normal survival distribution head."""

from collections.abc import Sequence
from statistics import NormalDist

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
from kleros.layers.heads.lognormal import IndependentLogNormal

__all__ = ["IndependentRightCensoredLogNormal"]


# Holds no weights: its hooks give the entropy and the tails of the latent time.
_LATENT = IndependentLogNormal()


class IndependentRightCensoredLogNormal(DistributionHead):
    r"""Right-censored log-normal distribution head for survival times.

    Maps the network output to the location and scale of ``log T`` for an independent
    log-normal survival time distribution, trained with the right-censored survival
    likelihood [1]_. Each target carries a known ``uncensored`` indicator: ``1`` when
    the time ``y`` itself was observed (contributes the log density) and ``0`` when the
    target is right-censored at ``y``, known only to exceed it (contributes the log
    survival probability :math:`\log P(T > y)`). Unlike Weibull, the log-normal hazard
    rises and then falls.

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
    target_loc, target_scale : float or Tensor of shape event_shape, default=None
        Standardisation statistics **of** ``log y``. ``None`` means 0 and 1. See
        :meth:`~kleros.layers.DistributionHead.estimate_target_stats_`, which takes ``y``
        and applies the log itself.
    min_positive : float, default=1e-6
        Floor of ``scale``, relative to ``target_scale``.

    Attributes
    ----------
    input_size : int
        Number of raw features the head expects, ``2 * prod(event_shape)``.
    uncensored : Tensor of shape event_shape or None
        The constructor default of the indicator.

    Raises
    ------
    ValueError
        If ``uncensored`` is not in ``{0, 1}``, or another argument is invalid.

    See Also
    --------
    IndependentRightCensoredWeibull : Weibull survival head with monotone hazard.
    IndependentLogNormal : Uncensored log-normal head.

    Notes
    -----
    The support is :math:`y > 0` with :math:`e \in \{0, 1\}` = ``uncensored``
    (``source="known"``). With :math:`\mu` = ``loc`` (``"real"``, role ``"location"``),
    :math:`\sigma` = ``scale`` (``"positive"``, role ``"scale"``) and
    :math:`z = (\log y - \mu) / \sigma`, the log likelihood is

    .. math::

        \log p(y, e) =
        \begin{cases}
            \log \varphi(z) - \log \sigma - \log y & e = 1 \\
            \log \Phi(-z) & e = 0
        \end{cases}

    using the asymptotically accurate ``log_ndtr`` for the right-censored term so
    float32 gradients remain exact far in the right tail. Predictive summaries
    (``mean``, ``stddev``, ``cdf``, ``quantiles``, ``sample``, ``rsample``) are those of
    the latent uncensored survival time :math:`T \sim \mathrm{LogNormal}(\mu, \sigma)`:
    mean :math:`\exp(\mu + \sigma^2 / 2)`, quantiles :math:`\exp(\mu + \sigma z_q)`
    (exact tier), and samples :math:`\exp(\mu + \sigma \varepsilon)`. ``rsample`` is
    available. ``to_torch`` raises ``NotImplementedError`` because the right-censored
    likelihood is not a density when ``uncensored = 0``.

    :meth:`~kleros.layers.DistributionHead.kl_divergence` has a closed form between two
    parameter sets of the latent log-normal distribution.

    :meth:`~kleros.layers.DistributionHead.entropy`,
    :meth:`~kleros.layers.DistributionHead.expected_excess`, ``upper_cvar`` and
    ``lower_cvar`` are those of the latent time :math:`T`, as for :class:`IndependentLogNormal`;
    ``uncensored`` does not enter them.

    References
    ----------
    .. [1] Kalbfleisch, J. D. and Prentice, R. L. (2002). *The Statistical Analysis of
       Failure Time Data*, 2nd edition. Wiley. :doi:`10.1002/9781118032985`

    Examples
    --------
    >>> import torch
    >>> import kleros
    >>> head = kleros.layers.IndependentRightCensoredLogNormal(event_shape=1)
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
        target_loc: float | Tensor | None = None,
        target_scale: float | Tensor | None = None,
        min_positive: float = 1e-6,
    ) -> None:
        check_uncensored(type(self).__name__, uncensored)
        super().__init__(
            event_shape=event_shape,
            target_loc=target_loc,
            target_scale=target_scale,
            min_positive=min_positive,
        )
        self._register_known_default("uncensored", uncensored)

    def param_specs(self) -> dict[str, ParamSpec]:
        """Declare ``loc``, ``scale`` and the known ``uncensored`` indicator.

        ``loc`` and ``scale`` describe ``log y`` with affine standardisation;
        ``uncensored`` has ``source="known"``.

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
        >>> list(kleros.layers.IndependentRightCensoredLogNormal().param_specs())
        ['loc', 'scale', 'uncensored']
        """
        e = self.event_shape
        return {
            "loc": ParamSpec(e, "real", role="location"),
            "scale": ParamSpec(e, "positive", role="scale"),
            "uncensored": ParamSpec(e, "real", source="known"),
        }

    def _target_transform(self, y: Tensor) -> Tensor:
        return torch.log(y)

    def _in_support(self, y: Tensor) -> Tensor:
        return torch.isfinite(y) & (y > 0)

    def _in_support_given(self, p: Params, y: Tensor, observed: Tensor) -> Tensor:
        return self._in_support(y) & valid_indicator(p)

    def _loss_warnings(self, p: Params, y: Tensor, observed: Tensor) -> list[str]:
        return uncensored_warnings(type(self).__name__, p, observed)

    def _log_prob(self, p: Params, y: Tensor) -> Tensor:
        loc, scale, unc = p["loc"], p["scale"], p["uncensored"]
        valid = (y > 0) & valid_indicator(p)
        log_y = torch.log(torch.where(valid, y, torch.ones_like(y)))
        z = (log_y - loc) / scale
        lp_obs = _math.normal_log_pdf(z) - torch.log(scale) - log_y
        lp_cens = _math.log_ndtr(-z)
        lp = torch.where(unc == 1, lp_obs, lp_cens)
        return torch.where(valid, lp, torch.full_like(lp, -torch.inf))

    def _cdf(self, p: Params, y: Tensor) -> Tensor:
        positive = y > 0
        log_y = torch.log(torch.where(positive, y, torch.ones_like(y)))
        c = _math.ndtr((log_y - p["loc"]) / p["scale"])
        return torch.where(positive, c, torch.zeros_like(c))

    def _mean(self, p: Params) -> Tensor:
        return torch.exp(p["loc"] + 0.5 * p["scale"] ** 2)

    def _stddev(self, p: Params) -> Tensor:
        s2 = p["scale"] ** 2
        return torch.exp(p["loc"] + 0.5 * s2) * torch.sqrt(_math.expm1(s2))

    def _quantiles(self, p: Params, levels: list[float]) -> Tensor:
        loc = p["loc"]
        z = torch.tensor(
            [NormalDist().inv_cdf(q) for q in levels], dtype=loc.dtype, device=loc.device
        )
        return torch.exp(loc[..., None] + p["scale"][..., None] * z)

    # The entropy and the tails of the latent time T, as for :class:`IndependentLogNormal`.

    @staticmethod
    def _latent(p: Params) -> Params:
        return {"loc": p["loc"], "scale": p["scale"]}

    def _entropy(self, p: Params) -> Tensor:
        return _LATENT._entropy(self._latent(p))

    def _expected_excess(self, p: Params, k: Tensor) -> Tensor:
        return _LATENT._expected_excess(self._latent(p), k)

    def _tail_means(self, p: Params, levels: list[float], upper: bool) -> Tensor:
        return _LATENT._tail_means(self._latent(p), levels, upper)

    def _safe_value(self, p: Params) -> Tensor:
        return torch.exp(p["loc"].clamp(-80, 80))

    def _draw_noise(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        device: torch.device,
        generator: torch.Generator | None,
    ) -> Noise:
        return torch.randn(shape, dtype=dtype, device=device, generator=generator)

    def _transform_noise(self, p: Params, noise: Noise) -> Tensor:
        assert isinstance(noise, Tensor)
        return torch.exp(p["loc"] + p["scale"] * noise)

    def _to_support(self, y: Tensor) -> Tensor:
        return _math.clamp_positive(y)

    def _kl(self, p: Params, q: Params) -> Tensor:
        s1, s2 = p["scale"], q["scale"]
        u, d = (s1 - s2) / s2, (p["loc"] - q["loc"]) / s2
        return _math.phi_ratio(s1, s2) + 0.5 * (u * u + d * d)
