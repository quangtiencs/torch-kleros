"""Mixture of log-normal distributions per element."""

from collections.abc import Sequence

from torch import Tensor

from kleros import _math
from kleros.layers.heads._location_scale import _LocationScaleHead
from kleros.layers.heads._mixture import _MixtureHead
from kleros.layers.heads.lognormal import IndependentLogNormal
from kleros.layers.heads.normal import IndependentNormal

__all__ = ["IndependentMixtureLogNormal"]


class IndependentMixtureLogNormal(_MixtureHead):
    r"""Mixture of log-normal distributions, one mixture per target element.

    Maps the network output to the weights, locations and scales of ``K`` log-normal
    components for every element of the target. It suits positive targets with several
    regimes, such as transaction amounts that cluster around a few typical sizes.

    Read more in the :ref:`User Guide <heads-mixture-normal>`.

    Parameters
    ----------
    num_components : int
        Number of components ``K >= 1``.
    event_shape : int or tuple of int, default=()
        Shape of one target. ``()`` means one scalar target per sample.
    target_loc, target_scale : float or Tensor of shape event_shape, default=None
        Standardisation statistics of ``log y``. ``None`` means 0 and 1. See
        :meth:`~kleros.layers.DistributionHead.estimate_target_stats_`.
    min_positive : float, default=1e-6
        Floor of ``scale``, relative to ``target_scale``.
    bisection_steps : int, default=30
        Bisection iterations of the quantiles, unrolled in exported graphs.

    Attributes
    ----------
    num_components : int
        Number of components.
    bisection_steps : int
        Bisection iterations of the quantiles.
    input_size : int
        Number of raw features the head expects, ``3 * K * prod(event_shape)``.

    Raises
    ------
    ValueError
        If ``num_components < 1``, ``bisection_steps < 1``, or another argument
        is invalid.

    See Also
    --------
    IndependentMixtureNormal : Normal components.
    IndependentLogNormal : One component; closed-form quantiles.

    Notes
    -----
    The density of one element is

    .. math::

        p(y) = \sum_{k=1}^{K} \pi_k \, f(y \mid \mu_k, \sigma_k),
        \qquad \pi = \operatorname{softmax}(\text{logits})

    with :math:`f` the log-normal density of :class:`IndependentLogNormal`, ``logits``
    (``"logits_softmax"``, no role), ``loc`` :math:`\mu_k` (``"real"``, role
    ``"location"``) and ``scale`` :math:`\sigma_k` (``"positive"``, role ``"scale"``),
    each of shape ``(*event_shape, K)``. It is a mixture per element, not over the whole
    target vector. The support is :math:`y > 0`, and ``loc`` and ``scale`` describe
    ``log y``: the head applies the log itself, includes its Jacobian in the NLL and
    estimates its statistics on ``log y``. Each component has mean :math:`\exp(\mu_k +
    \sigma_k^2 / 2)`. The standard deviation uses the centred form :math:`\sqrt{\sum_k
    \pi_k (s_k^2 + (m_k - \text{mean})^2)}` with the component means :math:`m_k` and
    standard deviations :math:`s_k`.

    Quantiles bisect the ONNX-safe cdf for ``bisection_steps`` steps between the exact
    bracket ``min_k`` and ``max_k`` of the component quantiles; they meet the "erf" tier
    :math:`|F(Q(q)) - q| \le 10^{-5}`. Out-of-support targets (``y <= 0``) have
    ``log_prob = -inf``. Every step adds one cdf evaluation to an exported graph. In
    float64, two safeguarded Newton steps follow the bisection, which brings the level
    error from up to 3e-5 (components far apart) to about 1e-12; float32 is at its
    rounding after the bisection and skips them. ``rsample`` does not exist, because the
    component choice is discrete.

    Examples
    --------
    >>> import torch
    >>> import kleros
    >>> head = kleros.layers.IndependentMixtureLogNormal(num_components=3, event_shape=1)
    >>> head.input_size
    9
    >>> # raw is unconstrained; the head applies each constraint, e.g. scale > 0
    >>> params = head(torch.zeros(4, head.input_size))
    >>> head.quantiles(params, (0.1, 0.9)).shape
    torch.Size([4, 1, 2])
    """

    _log_target = True

    def __init__(
        self,
        *,
        num_components: int,
        event_shape: int | Sequence[int] = (),
        target_loc: float | Tensor | None = None,
        target_scale: float | Tensor | None = None,
        min_positive: float = 1e-6,
        bisection_steps: int = 30,
    ) -> None:
        super().__init__(
            num_components=num_components,
            event_shape=event_shape,
            target_loc=target_loc,
            target_scale=target_scale,
            min_positive=min_positive,
            bisection_steps=bisection_steps,
        )

    def _make_component(self) -> tuple[_LocationScaleHead, _LocationScaleHead]:
        return IndependentNormal(), IndependentLogNormal()

    def _to_support(self, y: Tensor) -> Tensor:
        # A positive support: draws that round to 0 or overflow stay inside.
        return _math.clamp_positive(y)
