"""Mixture of normals per element."""

from collections.abc import Sequence

import torch
from torch import Tensor

from kleros import _math
from kleros._typing import Params
from kleros.layers.heads._location_scale import _LocationScaleHead
from kleros.layers.heads._mixture import _MixtureHead
from kleros.layers.heads.normal import IndependentNormal

__all__ = ["IndependentMixtureNormal"]


class IndependentMixtureNormal(_MixtureHead):
    r"""Mixture of normal distributions, one mixture per target element.

    Maps the network output to the weights, locations and scales of ``K`` normal
    components for every element of the target. It fits multimodal and skewed conditional
    distributions that a single normal cannot, such as a target that is either low or
    high but rarely in between.

    Read more in the :ref:`User Guide <heads-mixture-normal>`.

    Parameters
    ----------
    num_components : int
        Number of components ``K >= 1``.
    event_shape : int or tuple of int, default=()
        Shape of one target. ``()`` means one scalar target per sample.
    target_loc, target_scale : float or Tensor of shape event_shape, default=None
        Standardisation statistics. ``None`` means 0 and 1. See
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
        If ``num_components < 1``, ``bisection_steps < 1``, or another argument is invalid.

    See Also
    --------
    IndependentNormal : One component; closed-form quantiles.

    Notes
    -----
    The density of one element is

    .. math::

        p(y) = \sum_{k=1}^{K} \pi_k \, \mathcal{N}(y \mid \mu_k, \sigma_k^2),
        \qquad \pi = \operatorname{softmax}(\text{logits})

    with ``logits`` (``"logits_softmax"``, no role), ``loc`` :math:`\mu_k` (``"real"``,
    role ``"location"``) and ``scale`` :math:`\sigma_k` (``"positive"``, role
    ``"scale"``), each of shape ``(*event_shape, K)``. It is a mixture **per element**,
    not over the whole target vector. The mean is :math:`\sum_k \pi_k \mu_k` and the
    standard deviation uses the centred form
    :math:`\sqrt{\sum_k \pi_k (\sigma_k^2 + (\mu_k - \text{mean})^2)}`.

    Quantiles have no closed form; they use ``bisection_steps`` bisection steps on the
    ONNX-safe cdf, between the exact bracket ``min_k`` and ``max_k`` of the component
    quantiles. Each step halves the bracket, so 30 steps reach :math:`|F(Q(q)) - q| \le
    10^{-5}` for :math:`q \in [10^{-4}, 1 - 10^{-4}]` unless a scale is near
    ``min_positive``. Every step adds one cdf evaluation to an exported graph. In
    float64, two safeguarded Newton steps follow the bisection, which brings the level
    error from up to 3e-5 (components far apart) to about 1e-12; float32 is at its
    rounding after the bisection and skips them. ``rsample`` does not exist, because the
    component choice is discrete.

    :meth:`~kleros.layers.DistributionHead.crps` has the closed form [2]_

    .. math::

        \mathrm{CRPS} = \sum_i \pi_i A(y - \mu_i, \sigma_i^2)
            - \frac12 \sum_{i, j} \pi_i \pi_j A(\mu_i - \mu_j, \sigma_i^2 + \sigma_j^2)

    with :math:`A(m, s^2) = m \, (2 \Phi(m / s) - 1) + 2 s \varphi(m / s)` the mean of
    :math:`|N(m, s^2)|`, at a cost of :math:`K^2` terms.
    :class:`~kleros.losses.CRPSLoss` trains the head with it, as an alternative to the
    likelihood; the gradient of the score in ``y`` is bounded by 1.

    :meth:`~kleros.layers.DistributionHead.expected_excess` is the weighted sum of the
    components' own closed forms, non-negative terms. ``upper_cvar`` and ``lower_cvar``
    apply Rockafellar and Uryasev at the bisected quantile: an error of the quantile
    enters to second order.

    References
    ----------
    .. [1] Bishop, C. M. (1994). Mixture density networks. Technical report
       NCRG/94/004, Aston University.
    .. [2] Grimit, E. P., Gneiting, T., Berrocal, V. J. and Johnson, N. A. (2006). The
       continuous ranked probability score for circular variables and its application
       to mesoscale forecast ensemble verification. Quarterly Journal of the Royal
       Meteorological Society, 132(621C), 2925-2942. :doi:`10.1256/qj.05.235`

    Examples
    --------
    >>> import torch
    >>> import kleros
    >>> head = kleros.layers.IndependentMixtureNormal(event_shape=1, num_components=3)
    >>> head.input_size
    9
    >>> # raw is unconstrained; the head applies each constraint, e.g. scale > 0
    >>> params = head(torch.zeros(4, head.input_size))
    >>> params["loc"].shape
    torch.Size([4, 1, 3])
    >>> head.quantiles(params, (0.1, 0.9)).shape
    torch.Size([4, 1, 2])
    """

    has_crps = True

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

    def _crps(self, p: Params, y: Tensor) -> Tensor:
        # sum_i w_i E|X_i - y| - sum_ij w_i w_j E|X_i - X_j| / 2, each expectation the
        # absolute mean of a normal: of N(y - loc_i, scale_i^2) and of the difference
        # N(loc_i - loc_j, scale_i^2 + scale_j^2). Every argument is a difference.
        w = torch.softmax(p["logits"], -1)
        loc, scale = p["loc"], p["scale"]
        first = (w * _math.normal_abs_mean(y[..., None] - loc, scale)).sum(-1)
        pair_mean = loc[..., :, None] - loc[..., None, :]
        pair_std = torch.hypot(scale[..., :, None], scale[..., None, :])
        pairs = w[..., :, None] * w[..., None, :] * _math.normal_abs_mean(pair_mean, pair_std)
        # Non-negative; rounding may leave it a few ulp of a far location below 0.
        return (first - 0.5 * pairs.sum((-2, -1))).clamp(min=0)

    def _make_component(self) -> tuple[_LocationScaleHead, _LocationScaleHead]:
        normal = IndependentNormal()
        return normal, normal

    def _bisection_cdf(self, z: Tensor) -> Tensor:
        # erf: its absolute accuracy suffices for the levels, and ndtr would triple the graph.
        return _math.normal_cdf(z)
