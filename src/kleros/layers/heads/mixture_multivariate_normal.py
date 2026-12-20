"""Mixture of multivariate normals with diagonal covariances (a mixture density network)."""

from collections.abc import Sequence

import torch
from torch import Tensor

from kleros import _math
from kleros._typing import Noise, Params
from kleros.layers.heads._base import ParamSpec
from kleros.layers.heads._location_scale import _LocationScaleHead
from kleros.layers.heads._mixture import _MixtureHead
from kleros.layers.heads.multivariate_normal import _vector_shape
from kleros.layers.heads.normal import IndependentNormal

__all__ = ["MixtureMultivariateNormalDiag"]


class MixtureMultivariateNormalDiag(_MixtureHead):
    r"""Mixture of multivariate normals with diagonal covariances over the target vector.

    Maps the network output to the weights of ``K`` components and, for each component,
    the location and scale of every element of the target vector. One component is chosen
    for the **whole** vector, so the elements stay paired: when a target has several
    distinct solutions, such as the joint angles of a robot arm that reach the same point,
    samples come from one solution and never mix elements of two.

    Read more in the :ref:`User Guide <heads-multivariate>`.

    Parameters
    ----------
    num_components : int
        Number of components ``K >= 1``.
    event_shape : int
        Length ``E >= 2`` of the target vector.
    target_loc, target_scale : float or Tensor of shape (E,), default=None
        Standardisation statistics. ``None`` means 0 and 1. See
        :meth:`~kleros.layers.DistributionHead.estimate_target_stats_`.
    min_positive : float, default=1e-6
        Floor of ``scale``, relative to ``target_scale``.
    bisection_steps : int, default=30
        Bisection iterations of the marginal quantiles, unrolled in exported graphs.

    Attributes
    ----------
    num_components : int
        Number of components.
    bisection_steps : int
        Bisection iterations of the marginal quantiles.
    joint_ndims : int
        1: ``log_prob`` is the joint density of the vector.
    input_size : int
        Number of raw features the head expects, ``K (2 E + 1)``.

    Raises
    ------
    ValueError
        If ``event_shape`` is not an int ``E >= 2``, ``num_components < 1``,
        ``bisection_steps < 1``, or another argument is invalid.

    See Also
    --------
    IndependentMixtureNormal : One mixture per element; elements are not paired.
    MultivariateNormalTriL : One component with a full covariance.

    Notes
    -----
    With weights :math:`\pi = \operatorname{softmax}(\text{logits})` (``logits`` of shape
    ``(K,)``, ``"logits_softmax"``, no role), ``loc`` :math:`\mu_{ik}` and ``scale``
    :math:`\sigma_{ik}` of shape ``(E, K)`` (``"real"`` and ``"positive"``, roles
    ``"location"`` and ``"scale"``), the joint density is

    .. math::

        p(y) = \sum_{k=1}^{K} \pi_k \prod_{i=1}^{E}
               \mathcal{N}(y_i \mid \mu_{ik}, \sigma_{ik}^2),

    evaluated with ``logsumexp``. ``log_prob`` is joint, of shape ``batch_shape``. With a
    per-element mask the loss leaves the unobserved elements out of the product, which is
    the exact marginal. ``cdf``, ``mean``, ``stddev`` and quantiles are marginal: element
    ``i`` follows the per-element mixture with the same weights, so the mean is
    :math:`\sum_k \pi_k \mu_{ik}`, the standard deviation uses the centred form, and the
    quantiles use ``bisection_steps`` bisection steps as in
    :class:`IndependentMixtureNormal`. Sampling draws two noise parts, ``"u"`` of shape
    ``()`` for the component of the vector and ``"eps"`` of shape ``(E,)``; ``rsample``
    does not exist, because the component choice is discrete.

    :meth:`~kleros.layers.DistributionHead.expected_excess` is, per element, the weighted sum of the
    normal components' closed forms, non-negative terms. ``upper_cvar`` and ``lower_cvar``
    apply Rockafellar and Uryasev at the bisected quantile: an error of the quantile
    enters to second order.

    References
    ----------
    .. [1] Bishop, C. M. (1994). Mixture density networks. Technical report
       NCRG/94/004, Aston University.

    Examples
    --------
    >>> import torch
    >>> import kleros
    >>> head = kleros.layers.MixtureMultivariateNormalDiag(event_shape=2, num_components=3)
    >>> head.input_size
    15
    >>> # raw is unconstrained; the head applies each constraint, e.g. scale > 0
    >>> params = head(torch.zeros(4, head.input_size))
    >>> params["logits"].shape, params["loc"].shape
    (torch.Size([4, 3]), torch.Size([4, 2, 3]))
    >>> head.log_prob(params, torch.zeros(4, 2)).shape
    torch.Size([4])
    """

    joint_ndims = 1
    _noise_names = ("eps", "u")

    def __init__(
        self,
        *,
        num_components: int,
        event_shape: int | Sequence[int],
        target_loc: float | Tensor | None = None,
        target_scale: float | Tensor | None = None,
        min_positive: float = 1e-6,
        bisection_steps: int = 30,
    ) -> None:
        _vector_shape(type(self).__name__, event_shape)
        super().__init__(
            num_components=num_components,
            event_shape=event_shape,
            target_loc=target_loc,
            target_scale=target_scale,
            min_positive=min_positive,
            bisection_steps=bisection_steps,
        )

    def _make_component(self) -> tuple[_LocationScaleHead, _LocationScaleHead]:
        normal = IndependentNormal()
        return normal, normal

    def _bisection_cdf(self, z: Tensor) -> Tensor:
        # erf: its absolute accuracy suffices for the levels, and ndtr would triple the graph.
        return _math.normal_cdf(z)

    def param_specs(self) -> dict[str, ParamSpec]:
        """Declare ``logits`` ``(K,)``, then ``loc`` and ``scale`` of shape ``(E, K)``.

        The weights are shared by all elements of the vector; the raw layout lists the
        ``K`` logits, then all locations, then all scales, element by element.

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
        >>> head = kleros.layers.MixtureMultivariateNormalDiag(event_shape=2, num_components=3)
        >>> {name: spec.shape for name, spec in head.param_specs().items()}
        {'logits': (3,), 'loc': (2, 3), 'scale': (2, 3)}
        """
        (e,) = self.event_shape
        k = self.num_components
        return {
            "logits": ParamSpec((k,), "logits_softmax"),
            "loc": ParamSpec((e, k), "real", role="location"),
            "scale": ParamSpec((e, k), "positive", role="scale"),
        }

    def _per_element(self, p: Params) -> Params:
        """Distribution parameters of the marginal per-element mixtures."""
        if p["logits"].dim() == p["loc"].dim():  # already per element
            return p
        return {**p, "logits": p["logits"][..., None, :].expand_as(p["loc"])}

    def _component_log_prob(self, p: Params, y: Tensor) -> Tensor:
        """Per-element log densities of every component, ``[B..., E, K]``."""
        scale = p["scale"]
        return _math.normal_log_pdf((y[..., None] - p["loc"]) / scale) - torch.log(scale)

    def _log_prob(self, p: Params, y: Tensor) -> Tensor:
        comp = self._component_log_prob(p, y).sum(-2)
        return torch.logsumexp(torch.log_softmax(p["logits"], -1) + comp, -1)

    def _log_prob_observed(self, p: Params, y: Tensor, observed: Tensor) -> Tensor:
        lp = self._component_log_prob(p, y)
        comp = torch.where(observed[..., None], lp, torch.zeros_like(lp)).sum(-2)
        return torch.logsumexp(torch.log_softmax(p["logits"], -1) + comp, -1)

    def _cdf(self, p: Params, y: Tensor) -> Tensor:
        return super()._cdf(self._per_element(p), y)

    def _mean(self, p: Params) -> Tensor:
        return super()._mean(self._per_element(p))

    def _stddev(self, p: Params) -> Tensor:
        return super()._stddev(self._per_element(p))

    def _quantiles(self, p: Params, levels: list[float]) -> Tensor:
        return super()._quantiles(self._per_element(p), levels)

    def _expected_excess(self, p: Params, k: Tensor) -> Tensor:
        return super()._expected_excess(self._per_element(p), k)

    def _expected_deficit(self, p: Params, k: Tensor) -> Tensor:
        return super()._expected_deficit(self._per_element(p), k)

    def _tail_means(self, p: Params, levels: list[float], upper: bool) -> Tensor:
        return super()._tail_means(self._per_element(p), levels, upper)

    def _noise_tail(self, part: str) -> tuple[int, ...]:
        return () if part == "u" else self.event_shape

    def _draw_noise(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        device: torch.device,
        generator: torch.Generator | None,
    ) -> Noise:
        eps = torch.randn(shape, dtype=dtype, device=device, generator=generator)
        u = torch.rand(shape[:-1], dtype=dtype, device=device, generator=generator)
        return {"eps": eps, "u": u}

    def _transform_noise(self, p: Params, noise: Noise) -> Tensor:
        assert isinstance(noise, dict)
        u, eps = noise["u"], noise["eps"]
        k = self.num_components
        cum = torch.cumsum(torch.softmax(p["logits"], -1), -1)
        index = (cum < u[..., None]).sum(-1).clamp(max=k - 1)  # one component per vector
        shape = tuple(eps.shape) + (k,)
        index = index[..., None, None].expand(shape[:-1] + (1,))
        loc = torch.gather(p["loc"].expand(shape), -1, index)[..., 0]
        scale = torch.gather(p["scale"].expand(shape), -1, index)[..., 0]
        return loc + scale * eps

    def _to_torch(self, p: Params) -> torch.distributions.Distribution:
        loc, scale = p["loc"].movedim(-1, -2), p["scale"].movedim(-1, -2)
        components = torch.distributions.Independent(torch.distributions.Normal(loc, scale), 1)
        return torch.distributions.MixtureSameFamily(
            torch.distributions.Categorical(logits=p["logits"]), components
        )
