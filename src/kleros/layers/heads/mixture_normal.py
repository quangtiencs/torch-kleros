"""Mixture of normals per element."""

from collections.abc import Sequence
from statistics import NormalDist

import torch
from torch import Tensor

from kleros import _math
from kleros._typing import Noise, Params
from kleros.layers.heads._base import DistributionHead, ParamSpec

__all__ = ["IndependentMixtureNormal"]


class IndependentMixtureNormal(DistributionHead):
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
        :meth:`~kleros.layers.DistributionHead.fit_target_stats_`.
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
    quantiles. Each step halves the bracket, so 30 steps reach
    :math:`|F(Q(q)) - q| \le 10^{-5}` for :math:`q \in [10^{-4}, 1 - 10^{-4}]` unless a
    scale is near ``min_positive``. Every step adds one cdf evaluation to an exported
    graph. ``rsample`` does not exist, because the component choice is discrete.

    References
    ----------
    .. [1] Bishop, C. M. (1994). Mixture density networks. Technical report
       NCRG/94/004, Aston University.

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

    _noise_names = ("eps", "u")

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
        if (
            isinstance(num_components, bool)
            or not isinstance(num_components, int)
            or (num_components < 1)
        ):
            raise ValueError(
                f"IndependentMixtureNormal needs an int num_components >= 1, got {num_components!r}"
            )
        if (
            isinstance(bisection_steps, bool)
            or not isinstance(bisection_steps, int)
            or (bisection_steps < 1)
        ):
            raise ValueError(f"bisection_steps must be an int >= 1, got {bisection_steps!r}")
        self.num_components = num_components
        self.bisection_steps = bisection_steps
        super().__init__(
            event_shape=event_shape,
            target_loc=target_loc,
            target_scale=target_scale,
            min_positive=min_positive,
        )

    def param_specs(self) -> dict[str, ParamSpec]:
        """Declare ``logits``, ``loc`` and ``scale``, each of shape ``(*event_shape, K)``.

        The raw layout lists all logits, then all locations, then all scales, each
        flattened row-major with the component index varying fastest.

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
        >>> head = kleros.layers.IndependentMixtureNormal(num_components=2)
        >>> {name: spec.shape for name, spec in head.param_specs().items()}
        {'logits': (2,), 'loc': (2,), 'scale': (2,)}
        """
        shape = self.event_shape + (self.num_components,)
        return {
            "logits": ParamSpec(shape, "logits_softmax"),
            "loc": ParamSpec(shape, "real", role="location"),
            "scale": ParamSpec(shape, "positive", role="scale"),
        }

    def _signature_kwargs(self) -> dict[str, object]:
        return {**super()._signature_kwargs(), "num_components": self.num_components}

    def _constructor_kwargs(self) -> dict[str, object]:
        return {**super()._constructor_kwargs(), "bisection_steps": self.bisection_steps}

    def _log_prob(self, p: Params, y: Tensor) -> Tensor:
        scale = p["scale"]
        z = (y[..., None] - p["loc"]) / scale
        comp = _math.normal_log_pdf(z) - torch.log(scale)
        return torch.logsumexp(torch.log_softmax(p["logits"], -1) + comp, -1)

    def _cdf_at(self, p: Params, x: Tensor, tails: bool = False) -> Tensor:
        """Cdf at points ``x`` of shape ``[B..., *E, S]``; ``tails`` keeps lower-tail accuracy.

        Bisection uses the cheaper ``erf`` form: its absolute accuracy suffices for levels in
        ``[1e-4, 1 - 1e-4]``, and ``ndtr`` would triple the graph of every step.
        """
        w = torch.softmax(p["logits"], -1)[..., None]
        z = (x[..., None, :] - p["loc"][..., None]) / p["scale"][..., None]
        return (w * (_math.ndtr(z) if tails else _math.normal_cdf(z))).sum(-2)

    def _cdf(self, p: Params, y: Tensor) -> Tensor:
        return self._cdf_at(p, y[..., None], tails=True)[..., 0]

    def _mean(self, p: Params) -> Tensor:
        return (torch.softmax(p["logits"], -1) * p["loc"]).sum(-1)

    def _stddev(self, p: Params) -> Tensor:
        w = torch.softmax(p["logits"], -1)
        mean = (w * p["loc"]).sum(-1, keepdim=True)
        var = (w * (p["scale"] ** 2 + (p["loc"] - mean) ** 2)).sum(-1)
        return torch.sqrt(var)

    def _quantiles(self, p: Params, levels: list[float]) -> Tensor:
        loc = p["loc"]
        z = torch.tensor(
            [NormalDist().inv_cdf(q) for q in levels], dtype=loc.dtype, device=loc.device
        )
        component_q = loc[..., None] + p["scale"][..., None] * z  # [B..., *E, K, S]
        lo, hi = component_q.amin(-2), component_q.amax(-2)
        target = torch.tensor(levels, dtype=loc.dtype, device=loc.device)
        return _math.bisect(lambda x: self._cdf_at(p, x), lo, hi, target, self.bisection_steps)

    def _safe_value(self, p: Params) -> Tensor:
        return p["loc"][..., 0]

    def _draw_noise(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        device: torch.device,
        generator: torch.Generator | None,
    ) -> Noise:
        return {
            "eps": torch.randn(shape, dtype=dtype, device=device, generator=generator),
            "u": torch.rand(shape, dtype=dtype, device=device, generator=generator),
        }

    def _transform_noise(self, p: Params, noise: Noise) -> Tensor:
        assert isinstance(noise, dict)
        u, eps = noise["u"], noise["eps"]
        k = self.num_components
        cum = torch.cumsum(torch.softmax(p["logits"], -1), -1)
        index = (cum < u[..., None]).sum(-1, keepdim=True).clamp(max=k - 1)
        shape = tuple(u.shape) + (k,)
        loc = torch.gather(p["loc"].expand(shape), -1, index)[..., 0]
        scale = torch.gather(p["scale"].expand(shape), -1, index)[..., 0]
        return loc + scale * eps

    def _to_torch(self, p: Params) -> torch.distributions.Distribution:
        return torch.distributions.MixtureSameFamily(
            torch.distributions.Categorical(logits=p["logits"]),
            torch.distributions.Normal(p["loc"], p["scale"]),
        )
