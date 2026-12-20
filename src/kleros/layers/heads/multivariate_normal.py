"""Multivariate normal head with a full covariance (Cholesky factor)."""

import math
from collections.abc import Sequence
from statistics import NormalDist

import torch
from torch import Tensor

from kleros import _math
from kleros._typing import Noise, Params
from kleros.layers.heads._base import DistributionHead, ParamSpec
from kleros.layers.heads._location_scale import _LocationScaleHead, _MarginalRisk

__all__ = ["MultivariateNormalTriL"]


def _vector_shape(name: str, event_shape: int | Sequence[int]) -> int:
    shape = (event_shape,) if isinstance(event_shape, int) else tuple(event_shape)
    if len(shape) != 1 or not isinstance(shape[0], int) or shape[0] < 2:
        raise ValueError(
            f"{name} models one random vector: event_shape must be an int E >= 2, got "
            f"{event_shape!r}"
        )
    return shape[0]


# The entropy of the standard normal per dimension, (1 + log 2 pi) / 2.
HALF_LOG_2PI_E = 0.5 * (1 + math.log(2 * math.pi))


def tril_log_det(lower: Tensor) -> Tensor:
    """Return ``log det L`` of a lower triangular factor with a positive diagonal."""
    return torch.log(torch.diagonal(lower, dim1=-2, dim2=-1)).sum(-1)


def tril_whiten(lower: Tensor, diff: Tensor) -> tuple[Tensor, Tensor]:
    """Return ``u = L^-1 diff`` and ``log det L`` for a lower Cholesky factor ``L``.

    ``|u|^2`` is the Mahalanobis term; it is left to the caller, which may avoid squaring.
    """
    x: Tensor = torch.linalg.solve_triangular(lower, diff[..., None], upper=False)[..., 0]
    log_det = torch.log(torch.diagonal(lower, dim1=-2, dim2=-1)).sum(-1)
    return x, log_det


def tril_whiten_observed(lower: Tensor, diff: Tensor, observed: Tensor) -> tuple[Tensor, Tensor]:
    """Return the terms of :func:`tril_whiten` for the observed elements only.

    The covariance ``M L L' M + (I - M)`` gives the other elements identity rows and
    columns, and their residual 0 adds nothing. Its triangular factor comes from the QR of
    ``[M L, I - M]'``, never from ``L L'`` itself, whose condition number is squared.
    """
    m = observed.to(lower.dtype)
    eye = torch.eye(lower.shape[-1], dtype=lower.dtype, device=lower.device)
    stacked = torch.cat([lower * m[..., None], eye * (1 - m)[..., None]], -1)
    _, rfac = torch.linalg.qr(stacked.transpose(-1, -2))
    x: Tensor = torch.linalg.solve_triangular(
        rfac.transpose(-1, -2), (diff * m)[..., None], upper=False
    )[..., 0]
    diag = torch.diagonal(rfac, dim1=-2, dim2=-1).abs()
    return x, torch.log(diag).sum(-1)


class MultivariateNormalTriL(_MarginalRisk, DistributionHead):
    r"""Multivariate normal head with a full covariance, through its Cholesky factor.

    Maps the network output to the mean vector and the lower-triangular Cholesky factor
    of the covariance of a multivariate normal distribution. Unlike the ``Independent``
    heads it models correlations between the target elements, so the joint likelihood,
    joint samples and the uncertainty of sums or differences of elements are right.

    Read more in the :ref:`User Guide <heads-multivariate>`.

    Parameters
    ----------
    event_shape : int
        Length ``E >= 2`` of the target vector.
    target_loc, target_scale : float or Tensor of shape (E,), default=None
        Standardisation statistics. ``None`` means 0 and 1. See
        :meth:`~kleros.layers.DistributionHead.estimate_target_stats_`.
    min_positive : float, default=1e-6
        Floor of the diagonal of ``scale_tril``, relative to ``target_scale``.

    Attributes
    ----------
    joint_ndims : int
        1: ``log_prob`` is the joint density of the vector.
    input_size : int
        Number of raw features the head expects, ``E + E (E + 1) / 2``.

    Raises
    ------
    ValueError
        If ``event_shape`` is not an int ``E >= 2``, or another argument is invalid.

    See Also
    --------
    MultivariateNormalLowRank : Low-rank plus diagonal covariance, for large ``E``.
    IndependentNormal : Independent elements.

    Notes
    -----
    With :math:`\mu` = ``loc`` (shape ``(E,)``, ``"real"``, role ``"location"``)
    and :math:`L` = ``scale_tril`` (shape ``(E, E)``, ``"lower_cholesky"``, role
    ``"scale"``), the covariance is :math:`\Sigma = L L^\top` and

    .. math::

        \log p(y) = -\tfrac12 \lVert L^{-1}(y - \mu) \rVert^2 - \sum_i \log L_{ii}
                    - \tfrac{E}{2} \log 2\pi.

    ``log_prob`` and ``nll`` are joint, of shape ``batch_shape``; ``cdf``, ``mean``,
    ``stddev`` and quantiles are marginal, per element, with
    :math:`\sigma_i = \lVert L_{i\cdot} \rVert`. The role ``"scale"`` multiplies
    row ``i`` of ``scale_tril`` by ``target_scale[i]``. The raw layout holds ``loc`` and then the
    lower triangle of ``scale_tril``, row by row. With a per-element mask, the loss uses
    the exact marginal density of the observed elements, through the QR decomposition of
    the masked factor, so it never forms :math:`L L^\top`. Samples are
    :math:`\mu + L \varepsilon` with standard normal :math:`\varepsilon`, so ``rsample``
    is available. The raw size grows as :math:`E^2`; for large ``E`` prefer
    :class:`MultivariateNormalLowRank`.

    :meth:`~kleros.layers.DistributionHead.kl_divergence` has a closed form between two
    parameter sets of this head, centred so that it stays accurate when they are close.

    :meth:`~kleros.layers.DistributionHead.entropy` is joint,
    :math:`\sum_i \log L_{ii} + \tfrac{E}{2} \log(2 \pi e)`.
    The expected excess and the conditional values at risk are those of the normal
    marginals: :math:`\mu_i \pm \sigma_i \varphi(z_\alpha)/(1 - \alpha)` and
    :math:`/\alpha` for the tails.

    Examples
    --------
    >>> import torch
    >>> import kleros
    >>> head = kleros.layers.MultivariateNormalTriL(event_shape=3)
    >>> head.input_size
    9
    >>> # raw is unconstrained; the head keeps the diagonal of scale_tril positive
    >>> params = head(torch.zeros(4, head.input_size))
    >>> params["scale_tril"].shape
    torch.Size([4, 3, 3])
    >>> head.log_prob(params, torch.zeros(4, 3)).shape
    torch.Size([4])
    """

    has_kl = True
    has_entropy = True

    joint_ndims = 1
    has_rsample = True

    def __init__(
        self,
        *,
        event_shape: int | Sequence[int],
        target_loc: float | Tensor | None = None,
        target_scale: float | Tensor | None = None,
        min_positive: float = 1e-6,
    ) -> None:
        _vector_shape(type(self).__name__, event_shape)
        super().__init__(
            event_shape=event_shape,
            target_loc=target_loc,
            target_scale=target_scale,
            min_positive=min_positive,
        )

    def param_specs(self) -> dict[str, ParamSpec]:
        """Declare ``loc`` of shape ``(E,)`` and ``scale_tril`` of shape ``(E, E)``.

        ``scale_tril`` uses the ``"lower_cholesky"`` constraint, which stores only the lower
        triangle in the raw layout, and the role ``"scale"``.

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
        >>> kleros.layers.MultivariateNormalTriL(event_shape=2).param_specs()["scale_tril"]
        ParamSpec(shape=(2, 2), constraint='lower_cholesky', role='scale')
        """
        (e,) = self.event_shape
        return {
            "loc": ParamSpec((e,), "real", role="location"),
            "scale_tril": ParamSpec((e, e), "lower_cholesky", role="scale"),
        }

    def default_summaries(self) -> tuple[str, ...]:
        """Return ``("mean", "stddev")``, both marginal.

        The default quantiles ``p50`` and ``p90`` are marginal too.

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
        >>> kleros.layers.MultivariateNormalTriL(event_shape=2).default_summaries()
        ('mean', 'stddev')
        """
        return ("mean", "stddev")

    def _log_prob(self, p: Params, y: Tensor) -> Tensor:
        u, log_det = tril_whiten(p["scale_tril"], y - p["loc"])
        return -0.5 * (u * u).sum(-1) - log_det - self.event_shape[0] * _math.LOG_SQRT_2PI

    def _log_prob_observed(self, p: Params, y: Tensor, observed: Tensor) -> Tensor:
        # Exact marginal of the observed elements (see tril_whiten_observed).
        u, log_det = tril_whiten_observed(p["scale_tril"], y - p["loc"], observed)
        n = observed.to(u.dtype).sum(-1)
        return -0.5 * (u * u).sum(-1) - log_det - n * _math.LOG_SQRT_2PI

    def _sigma(self, p: Params) -> Tensor:
        lower = p["scale_tril"]
        return torch.sqrt((lower * lower).sum(-1))

    def _cdf(self, p: Params, y: Tensor) -> Tensor:
        return _math.ndtr((y - p["loc"]) / self._sigma(p))

    def _mean(self, p: Params) -> Tensor:
        return p["loc"]

    def _stddev(self, p: Params) -> Tensor:
        return self._sigma(p)

    def _quantiles(self, p: Params, levels: list[float]) -> Tensor:
        loc = p["loc"]
        z = torch.tensor(
            [NormalDist().inv_cdf(q) for q in levels], dtype=loc.dtype, device=loc.device
        )
        return loc[..., None] + self._sigma(p)[..., None] * z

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
        return p["loc"] + (p["scale_tril"] @ noise[..., None])[..., 0]

    def _to_torch(self, p: Params) -> torch.distributions.Distribution:
        return torch.distributions.MultivariateNormal(p["loc"], scale_tril=p["scale_tril"])

    def _entropy(self, p: Params) -> Tensor:
        return tril_log_det(p["scale_tril"]) + self.event_shape[0] * HALF_LOG_2PI_E

    def _marginal(self, p: Params) -> tuple[Tensor, Tensor]:
        return p["loc"], self._sigma(p)

    @property
    def _standard_head(self) -> _LocationScaleHead:
        from kleros.layers.heads.normal import standard_normal

        return standard_normal()

    def _kl(self, p: Params, q: Params) -> Tensor:
        # With M = L2^-1 L1 (lower triangular, diag M = diag L1 / diag L2):
        # (sum_i phi(M_ii^2) + sum_{i>j} M_ij^2 + |L2^-1 (m1 - m2)|^2) / 2, all non-negative.
        l1, l2 = p["scale_tril"], q["scale_tril"]
        m: Tensor = torch.linalg.solve_triangular(l2, l1, upper=False)
        d1 = torch.diagonal(l1, dim1=-2, dim2=-1)
        d2 = torch.diagonal(l2, dim1=-2, dim2=-1)
        off = torch.tril(m, -1)
        z: Tensor = torch.linalg.solve_triangular(
            l2, (p["loc"] - q["loc"])[..., None], upper=False
        )[..., 0]
        diag = _math.phi_ratio(d1 * d1, d2 * d2).sum(-1)
        return 0.5 * (diag + (off * off).sum((-2, -1)) + (z * z).sum(-1))
