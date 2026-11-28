"""Multivariate normal head with a low-rank plus diagonal covariance."""

from collections.abc import Sequence
from statistics import NormalDist

import torch
from torch import Tensor

from kleros import _math
from kleros._typing import Noise, Params
from kleros.layers.heads._base import DistributionHead, ParamSpec
from kleros.layers.heads.multivariate_normal import _vector_shape

__all__ = ["MultivariateNormalLowRank"]


class MultivariateNormalLowRank(DistributionHead):
    r"""Multivariate normal head with a low-rank plus diagonal covariance.

    Maps the network output to the mean vector, a factor :math:`W` of shape ``(E, R)``
    and a diagonal scale :math:`d` of a multivariate normal distribution with covariance
    :math:`W W^\top + \operatorname{diag}(d^2)`. It captures the main correlations of a
    long target vector, such as a load profile or a set of related prices, with a raw
    size that grows linearly in ``E`` instead of quadratically.

    Read more in the :ref:`User Guide <heads-multivariate>`.

    Parameters
    ----------
    event_shape : int
        Length ``E >= 2`` of the target vector.
    rank : int
        Rank ``R >= 1`` of the factor. Usually much smaller than ``E``.
    target_loc, target_scale : float or Tensor of shape (E,), default=None
        Standardisation statistics. ``None`` means 0 and 1. See
        :meth:`~kleros.layers.DistributionHead.fit_target_stats_`.
    min_positive : float, default=1e-6
        Floor of ``scale_diag``, relative to ``target_scale``.

    Attributes
    ----------
    rank : int
        Rank of the factor.
    joint_ndims : int
        1: ``log_prob`` is the joint density of the vector.
    input_size : int
        Number of raw features the head expects, ``E (R + 2)``.

    Raises
    ------
    ValueError
        If ``event_shape`` is not an int ``E >= 2``, ``rank < 1``, or another argument is
        invalid.

    See Also
    --------
    MultivariateNormalTriL : Full covariance, for short vectors.
    IndependentNormal : The limit ``R = 0``: independent elements.

    Notes
    -----
    The distribution parameters are ``loc`` :math:`\mu` (shape ``(E,)``, ``"real"``,
    role ``"location"``), ``cov_factor`` :math:`W` (shape ``(E, R)``, ``"real"``, role
    ``"scale"``: row ``i`` is multiplied by ``target_scale[i]``) and ``scale_diag``
    :math:`d` (shape ``(E,)``, ``"positive"``, role ``"scale"``). With
    :math:`\Sigma = W W^\top + D^2` and :math:`D = \operatorname{diag}(d)`,

    .. math::

        \log p(y) = -\tfrac12 (y - \mu)^\top \Sigma^{-1} (y - \mu)
                    - \tfrac12 \log\det\Sigma - \tfrac{E}{2} \log 2\pi,

    evaluated with the Woodbury identity and the ``R x R`` capacitance matrix
    :math:`C = I + \tilde W^\top \tilde W`, :math:`\tilde W = D^{-1} W`, in
    :math:`O(E R^2)` per sample. Its triangular factor comes from the QR decomposition
    of :math:`[I; \tilde W]`, and the quadratic form is the sum of squares
    :math:`\min_z \lVert \tilde r - \tilde W z \rVert^2 + \lVert z \rVert^2`, so both
    stay accurate when ``scale_diag`` is close to ``min_positive``.

    ``log_prob`` is joint, of shape ``batch_shape``; ``cdf``, ``mean``, ``stddev`` and
    quantiles are marginal, with
    :math:`\sigma_i = \sqrt{\lVert W_{i\cdot} \rVert^2 + d_i^2}`. With a per-element
    mask the loss uses the exact marginal density of the observed elements. Samples are
    :math:`\mu + W \varepsilon_1 + d \odot \varepsilon_2` with two standard normal noise
    parts, ``"factor"`` of shape ``(R,)`` and ``"diag"`` of shape ``(E,)``, so
    ``rsample`` is available.

    Examples
    --------
    >>> import torch
    >>> import kleros
    >>> head = kleros.layers.MultivariateNormalLowRank(event_shape=24, rank=3)
    >>> head.input_size
    120
    >>> # raw is unconstrained; the head keeps scale_diag positive
    >>> params = head(torch.zeros(4, head.input_size))
    >>> params["cov_factor"].shape
    torch.Size([4, 24, 3])
    >>> head.log_prob(params, torch.zeros(4, 24)).shape
    torch.Size([4])
    >>> sorted(head.base_noise(params, (10,)))
    ['diag', 'factor']
    """

    joint_ndims = 1
    has_rsample = True
    _noise_names = ("factor", "diag")

    def __init__(
        self,
        *,
        event_shape: int | Sequence[int],
        rank: int,
        target_loc: float | Tensor | None = None,
        target_scale: float | Tensor | None = None,
        min_positive: float = 1e-6,
    ) -> None:
        _vector_shape(type(self).__name__, event_shape)
        if isinstance(rank, bool) or not isinstance(rank, int) or rank < 1:
            raise ValueError(
                f"MultivariateNormalLowRank expects an int rank >= 1, got {rank!r}; use "
                "IndependentNormal for rank 0"
            )
        self.rank = rank
        super().__init__(
            event_shape=event_shape,
            target_loc=target_loc,
            target_scale=target_scale,
            min_positive=min_positive,
        )

    def _signature_kwargs(self) -> dict[str, object]:
        return {**super()._signature_kwargs(), "rank": self.rank}

    def param_specs(self) -> dict[str, ParamSpec]:
        """Declare ``loc`` ``(E,)``, ``cov_factor`` ``(E, R)`` and ``scale_diag`` ``(E,)``.

        ``cov_factor`` and ``scale_diag`` both have the role ``"scale"``: row ``i`` of the
        factor and element ``i`` of the diagonal are multiplied by ``target_scale[i]``.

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
        >>> head = kleros.layers.MultivariateNormalLowRank(event_shape=4, rank=2)
        >>> head.param_specs()["cov_factor"]
        ParamSpec(shape=(4, 2), constraint='real', role='scale')
        """
        (e,) = self.event_shape
        return {
            "loc": ParamSpec((e,), "real", role="location"),
            "cov_factor": ParamSpec((e, self.rank), "real", role="scale"),
            "scale_diag": ParamSpec((e,), "positive", role="scale"),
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
        >>> kleros.layers.MultivariateNormalLowRank(event_shape=4, rank=1).default_summaries()
        ('mean', 'stddev')
        """
        return ("mean", "stddev")

    def _woodbury(self, w: Tensor, d: Tensor, r: Tensor, n: Tensor | int) -> Tensor:
        """Log density of residuals ``r`` under ``W W^T + diag(d^2)``, ``n`` elements."""
        wt = w / d[..., None]
        rt = r / d
        eye = torch.eye(self.rank, dtype=w.dtype, device=w.device).expand(wt.shape[:-2] + (-1, -1))
        # C = I + Wt' Wt = R' R from the QR of [I; Wt]: forming Wt' Wt would square its
        # condition number, which breaks the Cholesky factor when d is near min_positive.
        _, rfac = torch.linalg.qr(torch.cat([eye, wt], -2))
        b = wt.transpose(-1, -2) @ rt[..., None]
        u = torch.linalg.solve_triangular(rfac.transpose(-1, -2), b, upper=False)
        z: Tensor = torch.linalg.solve_triangular(rfac, u, upper=True)[..., 0]
        # rt' (I + Wt Wt')^-1 rt = min_z |rt - Wt z|^2 + |z|^2: a sum of squares, so no
        # cancellation, and an error in z changes it only to second order.
        e = rt - (wt @ z[..., None])[..., 0]
        maha = (e * e).sum(-1) + (z * z).sum(-1)
        diag = torch.diagonal(rfac, dim1=-2, dim2=-1).abs()
        log_det = torch.log(d).sum(-1) + torch.log(diag).sum(-1)
        return -0.5 * maha - log_det - n * _math.LOG_SQRT_2PI

    def _log_prob(self, p: Params, y: Tensor) -> Tensor:
        return self._woodbury(p["cov_factor"], p["scale_diag"], y - p["loc"], self.event_shape[0])

    def _log_prob_observed(self, p: Params, y: Tensor, observed: Tensor) -> Tensor:
        # Unobserved elements get W = 0, d = 1 and residual 0: they add nothing.
        m = observed.to(p["loc"].dtype)
        w = p["cov_factor"] * m[..., None]
        d = torch.where(observed, p["scale_diag"], torch.ones_like(p["scale_diag"]))
        return self._woodbury(w, d, (y - p["loc"]) * m, m.sum(-1))

    def _sigma(self, p: Params) -> Tensor:
        w, d = p["cov_factor"], p["scale_diag"]
        return torch.sqrt((w * w).sum(-1) + d * d)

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

    def _noise_tail(self, part: str) -> tuple[int, ...]:
        return (self.rank,) if part == "factor" else self.event_shape

    def _draw_noise(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        device: torch.device,
        generator: torch.Generator | None,
    ) -> Noise:
        factor = torch.randn(
            shape[:-1] + (self.rank,), dtype=dtype, device=device, generator=generator
        )
        diag = torch.randn(shape, dtype=dtype, device=device, generator=generator)
        return {"factor": factor, "diag": diag}

    def _transform_noise(self, p: Params, noise: Noise) -> Tensor:
        assert isinstance(noise, dict)
        lowrank = (p["cov_factor"] @ noise["factor"][..., None])[..., 0]
        return p["loc"] + lowrank + p["scale_diag"] * noise["diag"]

    def _to_torch(self, p: Params) -> torch.distributions.Distribution:
        d = p["scale_diag"]
        return torch.distributions.LowRankMultivariateNormal(p["loc"], p["cov_factor"], d * d)
