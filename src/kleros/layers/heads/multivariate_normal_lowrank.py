"""Multivariate normal head with a low-rank plus diagonal covariance."""

from collections.abc import Sequence
from statistics import NormalDist

import torch
from torch import Tensor

from kleros import _math
from kleros._typing import Noise, Params
from kleros.layers.heads._base import DistributionHead, ParamSpec
from kleros.layers.heads._location_scale import _LocationScaleHead, _MarginalRisk
from kleros.layers.heads.multivariate_normal import HALF_LOG_2PI_E, _vector_shape

__all__ = ["MultivariateNormalLowRank"]


def woodbury_whiten(w: Tensor, d: Tensor, r: Tensor) -> tuple[Tensor, Tensor]:
    """Return ``u`` with ``|u|^2 = r' S^-1 r``, and ``log sqrt(det S)``, for ``S = W W' + D^2``.

    ``u`` has ``E + R`` elements; ``|u|^2`` is left to the caller, which may avoid squaring.
    """
    wt = w / d[..., None]
    rt = r / d
    rank = w.shape[-1]
    eye = torch.eye(rank, dtype=w.dtype, device=w.device).expand(wt.shape[:-2] + (-1, -1))
    # C = I + Wt' Wt = R' R from the QR of [I; Wt]: forming Wt' Wt would square its
    # condition number, which breaks the Cholesky factor when d is near min_positive.
    _, rfac = torch.linalg.qr(torch.cat([eye, wt], -2))
    b = wt.transpose(-1, -2) @ rt[..., None]
    u = torch.linalg.solve_triangular(rfac.transpose(-1, -2), b, upper=False)
    z: Tensor = torch.linalg.solve_triangular(rfac, u, upper=True)[..., 0]
    # rt' (I + Wt Wt')^-1 rt = min_z |rt - Wt z|^2 + |z|^2: a sum of squares, so no
    # cancellation, and an error in z changes it only to second order.
    e = rt - (wt @ z[..., None])[..., 0]
    diag = torch.diagonal(rfac, dim1=-2, dim2=-1).abs()
    return torch.cat([e, z], -1), torch.log(d).sum(-1) + torch.log(diag).sum(-1)


def capacitance_log_det(wt: Tensor) -> Tensor:
    """Return ``log sqrt(det(I + Wt' Wt))`` for ``Wt`` of shape ``[..., E, R]``.

    Served, so ONNX-safe: the diagonal of the triangular factor of ``[I; Wt]`` by
    classical Gram-Schmidt with one reorthogonalisation, unrolled over the ``R``
    columns, since ONNX has no QR. As the QR of :func:`woodbury_whiten` it never forms
    ``Wt' Wt``, whose condition number is squared; every diagonal element is at least 1.
    """
    rank = wt.shape[-1]
    eye = torch.eye(rank, dtype=wt.dtype, device=wt.device).expand(wt.shape[:-2] + (-1, -1))
    a = torch.cat([eye, wt], -2)
    basis: list[Tensor] = []
    log_det = torch.zeros_like(wt[..., 0, 0])
    for j in range(rank):
        v = a[..., j]
        if basis:
            q = torch.stack(basis, -1)
            for _ in range(2):
                v = v - (q @ (q.transpose(-1, -2) @ v[..., None]))[..., 0]
        sq = (v * v).sum(-1)
        log_det = log_det + 0.5 * torch.log(sq)
        basis.append(v * torch.rsqrt(sq)[..., None])
    return log_det


def low_rank_log_det(w: Tensor, d: Tensor) -> Tensor:
    """Return ``log sqrt(det(W W' + D^2))`` from :func:`capacitance_log_det`."""
    return torch.log(d).sum(-1) + capacitance_log_det(w / d[..., None])


def woodbury_whiten_observed(
    w: Tensor, d: Tensor, r: Tensor, observed: Tensor
) -> tuple[Tensor, Tensor]:
    """Return the terms of :func:`woodbury_whiten` for the observed elements only.

    Unobserved elements get ``W = 0``, ``d = 1`` and residual 0: they add nothing.
    """
    m = observed.to(w.dtype)
    d = torch.where(observed, d, torch.ones_like(d))
    return woodbury_whiten(w * m[..., None], d, r * m)


class MultivariateNormalLowRank(_MarginalRisk, DistributionHead):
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
        :meth:`~kleros.layers.DistributionHead.estimate_target_stats_`.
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

    :meth:`~kleros.layers.DistributionHead.kl_divergence` has a closed form between two
    parameter sets of this head, centred so that it stays accurate when they are close.

    :meth:`~kleros.layers.DistributionHead.entropy` is joint,
    :math:`\tfrac12 \log\det\Sigma + \tfrac{E}{2} \log(2 \pi e)` with
    :math:`\tfrac12 \log\det\Sigma = \sum_i \log d_i + \tfrac12 \log\det C`. Served
    graphs have no QR, so the diagonal of the factor of :math:`[I; \tilde W]` comes from
    Gram-Schmidt with one reorthogonalisation, unrolled over the ``R`` columns: it never
    forms :math:`C` and keeps an error of 1e-5 in float32 with ``scale_diag`` at 1e-6 of
    the factor and nearly parallel columns, where the Cholesky factor of :math:`C` that
    ``torch.distributions`` uses fails.
    The expected excess and the conditional values at risk are those of the normal
    marginals: :math:`\mu_i \pm \sigma_i \varphi(z_\alpha)/(1 - \alpha)` and
    :math:`/\alpha` for the tails.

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

    has_kl = True
    has_entropy = True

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

    def _log_prob(self, p: Params, y: Tensor) -> Tensor:
        u, log_det = woodbury_whiten(p["cov_factor"], p["scale_diag"], y - p["loc"])
        return -0.5 * (u * u).sum(-1) - log_det - self.event_shape[0] * _math.LOG_SQRT_2PI

    def _log_prob_observed(self, p: Params, y: Tensor, observed: Tensor) -> Tensor:
        u, log_det = woodbury_whiten_observed(
            p["cov_factor"], p["scale_diag"], y - p["loc"], observed
        )
        n = observed.to(u.dtype).sum(-1)
        return -0.5 * (u * u).sum(-1) - log_det - n * _math.LOG_SQRT_2PI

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

    def _entropy(self, p: Params) -> Tensor:
        log_det = low_rank_log_det(p["cov_factor"], p["scale_diag"])
        return log_det + self.event_shape[0] * HALF_LOG_2PI_E

    def _marginal(self, p: Params) -> tuple[Tensor, Tensor]:
        return p["loc"], self._sigma(p)

    @property
    def _standard_head(self) -> _LocationScaleHead:
        from kleros.layers.heads.normal import standard_normal

        return standard_normal()

    def _capacitance(self, w: Tensor, d: Tensor) -> tuple[Tensor, Tensor]:
        """Return ``D^-1 W`` and the upper factor ``R`` of ``I + W' D^-2 W = R' R`` (QR)."""
        wt = w / d[..., None]
        eye = torch.eye(self.rank, dtype=w.dtype, device=w.device).expand(wt.shape[:-2] + (-1, -1))
        _, rfac = torch.linalg.qr(torch.cat([eye, wt], -2))
        return wt, rfac

    @staticmethod
    def _quad(x: Tensor, d: Tensor, wt: Tensor, rfac: Tensor) -> Tensor:
        """Return ``sum_k x_k' Sigma^-1 x_k`` over the columns of ``x``, as sums of squares."""
        xt = x / d[..., None]
        b = wt.transpose(-1, -2) @ xt
        u = torch.linalg.solve_triangular(rfac.transpose(-1, -2), b, upper=False)
        z: Tensor = torch.linalg.solve_triangular(rfac, u, upper=True)
        res = xt - wt @ z
        return (res * res).sum((-2, -1)) + (z * z).sum((-2, -1))

    def _kl(self, p: Params, q: Params) -> Tensor:
        # (tr(S2^-1 S1) - E - log det(S2^-1 S1) + |m1 - m2|^2_{S2^-1}) / 2 with Woodbury and
        # the QR capacitance factors; the diagonal part is centred as phi((d1 / d2)^2).
        w1, d1 = p["cov_factor"], p["scale_diag"]
        w2, d2 = q["cov_factor"], q["scale_diag"]
        wt1, r1 = self._capacitance(w1, d1)
        wt2, r2 = self._capacitance(w2, d2)
        ratio2 = (d1 / d2) ** 2
        # tr(S2^-1 D1^2) = sum_i ratio2_i (1 - h_i), h_i = |R2^-T (D2^-1 W2)_i|^2.
        rows: Tensor = torch.linalg.solve_triangular(
            r2.transpose(-1, -2), wt2.transpose(-1, -2), upper=False
        )
        h = (rows * rows).sum(-2)
        trace_w = self._quad(w1, d2, wt2, r2)
        maha = self._quad((p["loc"] - q["loc"])[..., None], d2, wt2, r2)
        log_r1 = torch.log(torch.diagonal(r1, dim1=-2, dim2=-1).abs()).sum(-1)
        log_r2 = torch.log(torch.diagonal(r2, dim1=-2, dim2=-1).abs()).sum(-1)
        diag = _math.phi_ratio(ratio2, torch.ones_like(ratio2)).sum(-1) - (ratio2 * h).sum(-1)
        return 0.5 * (diag + trace_w + maha) - (log_r1 - log_r2)
