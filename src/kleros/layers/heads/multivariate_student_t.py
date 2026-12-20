"""Multivariate Student's t heads: full and low-rank plus diagonal scale matrices."""

import math
from collections.abc import Sequence

import torch
from torch import Tensor

from kleros import _math
from kleros._typing import Noise, Params
from kleros.layers.heads._base import DistributionHead, ParamSpec
from kleros.layers.heads._location_scale import _LocationScaleHead, _MarginalRisk
from kleros.layers.heads.multivariate_normal import (
    _vector_shape,
    tril_log_det,
    tril_whiten,
    tril_whiten_observed,
)
from kleros.layers.heads.multivariate_normal_lowrank import (
    low_rank_log_det,
    woodbury_whiten,
    woodbury_whiten_observed,
)
from kleros.layers.heads.student_t import standard_cdf, standard_student_t

__all__ = ["MultivariateStudentTLowRank", "MultivariateStudentTTriL"]


class _MultivariateStudentT(_MarginalRisk, DistributionHead):
    """Shared code: the joint density from a Mahalanobis term, Student's t marginals."""

    joint_ndims = 1
    has_rsample = True
    has_entropy = True

    def __init__(
        self,
        *,
        event_shape: int | Sequence[int],
        df: float,
        target_loc: float | Tensor | None,
        target_scale: float | Tensor | None,
        min_positive: float,
    ) -> None:
        name = type(self).__name__
        _vector_shape(name, event_shape)
        df = float(df)
        if not (math.isfinite(df) and df > 0):
            raise ValueError(f"{name} needs a finite df > 0, got df={df!r}")
        self.df = df
        super().__init__(
            event_shape=event_shape,
            target_loc=target_loc,
            target_scale=target_scale,
            min_positive=min_positive,
        )

    def _signature_kwargs(self) -> dict[str, object]:
        return {**super()._signature_kwargs(), "df": self.df}

    def supported_summaries(self) -> tuple[str, ...]:
        """Return the non-quantile summaries that exist for this ``df``.

        The marginal mean exists for ``df > 1`` and the marginal standard deviation for
        ``df > 2``; the joint entropy and quantiles exist for every ``df``.

        Returns
        -------
        tuple of str
            A subset of ``("mean", "stddev")``, then ``"entropy"``.

        See Also
        --------
        DistributionHead.supported_summaries : The contract of this method.

        Examples
        --------
        >>> import kleros
        >>> head = kleros.layers.MultivariateStudentTTriL(event_shape=2, df=1.5)
        >>> head.supported_summaries()
        ('mean', 'entropy')
        """
        names = (("mean", self.df > 1), ("stddev", self.df > 2))
        return tuple(name for name, ok in names if ok) + self._entropy_summary()

    def default_summaries(self) -> tuple[str, ...]:
        """Return ``("mean",)``, or nothing when the mean does not exist (``df <= 1``).

        The default quantiles ``p50`` and ``p90`` are marginal, per element.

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
        >>> kleros.layers.MultivariateStudentTTriL(event_shape=2, df=4.0).default_summaries()
        ('mean',)
        """
        return ("mean",) if self.df > 1 else ()

    def _log1p_maha(self, u: Tensor) -> Tensor:
        """Return ``log(1 + |u|^2 / df)``, finite while ``u`` is, even where ``|u|^2`` is not.

        With ``s = max(1, max_i |u_i|)`` it is ``2 log s + log1p(|u/s|^2/df + s^-2 - 1)``,
        which is exact for any ``s``; so ``s`` is a constant for autograd, and the gradient
        stays exact. For ``s = 1`` it is ``log1p(|u|^2/df)`` itself.
        """
        s = u.detach().abs().amax(-1).clamp(min=1.0)
        v = u / s[..., None]
        inv2 = 1 / (s * s)
        return 2 * torch.log(s) + torch.log1p((v * v).sum(-1) / self.df + (inv2 - 1))

    def _student_log_prob(self, u: Tensor, log_det: Tensor, n: Tensor | int) -> Tensor:
        """Joint log density of ``n`` elements from the whitened residual and ``log det L``."""
        nu = self.df
        tail = self._log1p_maha(u)
        if isinstance(n, int):
            const = (
                math.lgamma((nu + n) / 2) - math.lgamma(nu / 2) - 0.5 * n * math.log(nu * math.pi)
            )
            return const - log_det - 0.5 * (nu + n) * tail
        const_t = (
            torch.lgamma((n + nu) / 2) - math.lgamma(nu / 2) - 0.5 * n * math.log(nu * math.pi)
        )
        return const_t - log_det - 0.5 * (n + nu) * tail

    def _sigma(self, p: Params) -> Tensor:
        raise NotImplementedError

    def _log_det(self, p: Params) -> Tensor:
        """Return ``log det`` of the scale factor: half the log-determinant of the scale."""
        raise NotImplementedError

    def _entropy(self, p: Params) -> Tensor:
        # log det + the entropy of the standard E-variate t, in Python (design 0027).
        const = _math.multivariate_student_t_entropy_float(self.df, self.event_shape[0])
        return self._log_det(p) + const

    def _marginal(self, p: Params) -> tuple[Tensor, Tensor]:
        return p["loc"], self._sigma(p)

    @property
    def _standard_head(self) -> _LocationScaleHead:
        return standard_student_t(self.df)

    def _cdf(self, p: Params, y: Tensor) -> Tensor:
        return standard_cdf((y - p["loc"]) / self._sigma(p), self.df)

    def _mean(self, p: Params) -> Tensor:
        return p["loc"]

    def _stddev(self, p: Params) -> Tensor:
        return self._sigma(p) * math.sqrt(self.df / (self.df - 2))

    def _quantiles(self, p: Params, levels: list[float]) -> Tensor:
        loc = p["loc"]
        z = torch.tensor(
            [_math.student_t_ppf(q, self.df) for q in levels], dtype=loc.dtype, device=loc.device
        )
        return loc[..., None] + self._sigma(p)[..., None] * z

    def _noise_tail(self, part: str) -> tuple[int, ...]:
        return () if part == "w" else self.event_shape

    def _draw_w(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        device: torch.device,
        generator: torch.Generator | None,
    ) -> Tensor:
        # One chi2_df / df ~ Gamma(df/2, rate=df/2) per vector, shared by its elements.
        half = torch.tensor(self.df / 2, dtype=dtype, device=device)
        return torch.distributions.Gamma(half, half).rsample(shape[:-1], generator=generator)


class MultivariateStudentTTriL(_MultivariateStudentT):
    r"""Multivariate Student's t head with a full scale matrix, through its Cholesky factor.

    Maps the network output to the location vector and the lower-triangular Cholesky
    factor of the scale matrix of a multivariate Student's t distribution with fixed
    degrees of freedom. It models correlations between the target elements like
    :class:`MultivariateNormalTriL`, and its heavy tails make the fit robust to outlying
    vectors.

    Read more in the :ref:`User Guide <heads-multivariate-student-t>`.

    Parameters
    ----------
    event_shape : int
        Length ``E >= 2`` of the target vector.
    df : float
        Degrees of freedom :math:`\nu > 0`. Fixed, not learned.
    target_loc, target_scale : float or Tensor of shape (E,), default=None
        Standardisation statistics. ``None`` means 0 and 1. See
        :meth:`~kleros.layers.DistributionHead.estimate_target_stats_`.
    min_positive : float, default=1e-6
        Floor of the diagonal of ``scale_tril``, relative to ``target_scale``.

    Attributes
    ----------
    df : float
        Degrees of freedom.
    joint_ndims : int
        1: ``log_prob`` is the joint density of the vector.
    input_size : int
        Number of raw features the head expects, ``E + E (E + 1) / 2``.

    Raises
    ------
    ValueError
        If ``event_shape`` is not an int ``E >= 2``, ``df <= 0``, or another argument is
        invalid.

    See Also
    --------
    MultivariateStudentTLowRank : Low-rank plus diagonal scale matrix, for large ``E``.
    MultivariateNormalTriL : Lighter tails; the limit as ``df`` goes to infinity.
    IndependentStudentT : Independent elements.

    Notes
    -----
    With :math:`\mu` = ``loc`` (shape ``(E,)``, ``"real"``, role ``"location"``),
    :math:`L` = ``scale_tril`` (shape ``(E, E)``, ``"lower_cholesky"``, role
    ``"scale"``) and :math:`m = \lVert L^{-1}(y - \mu) \rVert^2`,

    .. math::

        \log p(y) = \log \frac{\Gamma(\frac{\nu + E}{2})}
                              {\Gamma(\frac{\nu}{2}) (\nu \pi)^{E/2}}
                    - \sum_i \log L_{ii}
                    - \frac{\nu + E}{2} \log\left(1 + \frac{m}{\nu}\right).

    The covariance is :math:`\frac{\nu}{\nu - 2} L L^\top` for :math:`\nu > 2`.
    ``log_prob`` and ``nll`` are joint, of shape ``batch_shape``. Element ``i`` alone is
    a Student's t with the same :math:`\nu`, location :math:`\mu_i` and scale
    :math:`\sigma_i = \lVert L_{i\cdot} \rVert`, so ``cdf``, ``mean``, ``stddev`` and
    quantiles are marginal and closed form, as in :class:`IndependentStudentT`. The mean
    exists for :math:`\nu > 1` and the standard deviation for :math:`\nu > 2`. The term
    :math:`\log(1 + m/\nu)` is computed from :math:`L^{-1}(y - \mu)` divided by its
    largest element, never from :math:`m` itself, so the loss and its gradient stay finite
    for outliers whose :math:`m` exceeds the float32 range, where
    :class:`MultivariateNormalTriL` overflows. With a per-element mask, the loss uses the
    exact density of the observed elements, which is a multivariate Student's t with the
    same :math:`\nu`. Samples are
    :math:`\mu + L \varepsilon / \sqrt{w}` with standard normal :math:`\varepsilon` and
    one :math:`w \sim \mathrm{Gamma}(\nu/2, \nu/2)` per vector, so ``rsample`` is
    available. ``torch.distributions`` has no equivalent, so ``to_torch`` raises.

    :meth:`~kleros.layers.DistributionHead.entropy` is joint, ``log det`` of the scale
    factor plus the entropy of the standard :math:`E`-variate Student's t, a constant of
    :math:`\nu` and :math:`E` computed in Python. The expected excess and the conditional
    values at risk are those of the Student's t marginals of :class:`IndependentStudentT`
    (``loc + sigma * c``), for :math:`\nu > 1`.

    Examples
    --------
    >>> import torch
    >>> import kleros
    >>> head = kleros.layers.MultivariateStudentTTriL(event_shape=3, df=4.0)
    >>> head.input_size
    9
    >>> params = head(torch.zeros(4, head.input_size))
    >>> head.log_prob(params, torch.zeros(4, 3)).shape
    torch.Size([4])
    """

    _noise_names = ("eps", "w")

    def __init__(
        self,
        *,
        event_shape: int | Sequence[int],
        df: float,
        target_loc: float | Tensor | None = None,
        target_scale: float | Tensor | None = None,
        min_positive: float = 1e-6,
    ) -> None:
        super().__init__(
            event_shape=event_shape,
            df=df,
            target_loc=target_loc,
            target_scale=target_scale,
            min_positive=min_positive,
        )

    def param_specs(self) -> dict[str, ParamSpec]:
        """Declare ``loc`` of shape ``(E,)`` and ``scale_tril`` of shape ``(E, E)``.

        As :class:`MultivariateNormalTriL`: ``scale_tril`` uses the ``"lower_cholesky"``
        constraint, which stores only the lower triangle in the raw layout, and the role
        ``"scale"``.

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
        >>> head = kleros.layers.MultivariateStudentTTriL(event_shape=2, df=4.0)
        >>> head.param_specs()["scale_tril"]
        ParamSpec(shape=(2, 2), constraint='lower_cholesky', role='scale')
        """
        (e,) = self.event_shape
        return {
            "loc": ParamSpec((e,), "real", role="location"),
            "scale_tril": ParamSpec((e, e), "lower_cholesky", role="scale"),
        }

    def _log_prob(self, p: Params, y: Tensor) -> Tensor:
        u, log_det = tril_whiten(p["scale_tril"], y - p["loc"])
        return self._student_log_prob(u, log_det, self.event_shape[0])

    def _log_prob_observed(self, p: Params, y: Tensor, observed: Tensor) -> Tensor:
        u, log_det = tril_whiten_observed(p["scale_tril"], y - p["loc"], observed)
        return self._student_log_prob(u, log_det, observed.to(u.dtype).sum(-1))

    def _sigma(self, p: Params) -> Tensor:
        lower = p["scale_tril"]
        return torch.sqrt((lower * lower).sum(-1))

    def _log_det(self, p: Params) -> Tensor:
        return tril_log_det(p["scale_tril"])

    def _draw_noise(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        device: torch.device,
        generator: torch.Generator | None,
    ) -> Noise:
        eps = torch.randn(shape, dtype=dtype, device=device, generator=generator)
        return {"eps": eps, "w": self._draw_w(shape, dtype, device, generator)}

    def _transform_noise(self, p: Params, noise: Noise) -> Tensor:
        assert isinstance(noise, dict)
        x = (p["scale_tril"] @ noise["eps"][..., None])[..., 0]
        return p["loc"] + x * torch.rsqrt(noise["w"])[..., None]


class MultivariateStudentTLowRank(_MultivariateStudentT):
    r"""Multivariate Student's t head with a low-rank plus diagonal scale matrix.

    Maps the network output to the location vector, a factor :math:`W` of shape
    ``(E, R)`` and a diagonal scale :math:`d` of a multivariate Student's t distribution
    with fixed degrees of freedom and scale matrix
    :math:`W W^\top + \operatorname{diag}(d^2)`. It is the heavy-tailed counterpart of
    :class:`MultivariateNormalLowRank`, for long target vectors with outliers.

    Read more in the :ref:`User Guide <heads-multivariate-student-t>`.

    Parameters
    ----------
    event_shape : int
        Length ``E >= 2`` of the target vector.
    df : float
        Degrees of freedom :math:`\nu > 0`. Fixed, not learned.
    rank : int
        Rank ``R >= 1`` of the factor. Usually much smaller than ``E``.
    target_loc, target_scale : float or Tensor of shape (E,), default=None
        Standardisation statistics. ``None`` means 0 and 1. See
        :meth:`~kleros.layers.DistributionHead.estimate_target_stats_`.
    min_positive : float, default=1e-6
        Floor of ``scale_diag``, relative to ``target_scale``.

    Attributes
    ----------
    df : float
        Degrees of freedom.
    rank : int
        Rank of the factor.
    joint_ndims : int
        1: ``log_prob`` is the joint density of the vector.
    input_size : int
        Number of raw features the head expects, ``E (R + 2)``.

    Raises
    ------
    ValueError
        If ``event_shape`` is not an int ``E >= 2``, ``df <= 0``, ``rank < 1``, or
        another argument is invalid.

    See Also
    --------
    MultivariateStudentTTriL : Full scale matrix, for short vectors.
    MultivariateNormalLowRank : Lighter tails; the limit as ``df`` goes to infinity.

    Notes
    -----
    The distribution parameters are those of :class:`MultivariateNormalLowRank`: ``loc``
    :math:`\mu`, ``cov_factor`` :math:`W` and ``scale_diag`` :math:`d`, with the same
    constraints and roles. With :math:`\Sigma = W W^\top + \operatorname{diag}(d^2)` and
    :math:`m = (y - \mu)^\top \Sigma^{-1} (y - \mu)`,

    .. math::

        \log p(y) = \log \frac{\Gamma(\frac{\nu + E}{2})}
                              {\Gamma(\frac{\nu}{2}) (\nu \pi)^{E/2}}
                    - \tfrac12 \log\det\Sigma
                    - \frac{\nu + E}{2} \log\left(1 + \frac{m}{\nu}\right),

    with :math:`m` and :math:`\log\det\Sigma` from the Woodbury identity and the QR
    decomposition of :class:`MultivariateNormalLowRank`, in :math:`O(E R^2)` per sample.
    The covariance is :math:`\frac{\nu}{\nu - 2} \Sigma` for :math:`\nu > 2`. ``log_prob``
    is joint; element ``i`` alone is a Student's t with scale
    :math:`\sigma_i = \sqrt{\lVert W_{i\cdot} \rVert^2 + d_i^2}`, so ``cdf``, ``mean``,
    ``stddev`` and quantiles are marginal and closed form. The mean exists for
    :math:`\nu > 1` and the standard deviation for :math:`\nu > 2`. Masks use the exact
    density of the observed elements. Samples are
    :math:`\mu + (W \varepsilon_1 + d \odot \varepsilon_2) / \sqrt{w}` with one
    :math:`w \sim \mathrm{Gamma}(\nu/2, \nu/2)` per vector, so ``rsample`` is available.
    ``torch.distributions`` has no equivalent, so ``to_torch`` raises.

    :meth:`~kleros.layers.DistributionHead.entropy` is joint, ``log det`` of the scale
    factor plus the entropy of the standard :math:`E`-variate Student's t, a constant of
    :math:`\nu` and :math:`E` computed in Python. The expected excess and the conditional
    values at risk are those of the Student's t marginals of :class:`IndependentStudentT`
    (``loc + sigma * c``), for :math:`\nu > 1`.

    Examples
    --------
    >>> import torch
    >>> import kleros
    >>> head = kleros.layers.MultivariateStudentTLowRank(event_shape=4, df=4.0, rank=2)
    >>> head.input_size
    16
    >>> params = head(torch.zeros(8, head.input_size))
    >>> head.log_prob(params, torch.zeros(8, 4)).shape
    torch.Size([8])
    """

    _noise_names = ("factor", "diag", "w")

    def __init__(
        self,
        *,
        event_shape: int | Sequence[int],
        df: float,
        rank: int,
        target_loc: float | Tensor | None = None,
        target_scale: float | Tensor | None = None,
        min_positive: float = 1e-6,
    ) -> None:
        if isinstance(rank, bool) or not isinstance(rank, int) or rank < 1:
            raise ValueError(
                f"MultivariateStudentTLowRank expects an int rank >= 1, got {rank!r}; use "
                "IndependentStudentT for independent elements"
            )
        self.rank = rank
        super().__init__(
            event_shape=event_shape,
            df=df,
            target_loc=target_loc,
            target_scale=target_scale,
            min_positive=min_positive,
        )

    def _signature_kwargs(self) -> dict[str, object]:
        return {**super()._signature_kwargs(), "rank": self.rank}

    def param_specs(self) -> dict[str, ParamSpec]:
        """Declare ``loc`` ``(E,)``, ``cov_factor`` ``(E, R)`` and ``scale_diag`` ``(E,)``.

        As :class:`MultivariateNormalLowRank`: ``cov_factor`` and ``scale_diag`` both have
        the role ``"scale"``.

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
        >>> head = kleros.layers.MultivariateStudentTLowRank(event_shape=4, df=4.0, rank=2)
        >>> head.param_specs()["cov_factor"]
        ParamSpec(shape=(4, 2), constraint='real', role='scale')
        """
        (e,) = self.event_shape
        return {
            "loc": ParamSpec((e,), "real", role="location"),
            "cov_factor": ParamSpec((e, self.rank), "real", role="scale"),
            "scale_diag": ParamSpec((e,), "positive", role="scale"),
        }

    def _log_prob(self, p: Params, y: Tensor) -> Tensor:
        u, log_det = woodbury_whiten(p["cov_factor"], p["scale_diag"], y - p["loc"])
        return self._student_log_prob(u, log_det, self.event_shape[0])

    def _log_prob_observed(self, p: Params, y: Tensor, observed: Tensor) -> Tensor:
        u, log_det = woodbury_whiten_observed(
            p["cov_factor"], p["scale_diag"], y - p["loc"], observed
        )
        return self._student_log_prob(u, log_det, observed.to(u.dtype).sum(-1))

    def _sigma(self, p: Params) -> Tensor:
        w, d = p["cov_factor"], p["scale_diag"]
        return torch.sqrt((w * w).sum(-1) + d * d)

    def _log_det(self, p: Params) -> Tensor:
        return low_rank_log_det(p["cov_factor"], p["scale_diag"])

    def _noise_tail(self, part: str) -> tuple[int, ...]:
        if part == "factor":
            return (self.rank,)
        return super()._noise_tail(part)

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
        return {"factor": factor, "diag": diag, "w": self._draw_w(shape, dtype, device, generator)}

    def _transform_noise(self, p: Params, noise: Noise) -> Tensor:
        assert isinstance(noise, dict)
        lowrank = (p["cov_factor"] @ noise["factor"][..., None])[..., 0]
        x = lowrank + p["scale_diag"] * noise["diag"]
        return p["loc"] + x * torch.rsqrt(noise["w"])[..., None]
