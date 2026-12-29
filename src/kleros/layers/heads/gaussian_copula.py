"""Gaussian copula head: continuous marginals coupled by a low-rank correlation."""

import torch
from torch import Tensor

from kleros._typing import Noise, Params
from kleros.layers.heads._base import DistributionHead, ParamSpec
from kleros.layers.heads.multivariate_normal_lowrank import (
    low_rank_log_det,
    woodbury_whiten,
    woodbury_whiten_observed,
)

__all__ = ["GaussianCopulaLowRank"]

MARGINALS = (
    "IndependentNormal",
    "IndependentLogNormal",
    "IndependentLogistic",
    "IndependentLaplace",
    "IndependentGumbel",
    "IndependentWeibull",
    "IndependentCauchy",
    "IndependentStudentT",
    "IndependentGamma",
)
_COPULA = ("cov_factor", "scale_diag")


class GaussianCopulaLowRank(DistributionHead):
    r"""Gaussian copula head: any continuous marginal head, with correlated elements.

    Couples the elements of a target vector, each with the distribution of a
    ``marginal`` head (gamma, Student's t, Weibull, ...), through a Gaussian copula with
    a low-rank plus diagonal correlation matrix. Each element keeps the marginal
    distribution of its family, while joint events, sums and samples get the
    correlation; this is the multivariate forecasting model of Salinas et al. [1]_.

    Read more in the :ref:`User Guide <heads-copula>`.

    Parameters
    ----------
    marginal : DistributionHead
        Head of the distribution of each element, with ``event_shape = (E,)``, ``E >= 2``.
        One of :class:`IndependentNormal`, :class:`IndependentLogNormal`,
        :class:`IndependentLogistic`, :class:`IndependentLaplace`,
        :class:`IndependentGumbel`, :class:`IndependentWeibull`,
        :class:`IndependentCauchy`, :class:`IndependentStudentT` or
        :class:`IndependentGamma`. Its ``min_positive`` and hyper-parameters are used; its
        standardisation statistics must be left at their defaults.
    rank : int
        Rank ``R >= 1`` of the correlation factor.
    target_loc, target_scale : float or Tensor of shape (E,), default=None
        Standardisation statistics of the marginal's distribution parameters. ``None``
        means 0 and 1. See :meth:`~kleros.layers.DistributionHead.estimate_target_stats_`.

    Attributes
    ----------
    marginal : DistributionHead
        The marginal head.
    rank : int
        Rank of the correlation factor.
    joint_ndims : int
        1: ``log_prob`` is the joint density of the vector.
    input_size : int
        Number of raw features the head expects: the marginal's, then ``E (R + 1)``.

    Raises
    ------
    TypeError
        If ``marginal`` is not one of the heads above.
    ValueError
        If the marginal's ``event_shape`` is not ``(E,)`` with ``E >= 2``, ``rank < 1``,
        or the marginal has standardisation statistics of its own.

    See Also
    --------
    MultivariateNormalLowRank : The special case of normal marginals.
    MultivariateStudentTLowRank : Heavy tails shared by the whole vector.

    Notes
    -----
    With the marginal cdf :math:`F_i` and density :math:`f_i` of element :math:`i`, the
    normal scores :math:`z_i = \Phi^{-1}(F_i(y_i))` and the correlation matrix :math:`C`,

    .. math::

        \log p(y) = \sum_i \log f_i(y_i) - \tfrac12 z^\top C^{-1} z
                    + \tfrac12 \lVert z \rVert^2 - \tfrac12 \log\det C.

    :math:`C = \tilde W \tilde W^\top + \operatorname{diag}(\tilde d^2)`, where the rows
    of :math:`[W, d]` = [``cov_factor``, ``scale_diag``] (unitless, no role) are scaled to
    unit length, so its diagonal is exactly 1. The copula term uses the Woodbury identity
    and QR decomposition of :class:`MultivariateNormalLowRank`. The scores come from the
    marginal's :math:`\log F` and :math:`\log(1 - F)`, never from :math:`F` alone, which
    would cap every score near 5 standard deviations in float32; they keep a relative
    accuracy of 1e-4 out to 30 standard deviations. ``log_prob`` is joint; ``cdf``,
    quantiles and the summaries are those of the marginal, unchanged. A ``mask`` gives
    the exact density of the observed elements. Samples draw :math:`z \sim N(0, C)` from
    the noise parts ``"factor"`` (shape ``(R,)``) and ``"diag"`` (shape ``(E,)``), then
    :math:`y_i = F_i^{-1}(\Phi(z_i))`, in closed form or by safeguarded Newton on the
    log tail: eight steps for the gamma marginal, four for the Student's t where its
    Chebyshev form exists (eight otherwise). ``rsample`` is not available.
    ``torch.distributions`` has no equivalent, so ``to_torch`` raises.

    In the evaluation of the heads, a gamma marginal makes the head stable to raw
    outputs ten times their typical size; at thirty times, normal scores of order 1e13
    and a nearly singular correlation overflow float32 in 3 % of the losses.

    :meth:`~kleros.layers.DistributionHead.expected_excess`, ``upper_cvar`` and
    ``lower_cvar`` are those of each element's marginal, from the marginal head, which
    must have ``has_cvar``; the copula sets its own ``has_cvar`` to the marginal's.

    :meth:`~kleros.layers.DistributionHead.entropy` is the joint one: the marginal
    entropies plus the copula's, :math:`\tfrac12 \log\det C \le 0`, from the triangular
    factor of :class:`MultivariateNormalLowRank`. With normal marginals it is the entropy
    of :class:`MultivariateNormalLowRank` (design 0045). It goes to :math:`-\infty` as
    :math:`C` becomes singular; the floor of ``scale_diag`` keeps it finite.

    References
    ----------
    .. [1] D. Salinas, M. Bohlke-Schneider, L. Callot, R. Medico and J. Gasthaus,
       "High-dimensional multivariate forecasting with low-rank Gaussian copula
       processes", NeurIPS 2019. :arxiv:`1910.03002`

    Examples
    --------
    >>> import torch
    >>> import kleros
    >>> marginal = kleros.layers.IndependentGamma(event_shape=4)
    >>> head = kleros.layers.GaussianCopulaLowRank(marginal=marginal, rank=2)
    >>> head.input_size
    20
    >>> params = head(torch.zeros(8, head.input_size))
    >>> head.log_prob(params, torch.ones(8, 4)).shape
    torch.Size([8])
    """

    joint_ndims = 1
    _noise_names = ("factor", "diag")
    # Every marginal of MARGINALS has an entropy; the instance takes its marginal's flag.
    has_entropy = True

    def __init__(
        self,
        *,
        marginal: DistributionHead,
        rank: int,
        target_loc: float | Tensor | None = None,
        target_scale: float | Tensor | None = None,
    ) -> None:
        name = type(marginal).__name__
        if not isinstance(marginal, DistributionHead) or name not in MARGINALS:
            raise TypeError(
                f"GaussianCopulaLowRank needs a continuous marginal head with tail-accurate "
                f"normal scores, one of {', '.join(MARGINALS)}; got {marginal!r}"
            )
        shape = marginal.event_shape
        if len(shape) != 1 or shape[0] < 2:
            raise ValueError(
                f"GaussianCopulaLowRank couples the elements of one vector: the marginal "
                f"needs event_shape=E with E >= 2, got {name} with event_shape={shape}"
            )
        if isinstance(rank, bool) or not isinstance(rank, int) or rank < 1:
            raise ValueError(f"GaussianCopulaLowRank expects an int rank >= 1, got {rank!r}")
        for stat, default in (("target_loc", 0.0), ("target_scale", 1.0)):
            buf = getattr(marginal, stat, None)
            if isinstance(buf, Tensor) and bool(torch.any(buf != default)):
                raise ValueError(
                    f"the marginal {name} has its own {stat}; the copula head standardises "
                    "its marginal itself: pass target_loc/target_scale to "
                    "GaussianCopulaLowRank or call its estimate_target_stats_, and leave the "
                    "marginal at its defaults"
                )
        # Not a submodule: the copula head owns the standardisation and has no weights.
        object.__setattr__(self, "marginal", marginal)
        # The tails of each element are the marginal's, where it has them; the joint
        # entropy adds the copula's to the marginal entropies.
        object.__setattr__(self, "has_cvar", marginal.has_cvar)
        object.__setattr__(self, "has_entropy", marginal.has_entropy)
        self.rank = rank
        kwargs: dict[str, object] = {"target_scale": target_scale}
        if target_loc is not None:
            kwargs["target_loc"] = target_loc
        super().__init__(
            event_shape=shape,
            min_positive=marginal.min_positive,
            **kwargs,  # type: ignore[arg-type]
        )

    marginal: DistributionHead

    def _signature_kwargs(self) -> dict[str, object]:
        return {"marginal": self.marginal, "rank": self.rank}

    def _constructor_kwargs(self) -> dict[str, object]:
        m = self.marginal
        return {
            "marginal": {"class": type(m).__name__, "kwargs": m._constructor_kwargs()},
            "rank": self.rank,
        }

    def param_specs(self) -> dict[str, ParamSpec]:
        """Declare the marginal's distribution parameters, then the copula's.

        The marginal's keep their shapes, constraints and roles. ``cov_factor`` of shape
        ``(E, R)`` (``"real"``) and ``scale_diag`` of shape ``(E,)`` (``"positive"``) define
        the correlation; they are unitless and have no role.

        Returns
        -------
        dict of str to ParamSpec
            The distribution parameters, in raw-layout order.

        See Also
        --------
        DistributionHead.param_specs : The contract of this method.

        Examples
        --------
        >>> import kleros
        >>> marginal = kleros.layers.IndependentNormal(event_shape=3)
        >>> head = kleros.layers.GaussianCopulaLowRank(marginal=marginal, rank=1)
        >>> list(head.param_specs())
        ['loc', 'scale', 'cov_factor', 'scale_diag']
        """
        (e,) = self.marginal.event_shape
        return {
            **self.marginal.param_specs(),
            "cov_factor": ParamSpec((e, self.rank), "real"),
            "scale_diag": ParamSpec((e,), "positive"),
        }

    def supported_summaries(self) -> tuple[str, ...]:
        """Return the summaries of the marginal, which the copula leaves unchanged.

        The copula changes only the dependence between elements, so the marginal mean and
        standard deviation of each element are those of the marginal head. ``"entropy"``
        is the joint one, the marginal entropies plus the copula's (see the Notes).

        Returns
        -------
        tuple of str
            The marginal's supported summaries, with the joint ``"entropy"``.

        See Also
        --------
        DistributionHead.supported_summaries : The contract of this method.

        Examples
        --------
        >>> import kleros
        >>> marginal = kleros.layers.IndependentStudentT(event_shape=3, df=1.5)
        >>> kleros.layers.GaussianCopulaLowRank(marginal=marginal, rank=1).supported_summaries()
        ('mean', 'entropy')
        """
        own = self.marginal.supported_summaries()
        return tuple(s for s in own if s != "entropy") + self._entropy_summary()

    def default_summaries(self) -> tuple[str, ...]:
        """Return the default summaries of the marginal.

        The default quantiles ``p50`` and ``p90`` are marginal too, per element.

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
        >>> marginal = kleros.layers.IndependentGamma(event_shape=3)
        >>> kleros.layers.GaussianCopulaLowRank(marginal=marginal, rank=1).default_summaries()
        ('mean',)
        """
        return self.marginal.default_summaries()

    # ------------------------------------------------------------------ helpers

    def _split(self, p: Params) -> tuple[Params, Tensor, Tensor]:
        """Return the marginal's distribution parameters and the unit-row ``W``, ``d``."""
        marginal = {k: v for k, v in p.items() if k not in _COPULA}
        w, d = p["cov_factor"], p["scale_diag"]
        norm = torch.sqrt((w * w).sum(-1) + d * d)
        return marginal, w / norm[..., None], d / norm

    def _in_support(self, y: Tensor) -> Tensor:
        return self.marginal._in_support(y)

    def _target_transform(self, y: Tensor) -> Tensor:
        return self.marginal._target_transform(y)

    def _stats_mask(self, y: Tensor) -> Tensor:
        return self.marginal._stats_mask(y)

    def _scores(self, mp: Params, y: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Return the marginal log densities, the scores (0 outside the support) and it."""
        inside = self.marginal._in_support(y)
        y_safe = torch.where(inside, y, self.marginal._safe_value(mp))
        lp = self.marginal._log_prob(mp, y_safe)
        z = self.marginal._normal_score(mp, y_safe)
        return lp, z, inside

    # ------------------------------------------------------------------ densities

    def _log_prob(self, p: Params, y: Tensor) -> Tensor:
        mp, w, d = self._split(p)
        lp, z, inside = self._scores(mp, y)
        u, log_det = woodbury_whiten(w, d, z)
        joint = lp.sum(-1) - 0.5 * (u * u).sum(-1) + 0.5 * (z * z).sum(-1) - log_det
        return torch.where(inside.all(-1), joint, torch.full_like(joint, -torch.inf))

    def _log_prob_observed(self, p: Params, y: Tensor, observed: Tensor) -> Tensor:
        mp, w, d = self._split(p)
        lp, z, inside = self._scores(mp, y)
        m = observed.to(z.dtype)
        u, log_det = woodbury_whiten_observed(w, d, z, observed)
        joint = (lp * m).sum(-1) - 0.5 * (u * u).sum(-1) + 0.5 * (z * z * m).sum(-1) - log_det
        # An observed target outside the support has density 0 (SPEC §8.5).
        valid = (inside | ~observed).all(-1)
        return torch.where(valid, joint, torch.full_like(joint, -torch.inf))

    # ------------------------------------------------------------------ marginal methods

    def _entropy(self, p: Params) -> Tensor:
        # The marginal entropies plus the copula's, the entropy of the normal scores minus
        # that of independent ones: log sqrt(det C) <= 0 (design 0045).
        mp, w, d = self._split(p)
        return self.marginal._entropy(mp).sum(-1) + low_rank_log_det(w, d)

    def _cdf(self, p: Params, y: Tensor) -> Tensor:
        return self.marginal._cdf(self._split(p)[0], y)

    def _cdf_below(self, p: Params, y: Tensor) -> Tensor:
        return self.marginal._cdf_below(self._split(p)[0], y)

    def _mean(self, p: Params) -> Tensor:
        return self.marginal._mean(self._split(p)[0])

    def _stddev(self, p: Params) -> Tensor:
        return self.marginal._stddev(self._split(p)[0])

    def _quantiles(self, p: Params, levels: list[float]) -> Tensor:
        return self.marginal._quantiles(self._split(p)[0], levels)

    def _expected_excess(self, p: Params, k: Tensor) -> Tensor:
        return self.marginal._expected_excess(self._split(p)[0], k)

    def _expected_deficit(self, p: Params, k: Tensor) -> Tensor:
        return self.marginal._expected_deficit(self._split(p)[0], k)

    def _tail_means(self, p: Params, levels: list[float], upper: bool) -> Tensor:
        return self.marginal._tail_means(self._split(p)[0], levels, upper)

    def _safe_value(self, p: Params) -> Tensor:
        return self.marginal._safe_value(self._split(p)[0])

    def _to_support(self, y: Tensor) -> Tensor:
        return self.marginal._to_support(y)

    # ------------------------------------------------------------------ sampling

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
        mp, w, d = self._split(p)
        z = (w @ noise["factor"][..., None])[..., 0] + d * noise["diag"]
        return self.marginal._from_normal_score(mp, z)
