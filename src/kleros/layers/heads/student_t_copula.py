"""Student's t copula head: continuous marginals coupled by a low-rank t copula."""

import math

import torch
from torch import Tensor

from kleros import _math
from kleros._typing import Noise, Params
from kleros.layers.heads._base import DistributionHead, ParamSpec
from kleros.layers.heads.gaussian_copula import MARGINALS
from kleros.layers.heads.multivariate_normal_lowrank import (
    low_rank_log_det,
    woodbury_whiten,
    woodbury_whiten_observed,
)
from kleros.layers.heads.student_t import standard_from_log_tail, standard_log_tail

__all__ = ["StudentTCopulaLowRank"]

_COPULA = ("cov_factor", "scale_diag")


def _t_scores_from_normal(z: Tensor, df: float, log_norm_1d: float) -> Tensor:
    """Map standard normal scores ``z`` to Student's t scores ``T_df^-1(Phi(z))``.

    Uses log tails so scores far out keep their accuracy, and attaches the exact
    derivative ``dt/dz = phi(z) / t_df(t)`` via the chain rule.
    """
    with torch.no_grad():
        info = torch.finfo(z.dtype)
        lower = z < 0
        log_tail = _math.log_ndtr(-z.abs())
        max_t = math.sqrt(info.max) / (2.0 * max(df, 1.0))
        t_abs = standard_from_log_tail(log_tail, df).clamp(max=max_t)
        t0 = torch.where(lower, -t_abs, t_abs)
        log_t_pdf = log_norm_1d - 0.5 * (df + 1) * torch.log1p(t0 * t0 / df)
        max_log = 0.5 * math.log(info.max)
        jac = torch.exp((_math.normal_log_pdf(z) - log_t_pdf).clamp(max=max_log))
    if not torch.is_grad_enabled() or not z.requires_grad:
        return t0
    return t0 + jac * (z - z.detach())


def _normal_scores_from_t(t: Tensor, df: float) -> Tensor:
    """Map Student's t scores ``t`` to standard normal scores ``Phi^-1(T_df(t))`` (ONNX-safe)."""
    log_tail = standard_log_tail(t.abs(), df)
    body = _math.log1mexp(log_tail)
    negative = t < 0
    log_f = torch.where(negative, log_tail, body)
    log_s = torch.where(negative, body, log_tail)
    return _math.ndtri_log(log_f, log_s)


def _log1p_maha(u: Tensor, df: float) -> Tensor:
    """Return ``log(1 + |u|^2 / df)``, finite even when ``|u|^2`` overflows float32."""
    s = u.detach().abs().amax(-1).clamp(min=1.0)
    v = u / s[..., None]
    inv2 = 1 / (s * s)
    return 2 * torch.log(s) + torch.log1p((v * v).sum(-1) / df + (inv2 - 1))


class StudentTCopulaLowRank(DistributionHead):
    r"""Student's t copula head: continuous marginals with tail-dependent correlation.

    Couples the elements of a target vector, each with the distribution of a
    ``marginal`` head (gamma, Student's t, Weibull, ...), through a Student's t copula
    [1]_ with fixed degrees of freedom and a low-rank plus diagonal correlation matrix.
    Unlike :class:`GaussianCopulaLowRank`, a Student's t copula has symmetric upper and
    lower tail dependence, so extreme moves occur together across elements.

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
    df : float
        Degrees of freedom :math:`\nu > 0` of the copula. Fixed, not learned. Smaller
        values give stronger tail dependence; as :math:`\nu \to \infty` the copula
        approaches :class:`GaussianCopulaLowRank`.
    rank : int
        Rank ``R >= 1`` of the correlation factor.
    target_loc, target_scale : float or Tensor of shape (E,), default=None
        Standardisation statistics of the marginal's distribution parameters. ``None``
        means 0 and 1. See :meth:`~kleros.layers.DistributionHead.estimate_target_stats_`.

    Attributes
    ----------
    marginal : DistributionHead
        The marginal head.
    df : float
        Degrees of freedom of the copula.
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
        If the marginal's ``event_shape`` is not ``(E,)`` with ``E >= 2``, ``df <= 0``,
        ``rank < 1``, or the marginal has standardisation statistics of its own.

    See Also
    --------
    GaussianCopulaLowRank : No tail dependence; the limit as ``df`` goes to infinity.
    MultivariateStudentTLowRank : The special case of Student's t marginals with the same
        ``df``.

    Notes
    -----
    With the marginal cdf :math:`F_i` and density :math:`f_i` of element :math:`i`, the
    Student's t scores :math:`t_i = T_\nu^{-1}(F_i(y_i))` and the correlation matrix
    :math:`C = \tilde W \tilde W^\top + \operatorname{diag}(\tilde d^2)` (rows of
    ``[cov_factor, scale_diag]`` normalised to unit length),

    .. math::

        \log p(y) = \sum_i \log f_i(y_i)
                    + \log \frac{\Gamma(\frac{\nu + E}{2}) \Gamma(\frac{\nu}{2})^{E - 1}}
                                {\Gamma(\frac{\nu + 1}{2})^E}
                    - \tfrac12 \log\det C
                    - \frac{\nu + E}{2} \log\left(1 + \frac{t^\top C^{-1} t}{\nu}\right)
                    + \frac{\nu + 1}{2} \sum_i \log\left(1 + \frac{t_i^2}{\nu}\right).

    The scores :math:`t_i` are mapped from the marginal's tail-accurate normal scores via
    safeguarded Newton on the log tail, with exact chain-rule gradients
    :math:`\mathrm{d}t_i / \mathrm{d}z_i = \varphi(z_i) / t_\nu(t_i)`. The log tail of
    the Student's t keeps its relative accuracy for every ``df``: from ``df = 10`` on,
    Hill's normal transform [2]_ replaces the incomplete beta series where that series
    would cancel, so a large ``df`` approaches :class:`GaussianCopulaLowRank` (their log
    densities differ by about ``1 / df``). The Mahalanobis
    term uses the Woodbury identity and QR decomposition of
    :class:`MultivariateNormalLowRank`, scaled by its largest entry so it stays finite in
    float32. ``log_prob`` is joint; ``cdf``, quantiles and summaries are those of the
    marginal, unchanged. A ``mask`` gives the exact density of the observed elements.

    Samples draw :math:`t \sim t_\nu(0, C)` from noise parts ``"factor"`` (shape ``(R,)``),
    ``"diag"`` (shape ``(E,)``) and ``"w"`` (shape ``()``,
    :math:`\mathrm{Gamma}(\nu/2, \nu/2)`), map :math:`t_i` to normal scores via the
    ONNX-safe Student's t tail and ``ndtri_log``, and invert each marginal. ``rsample`` is
    not available and ``to_torch`` raises ``NotImplementedError``.

    :meth:`~kleros.layers.DistributionHead.expected_excess`, ``upper_cvar`` and
    ``lower_cvar`` are those of each element's marginal, from the marginal head, which
    must have ``has_cvar``; the copula sets its own ``has_cvar`` to the marginal's.

    :meth:`~kleros.layers.DistributionHead.entropy` is the joint one: the marginal
    entropies plus the copula's,
    :math:`\tfrac12 \log\det C + H_E(\nu) - E \, H_1(\nu)`, with :math:`H_n` the entropy of
    the standard :math:`n`-variate Student's t, a constant computed in Python. The
    constant is not 0 even for :math:`C = I` (-0.110 for :math:`\nu = 3`, :math:`E = 3`):
    uncorrelated t scores are not independent. With Student's t marginals of the
    copula's ``df`` it is the entropy of :class:`MultivariateStudentTLowRank` (design
    0045).

    References
    ----------
    .. [1] Demarta, S. and McNeil, A. J. (2005). The t copula and related copulas.
       *International Statistical Review* 73(1), 111-129.
       :doi:`10.1111/j.1751-5823.2005.tb00254.x`
    .. [2] Hill, G. W. (1970). Algorithm 395: Student's t-distribution.
       *Communications of the ACM* 13(10), 617-619. :doi:`10.1145/355598.362775`

    Examples
    --------
    >>> import torch
    >>> import kleros
    >>> marginal = kleros.layers.IndependentGamma(event_shape=4)
    >>> head = kleros.layers.StudentTCopulaLowRank(marginal=marginal, df=5.0, rank=2)
    >>> head.input_size
    20
    >>> params = head(torch.zeros(8, head.input_size))
    >>> head.log_prob(params, torch.ones(8, 4)).shape
    torch.Size([8])
    """

    joint_ndims = 1
    _noise_names = ("factor", "diag", "w")
    # Every marginal of MARGINALS has an entropy; the instance takes its marginal's flag.
    has_entropy = True

    def __init__(
        self,
        *,
        marginal: DistributionHead,
        df: float,
        rank: int,
        target_loc: float | Tensor | None = None,
        target_scale: float | Tensor | None = None,
    ) -> None:
        name = type(marginal).__name__
        if not isinstance(marginal, DistributionHead) or name not in MARGINALS:
            raise TypeError(
                f"StudentTCopulaLowRank needs a continuous marginal head with tail-accurate "
                f"normal scores, one of {', '.join(MARGINALS)}; got {marginal!r}"
            )
        shape = marginal.event_shape
        if len(shape) != 1 or shape[0] < 2:
            raise ValueError(
                f"StudentTCopulaLowRank couples the elements of one vector: the marginal "
                f"needs event_shape=E with E >= 2, got {name} with event_shape={shape}"
            )
        df = float(df)
        if not (math.isfinite(df) and df > 0):
            raise ValueError(f"StudentTCopulaLowRank needs a finite df > 0, got df={df!r}")
        if isinstance(rank, bool) or not isinstance(rank, int) or rank < 1:
            raise ValueError(f"StudentTCopulaLowRank expects an int rank >= 1, got {rank!r}")
        for stat, default in (("target_loc", 0.0), ("target_scale", 1.0)):
            buf = getattr(marginal, stat, None)
            if isinstance(buf, Tensor) and bool(torch.any(buf != default)):
                raise ValueError(
                    f"the marginal {name} has its own {stat}; the copula head standardises "
                    "its marginal itself: pass target_loc/target_scale to "
                    "StudentTCopulaLowRank or call its estimate_target_stats_, and leave the "
                    "marginal at its defaults"
                )
        object.__setattr__(self, "marginal", marginal)
        # The tails of each element are the marginal's, where it has them; the joint
        # entropy adds the copula's to the marginal entropies.
        object.__setattr__(self, "has_cvar", marginal.has_cvar)
        object.__setattr__(self, "has_entropy", marginal.has_entropy)
        self.df = df
        self.rank = rank
        self._log_norm_1d = (
            math.lgamma((df + 1) / 2) - math.lgamma(df / 2) - 0.5 * math.log(df * math.pi)
        )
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
        return {"marginal": self.marginal, "df": self.df, "rank": self.rank}

    def _constructor_kwargs(self) -> dict[str, object]:
        m = self.marginal
        return {
            "marginal": {"class": type(m).__name__, "kwargs": m._constructor_kwargs()},
            "df": self.df,
            "rank": self.rank,
        }

    def param_specs(self) -> dict[str, ParamSpec]:
        """Declare the marginal's distribution parameters, then the copula's.

        The marginal's keep their shapes, constraints and roles. ``cov_factor`` of shape
        ``(E, R)`` (``"real"``) and ``scale_diag`` of shape ``(E,)`` (``"positive"``)
        define the correlation; they are unitless and have no role.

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
        >>> head = kleros.layers.StudentTCopulaLowRank(marginal=marginal, df=5.0, rank=1)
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
        >>> head = kleros.layers.StudentTCopulaLowRank(marginal=marginal, df=5.0, rank=1)
        >>> head.supported_summaries()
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
        >>> head = kleros.layers.StudentTCopulaLowRank(marginal=marginal, df=5.0, rank=1)
        >>> head.default_summaries()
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
        """Return marginal log densities, Student's t scores and the support mask."""
        inside = self.marginal._in_support(y)
        y_safe = torch.where(inside, y, self.marginal._safe_value(mp))
        lp = self.marginal._log_prob(mp, y_safe)
        z = self.marginal._normal_score(mp, y_safe)
        t = _t_scores_from_normal(z, self.df, self._log_norm_1d)
        return lp, t, inside

    # ------------------------------------------------------------------ densities

    def _log_prob(self, p: Params, y: Tensor) -> Tensor:
        mp, w, d = self._split(p)
        lp, t, inside = self._scores(mp, y)
        u, log_det = woodbury_whiten(w, d, t)
        nu = self.df
        n = self.event_shape[0]
        const = (
            math.lgamma((nu + n) / 2)
            + (n - 1) * math.lgamma(nu / 2)
            - n * math.lgamma((nu + 1) / 2)
        )
        copula = (
            const
            - log_det
            - 0.5 * (nu + n) * _log1p_maha(u, nu)
            + 0.5 * (nu + 1) * torch.log1p(t * t / nu).sum(-1)
        )
        joint = lp.sum(-1) + copula
        return torch.where(inside.all(-1), joint, torch.full_like(joint, -torch.inf))

    def _log_prob_observed(self, p: Params, y: Tensor, observed: Tensor) -> Tensor:
        mp, w, d = self._split(p)
        lp, t, inside = self._scores(mp, y)
        m = observed.to(t.dtype)
        n = m.sum(-1)
        u, log_det = woodbury_whiten_observed(w, d, t, observed)
        nu = self.df
        const = (
            torch.lgamma((n + nu) / 2)
            + (n - 1) * math.lgamma(nu / 2)
            - n * math.lgamma((nu + 1) / 2)
        )
        copula = (
            const
            - log_det
            - 0.5 * (n + nu) * _log1p_maha(u, nu)
            + 0.5 * (nu + 1) * (torch.log1p(t * t / nu) * m).sum(-1)
        )
        joint = (lp * m).sum(-1) + copula
        # An observed target outside the support has density 0 (SPEC §8.5).
        valid = (inside | ~observed).all(-1)
        return torch.where(valid, joint, torch.full_like(joint, -torch.inf))

    # ------------------------------------------------------------------ marginal methods

    def _entropy(self, p: Params) -> Tensor:
        # The marginal entropies plus the copula's, the entropy of the t scores minus that
        # of independent ones: log sqrt(det C) + H_E(df) - E H_1(df), H_n the entropy of
        # the standard n-variate t, in Python. The constant is negative even for C = I,
        # where the t scores are uncorrelated but not independent (design 0045).
        mp, w, d = self._split(p)
        (e,) = self.event_shape
        const = _math.multivariate_student_t_entropy_float(
            self.df, e
        ) - e * _math.student_t_entropy_float(self.df)
        return self.marginal._entropy(mp).sum(-1) + low_rank_log_det(w, d) + const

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
        if part == "factor":
            return (self.rank,)
        if part == "w":
            return ()
        return self.event_shape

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
        half = torch.tensor(self.df / 2, dtype=dtype, device=device)
        w = torch.distributions.Gamma(half, half).rsample(shape[:-1], generator=generator)
        return {"factor": factor, "diag": diag, "w": w}

    def _transform_noise(self, p: Params, noise: Noise) -> Tensor:
        assert isinstance(noise, dict)
        mp, w, d = self._split(p)
        g = (w @ noise["factor"][..., None])[..., 0] + d * noise["diag"]
        t = g / torch.sqrt(noise["w"])[..., None]
        z = _normal_scores_from_t(t, self.df)
        return self.marginal._from_normal_score(mp, z)
