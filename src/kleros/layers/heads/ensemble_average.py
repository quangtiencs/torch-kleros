"""The average distribution of the members of an ensemble (design 0018)."""

import dataclasses
import math
import warnings
from collections.abc import Sequence
from typing import Self

import torch
from torch import Tensor, nn

from kleros._typing import Noise, Params
from kleros.layers.ensemble.linear import LinearEnsemble
from kleros.layers.heads._base import DistributionHead, ParamSpec, _no_autocast, _shape_str
from kleros.layers.heads._mixture import _MixtureHead
from kleros.layers.heads.bernoulli import IndependentBernoulli
from kleros.layers.heads.categorical import IndependentCategorical
from kleros.layers.heads.histogram import IndependentHistogram
from kleros.layers.heads.laplace import IndependentLaplace
from kleros.layers.heads.logistic import IndependentLogistic
from kleros.layers.heads.lognormal import IndependentLogNormal
from kleros.layers.heads.mixture_laplace import IndependentMixtureLaplace
from kleros.layers.heads.mixture_logistic import IndependentMixtureLogistic
from kleros.layers.heads.mixture_lognormal import IndependentMixtureLogNormal
from kleros.layers.heads.mixture_multivariate_normal import MixtureMultivariateNormalDiag
from kleros.layers.heads.mixture_normal import IndependentMixtureNormal
from kleros.layers.heads.mixture_student_t import IndependentMixtureStudentT
from kleros.layers.heads.multivariate_normal import MultivariateNormalTriL
from kleros.layers.heads.multivariate_normal_lowrank import MultivariateNormalLowRank
from kleros.layers.heads.multivariate_student_t import (
    MultivariateStudentTLowRank,
    MultivariateStudentTTriL,
)
from kleros.layers.heads.normal import IndependentNormal
from kleros.layers.heads.ordinal_logistic import IndependentOrdinalLogistic
from kleros.layers.heads.student_t import IndependentStudentT
from kleros.layers.matryoshka.linear import MatryoshkaLinear

__all__ = ["EnsembleAverageDistribution"]

# The mixture head of the same family, the view of a location-scale member (design 0018 D3).
_MIXTURE_OF: dict[type[DistributionHead], type[_MixtureHead]] = {
    IndependentNormal: IndependentMixtureNormal,
    IndependentLaplace: IndependentMixtureLaplace,
    IndependentLogistic: IndependentMixtureLogistic,
    IndependentLogNormal: IndependentMixtureLogNormal,
    IndependentStudentT: IndependentMixtureStudentT,
}
_MIXTURES = (
    IndependentMixtureNormal,
    IndependentMixtureLaplace,
    IndependentMixtureLogistic,
    IndependentMixtureLogNormal,
    IndependentMixtureStudentT,
    MixtureMultivariateNormalDiag,
)
_JOINT = (
    MultivariateNormalTriL,
    MultivariateNormalLowRank,
    MultivariateStudentTTriL,
    MultivariateStudentTLowRank,
)
_CLASSES = (IndependentCategorical, IndependentOrdinalLogistic)
# Members whose average distribution is the member itself with averaged probabilities.
_SAME_FAMILY = (IndependentCategorical, IndependentBernoulli, IndependentHistogram)
_MEMBERS: tuple[type[DistributionHead], ...] = (
    *_CLASSES,
    IndependentBernoulli,
    IndependentHistogram,
    *_MIXTURE_OF,
    *_MIXTURES,
    *_JOINT,
)
_TRAINING_WARNING = (
    "EnsembleAverageDistribution.log_prob and nll are the density of the average "
    "distribution and are called with gradients enabled in training mode. A loss built on "
    "them trains the members as the components of one mixture, and their disagreement "
    "stops measuring what the model does not know. Train each member on its own loss: "
    "kleros.losses.NLLLoss(head.member)(params, head.member_target(y)). For evaluation, "
    "call model.eval() or use torch.no_grad()"
)


class EnsembleAverageDistribution(DistributionHead):
    r"""Average distribution of the members of an ensemble.

    Wraps the head of one member and returns the average of the ``k`` members'
    distributions, :math:`p(y \mid x) = \frac1k \sum_i p_i(y \mid x)`, the prediction
    of a deep ensemble. It sits after a :class:`~kleros.layers.LinearEnsemble`, which
    gives one raw vector per member, so that the exported model serves the prediction
    of the ensemble and the split of its uncertainty into noise and disagreement.

    Read more in the :ref:`User Guide <ensemble-average>`.

    Parameters
    ----------
    member : DistributionHead
        The head of one member, which owns the standardisation, its buffers and
        :meth:`init_bias_`. Supported: :class:`IndependentCategorical`,
        :class:`IndependentOrdinalLogistic`, :class:`IndependentBernoulli`,
        :class:`IndependentHistogram`, :class:`IndependentNormal`,
        :class:`IndependentLaplace`, :class:`IndependentLogistic`,
        :class:`IndependentLogNormal`, :class:`IndependentStudentT`, the
        ``IndependentMixture*`` heads, :class:`MixtureMultivariateNormalDiag`,
        :class:`MultivariateNormalTriL`, :class:`MultivariateNormalLowRank`,
        :class:`MultivariateStudentTTriL` and :class:`MultivariateStudentTLowRank`.
    ensemble_size : int
        Number of members ``k >= 1``, the ``ensemble_size`` of the
        :class:`~kleros.layers.LinearEnsemble` before the head.

    Attributes
    ----------
    member : DistributionHead
        The head of one member. Losses take it: ``NLLLoss(head.member)``.
    ensemble_size : int
        Number of members. :func:`~kleros.layers.select_members_` updates it.
    event_shape : tuple of int
        The member's ``event_shape``.
    input_size : int
        Number of raw features per member, the member's ``input_size``.
    has_kl, has_crps, has_cvar : bool
        Whether the average distribution has a closed-form KL divergence (label and
        histogram members), CRPS (:class:`IndependentNormal`,
        :class:`IndependentMixtureNormal`, :class:`IndependentHistogram` and
        :class:`IndependentBernoulli` members), or expected excess and conditional
        values at risk (every member but the label ones).

    Raises
    ------
    TypeError
        If ``member`` is not one of the supported heads.
    ValueError
        If ``ensemble_size`` is not an int ``>= 1``.

    See Also
    --------
    TabMBackbone : The backbone whose members this head averages.
    LinearEnsemble : The output layer of each member.
    select_members_ : Keep a subset of the members after training.
    IndependentMixtureNormal : One network whose components share one loss, not an
        ensemble.

    Notes
    -----
    The average distribution of ``k`` members is

    .. math::

        p(y \mid x) = \frac1k \sum_{i=1}^k p_i(y \mid x),

    with :math:`p_i` the distribution of member :math:`i`, the member head applied to
    raw vector :math:`i`. Raw inputs are ``[B..., k, member.input_size]`` and the
    distribution parameters are the member's, ``[B..., k, ...]``; ``log_prob``,
    ``cdf``, the summaries and the quantiles have the shapes of a head without the
    member dim, and ``y`` is ``[B..., *event_shape]``.

    Like its member, the distribution is independent across the elements of the
    target, except for joint members (``MultivariateNormal*``,
    ``MultivariateStudentT*``, :class:`MixtureMultivariateNormalDiag`), whose
    ``log_prob`` averages the members' joint densities. ``log_prob`` is the
    ``logsumexp`` of the members' log densities minus :math:`\log k`, and ``cdf`` the
    mean of their cdfs. ``mean`` is the mean of the members' means, and ``stddev`` the
    root of the variance of the average distribution,

    .. math::

        \sigma^2 = \underbrace{\frac1k \sum_i \sigma_i^2}_{\text{noise}}
                 + \underbrace{\frac1k \sum_i (\mu_i - \mu)^2}_{\text{epistemic}},

    whose two parts are served as ``noise_stddev`` and ``epistemic_stddev``, for every
    member with a mean and a standard deviation. Label members serve ``probs``, the
    mean of the members' probabilities, and ``mode``.

    Quantiles, ``crps`` and ``kl_divergence`` are those of an existing head, the
    *view*, given parameters built from the members': the member head itself with the
    averaged probabilities for label and histogram members; ``IndependentMixture*`` of
    the member's family with ``k`` components (``k K`` for mixture members) for
    location-scale and mixture members; and :class:`IndependentMixtureNormal`
    (:class:`IndependentMixtureStudentT`) with the members' marginal locations and
    scales for joint members, whose quantiles are marginal. Their accuracy is that of
    the view: bisection, as stated in its Notes. ``expected_excess``, ``upper_cvar``
    and ``lower_cvar`` are the view's too: the excess of the average is the mean of the
    members' excesses, and the tail means are those of Rockafellar and Uryasev at the
    view's quantile; without a mean (Student's t members with ``df <= 1``) they raise
    ``ValueError``, and label members have none. Ordered classes have a cdf and
    quantiles; nominal classes have neither. Samples draw one member per element (per
    vector for joint members) with one uniform, then that member's sample; there is no
    ``rsample``.

    **Usage.** The head is for evaluation and serving; it is never trained.

    1. Train with ``NLLLoss(head.member)`` and ``head.member_target(y)``, never with a
       loss built on ``head.nll`` or ``head.log_prob``, the density of the average
       distribution: trained on it, the members split the data between them like the
       components of one mixture, and their disagreement stops measuring what the
       model does not know. Every loss of :mod:`kleros.losses` given this head raises
       ``TypeError``, and ``log_prob`` and ``nll`` warn when their params require
       gradients in training mode.
    2. An ``IndependentMixture*`` head behind :class:`LinearEnsemble` is not an
       ensemble: its components share one raw vector and one loss. Use this head with
       the single-component member.
    3. Models trained separately (a deep ensemble [1]_) combine only to evaluate and
       serve: stack their raw outputs into ``[B..., k, input_size]`` before this
       head. Every model needs the same member configuration and the same
       standardisation statistics, estimated once on the training targets, because the
       head maps the ``k`` raw vectors with the buffers of its one member.
    4. With ``per_member_batches=True`` of :class:`TabMBackbone`, ``y`` is already
       ``[B..., k, *event_shape]`` in training and goes to the loss as it is.
    5. ``epistemic_stddev`` grows where training data is sparse, but TabM members
       share most weights and disagree less than separate models: check the coverage
       of the intervals on held-out data before reading them as calibrated.
    6. Not for ``Variational*`` and ``SparseGP*`` heads, which own their last layer and
       have their own ``epistemic_stddev``.
    7. ``mean``, ``stddev``, ``log_prob`` and samples cost ``k`` times one member;
       quantiles bisect the cdf of the ``k`` members, which is slow for Student's t
       members, whose cdf is a series.

    References
    ----------
    .. [1] B. Lakshminarayanan, A. Pritzel and C. Blundell, "Simple and scalable
       predictive uncertainty estimation using deep ensembles", NeurIPS 2017.
       :arxiv:`1612.01474`

    Examples
    --------
    >>> import torch
    >>> import torch.nn as nn
    >>> import kleros
    >>> member = kleros.layers.IndependentNormal(event_shape=1)
    >>> head = kleros.layers.EnsembleAverageDistribution(member=member, ensemble_size=4)
    >>> backbone = kleros.layers.TabMBackbone(in_features=3, ensemble_size=4, hidden_size=8)
    >>> proj = kleros.layers.LinearEnsemble(
    ...     in_features=8, out_features=head.input_size, ensemble_size=4
    ... )
    >>> model = nn.Sequential(backbone, proj, head)
    >>> x, y = torch.randn(5, 3), torch.randn(5, 1)
    >>> params = model(x)
    >>> params["loc"].shape
    torch.Size([5, 4, 1])
    >>> loss = kleros.losses.NLLLoss(head.member)(params, head.member_target(y))
    >>> model = model.eval()
    >>> with torch.no_grad():
    ...     params = model(x)
    ...     head.nll(params, y).shape, head.epistemic_stddev(params).shape
    (torch.Size([5]), torch.Size([5, 1]))
    """

    _loss_error = (
        "is for evaluation and serving: train each member on its own loss, with the member "
        "head and the target head.member_target(y), e.g. "
        "kleros.losses.NLLLoss(head.member)(params, head.member_target(y))"
    )
    member: DistributionHead
    _view: DistributionHead | None  # the head of quantiles and the CRPS, for this k
    _ensemble_size: int

    def __init__(self, *, member: DistributionHead, ensemble_size: int) -> None:
        name = type(self).__name__
        if type(member) not in _MEMBERS:
            supported = ", ".join(c.__name__ for c in _MEMBERS)
            got = type(member).__name__
            raise TypeError(
                f"{name} supports the members {supported}; got {got}. Last-layer heads "
                "(Variational*, SparseGP*) have their own epistemic_stddev"
            )
        # param_specs() reads the member during DistributionHead.__init__, before
        # nn.Module can register it; the assignment below makes it a submodule.
        object.__setattr__(self, "member", member)
        # The member's joint dims and noise parts are this head's (instance values).
        object.__setattr__(self, "joint_ndims", member.joint_ndims)
        names = member._noise_names or ("noise",)
        object.__setattr__(self, "_noise_names", ("member", *names))
        super().__init__(event_shape=member.event_shape, min_positive=member.min_positive)
        self.member = member
        self.ensemble_size = ensemble_size
        crps = (
            IndependentNormal,
            IndependentMixtureNormal,
            IndependentHistogram,
            IndependentBernoulli,
        )
        object.__setattr__(self, "has_kl", isinstance(member, (*_CLASSES, *_SAME_FAMILY)))
        object.__setattr__(self, "has_crps", type(member) in crps)
        # Labels and ordered classes have no tail to average, whatever the mixture.
        object.__setattr__(self, "_tail_error", member._tail_error)
        # The tails are those of the view, or of the member with averaged probabilities;
        # every view (a mixture head) has them.
        tails = member.has_cvar if isinstance(member, _SAME_FAMILY) else True
        object.__setattr__(self, "has_cvar", member._tail_error is None and tails)

    @property
    def ensemble_size(self) -> int:
        """Number of members ``k``.

        The size of the member dim of the raw input and of the params. Setting it, as
        :func:`~kleros.layers.select_members_` does, rebuilds the heads that compute the
        quantiles and the CRPS.

        See Also
        --------
        select_members_ : Keep a subset of the members, and set this number.

        Examples
        --------
        >>> import kleros
        >>> member = kleros.layers.IndependentNormal()
        >>> head = kleros.layers.EnsembleAverageDistribution(member=member, ensemble_size=4)
        >>> head.ensemble_size
        4
        """
        return self._ensemble_size

    @ensemble_size.setter
    def ensemble_size(self, value: int) -> None:
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(
                f"{type(self).__name__} needs an int ensemble_size >= 1, the ensemble_size of "
                f"the LinearEnsemble before it; got {value!r}"
            )
        self._ensemble_size = value
        object.__setattr__(self, "_view", self._make_view(value))

    def _make_view(self, k: int) -> DistributionHead | None:
        """Return the head that computes quantiles and the CRPS of the average distribution."""
        m = self.member
        df: float | None = getattr(m, "df", None)
        if type(m) in _MIXTURE_OF:
            family: type[_MixtureHead] = _MIXTURE_OF[type(m)]
        elif isinstance(m, _JOINT):
            family = IndependentMixtureNormal if df is None else IndependentMixtureStudentT
        elif isinstance(m, _MIXTURES):
            family, k = type(m), k * m.num_components
        else:
            return None
        steps = getattr(m, "bisection_steps", 30)
        if df is not None:
            return IndependentMixtureStudentT(
                df=df, num_components=k, event_shape=self.event_shape, bisection_steps=steps
            )
        return family(num_components=k, event_shape=self.event_shape, bisection_steps=steps)

    # ------------------------------------------------------------------ declaration

    def param_specs(self) -> dict[str, ParamSpec]:
        """Declare the member's distribution parameters, without their roles.

        The raw layout of one member is the member's; the raw input holds one such
        vector per member. The roles are dropped because the member standardises: the
        head owns no buffers.

        Returns
        -------
        dict of str to ParamSpec
            The member's distribution parameters, in raw-layout order.

        See Also
        --------
        DistributionHead.param_specs : The contract of this method.

        Examples
        --------
        >>> import kleros
        >>> member = kleros.layers.IndependentNormal()
        >>> head = kleros.layers.EnsembleAverageDistribution(member=member, ensemble_size=4)
        >>> list(head.param_specs())
        ['loc', 'scale']
        """
        return {n: dataclasses.replace(s, role=None) for n, s in self.member.param_specs().items()}

    def supported_summaries(self) -> tuple[str, ...]:
        """Return the member's summaries, plus ``noise_stddev`` and ``epistemic_stddev``.

        The two extra summaries exist when the member has a mean and a standard
        deviation. The member's ``"entropy"`` is left out: the average of the members is a
        mixture, whose entropy has no closed form.

        Returns
        -------
        tuple of str
            Names of the summaries the head can serve.

        See Also
        --------
        default_summaries : The summaries served by default.

        Examples
        --------
        >>> import kleros
        >>> member = kleros.layers.IndependentNormal()
        >>> head = kleros.layers.EnsembleAverageDistribution(member=member, ensemble_size=4)
        >>> head.supported_summaries()
        ('mean', 'stddev', 'noise_stddev', 'epistemic_stddev')
        """
        own = tuple(s for s in self.member.supported_summaries() if s != "entropy")
        if "mean" in own and "stddev" in own:
            own = (*own, "noise_stddev", "epistemic_stddev")
        return own + self._entropy_summary()

    def default_summaries(self) -> tuple[str, ...]:
        """Return the member's default summaries.

        An exported model serves them unless ``summaries=`` says otherwise, computed for
        the average distribution.

        Returns
        -------
        tuple of str
            Names among :meth:`supported_summaries`.

        See Also
        --------
        supported_summaries : All summaries the head can serve.

        Examples
        --------
        >>> import kleros
        >>> member = kleros.layers.IndependentNormal()
        >>> head = kleros.layers.EnsembleAverageDistribution(member=member, ensemble_size=4)
        >>> head.default_summaries()
        ('mean',)
        """
        return self.member.default_summaries()

    def default_quantiles(self) -> tuple[float, ...]:
        """Return the member's default quantile levels.

        An exported model serves them unless ``quantiles=`` says otherwise, computed for
        the average distribution.

        Returns
        -------
        tuple of float
            Levels in ``(0, 1)``.

        See Also
        --------
        quantiles : The quantiles at given levels.

        Examples
        --------
        >>> import kleros
        >>> member = kleros.layers.IndependentNormal()
        >>> head = kleros.layers.EnsembleAverageDistribution(member=member, ensemble_size=4)
        >>> head.default_quantiles()
        (0.5, 0.9)
        """
        return self.member.default_quantiles()

    def _signature_kwargs(self) -> dict[str, object]:
        return {"member": self.member, "ensemble_size": self.ensemble_size}

    def _constructor_kwargs(self) -> dict[str, object]:
        m = self.member
        return {
            "member": {"class": type(m).__name__, "kwargs": m._constructor_kwargs()},
            "ensemble_size": self.ensemble_size,
        }

    def extra_repr(self) -> str:
        """Return ``ensemble_size``; ``repr`` shows the member as a child module."""
        return f"ensemble_size={self.ensemble_size}"

    def _summary_hint(self, name: str) -> str:
        if name in ("noise_stddev", "epistemic_stddev"):
            return "; they need a member with a mean and a standard deviation"
        return self.member._summary_hint(name)

    def _export_warnings(self, p: Params, summaries: Sequence[str]) -> list[str]:
        own = self.member.supported_summaries()
        return self.member._export_warnings(p, [s for s in summaries if s in own])

    # ------------------------------------------------------------------ the member's state

    def forward(
        self,
        raw: Tensor,
        *,
        target_loc: Tensor | None = None,
        target_scale: Tensor | None = None,
        **known: Tensor,
    ) -> Params:
        """Map the raw outputs of every member to the member's distribution parameters.

        Applies the member head to the raw vector of each member. The result has the
        member dim before the shapes of the member's distribution parameters.

        Parameters
        ----------
        raw : Tensor of shape (*batch_shape, ensemble_size, input_size)
            Output of the :class:`~kleros.layers.LinearEnsemble` that feeds the head.
        target_loc, target_scale : Tensor of shape (*batch_shape, *event_shape), \
default=None
            :term:`Per-row statistics <per-row statistics>` of the member, the same for
            every member. ``None`` uses the member's buffers.
        **known : Tensor of shape (*batch_shape, *spec.shape)
            Values of the member's known distribution parameters, the same for every
            member.

        Returns
        -------
        dict of str to Tensor
            The member's distribution parameters, each of shape
            ``(*batch_shape, ensemble_size, *spec.shape)``.

        Raises
        ------
        ValueError
            If ``raw`` does not end in ``(ensemble_size, input_size)``, or a statistic or
            known value does not start with the batch shape.

        See Also
        --------
        member_target : The target of the members' loss.

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> member = kleros.layers.IndependentNormal(event_shape=2)
        >>> head = kleros.layers.EnsembleAverageDistribution(member=member, ensemble_size=4)
        >>> head(torch.zeros(3, 4, head.input_size))["scale"].shape
        torch.Size([3, 4, 2])
        """
        k = self.ensemble_size
        if raw.ndim < 2 or tuple(raw.shape[-2:]) != (k, self.input_size):
            raise ValueError(
                f"{self._call_repr()} expects raw of shape [B..., ensemble_size, input_size] "
                f"= [B..., {k}, {self.input_size}], one raw vector per member, got "
                f"{_shape_str(raw.shape)}; feed it from "
                f"LinearEnsemble(..., out_features={self.input_size}, ensemble_size={k})"
            )
        batch = tuple(raw.shape[:-2])

        def per_member(name: str, t: Tensor) -> Tensor:
            if not isinstance(t, Tensor):
                return t  # the member raises TypeError
            if tuple(t.shape[: len(batch)]) != batch:
                raise ValueError(
                    f"{type(self).__name__}.forward expects {name} of shape [B..., ...] with "
                    f"B... = {_shape_str(batch)} (the same value for every member), got "
                    f"{_shape_str(t.shape)}"
                )
            return t.unsqueeze(len(batch)).expand(*batch, k, *t.shape[len(batch) :])

        loc = None if target_loc is None else per_member("target_loc", target_loc)
        scale = None if target_scale is None else per_member("target_scale", target_scale)
        values = {n: per_member(n, t) for n, t in known.items()}
        params: Params = self.member(raw, target_loc=loc, target_scale=scale, **values)
        return params

    @torch.no_grad()
    def estimate_target_stats_(
        self, y: Tensor, mask: Tensor | None = None, *, robust: bool = False
    ) -> Self:
        """Set the member's standardisation from training targets.

        Calls :meth:`member.estimate_target_stats_ <DistributionHead.estimate_target_stats_>`
        with the same arguments: one set of statistics, used by every member.

        Parameters
        ----------
        y : Tensor of shape (*N, *event_shape)
            Training targets in original units, one per row, not per member.
        mask : Tensor of shape (*N,) or (*N, *event_shape), dtype=bool, default=None
            ``True`` marks observed entries. ``None`` means all observed.
        robust : bool, default=False
            The member's robust statistics.

        Returns
        -------
        EnsembleAverageDistribution
            ``self``.

        Raises
        ------
        TypeError, ValueError
            As the member's :meth:`~DistributionHead.estimate_target_stats_`.

        See Also
        --------
        DistributionHead.estimate_target_stats_ : The member's method.

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> member = kleros.layers.IndependentNormal()
        >>> head = kleros.layers.EnsembleAverageDistribution(member=member, ensemble_size=4)
        >>> _ = head.estimate_target_stats_(torch.tensor([1.0, 3.0]))
        >>> head.member.target_loc
        tensor(2.)
        """
        self.member.estimate_target_stats_(y, mask, robust=robust)
        return self

    def init_bias_(
        self,
        proj: nn.Linear | LinearEnsemble | MatryoshkaLinear,
        zero_weight: bool = False,
        **values: float | Tensor,
    ) -> None:
        """Set the bias of ``proj`` so that every member starts at given values.

        Calls :meth:`member.init_bias_ <DistributionHead.init_bias_>`: on a
        :class:`~kleros.layers.LinearEnsemble`, every member gets the same bias.

        Parameters
        ----------
        proj : torch.nn.Linear or LinearEnsemble
            The output layer that feeds the head.
        zero_weight : bool, default=False
            Also zero the weights of those outputs.
        **values : float or Tensor
            Starting values of the member's distribution parameters, in original units.

        Raises
        ------
        ValueError
            As the member's :meth:`~DistributionHead.init_bias_`.

        See Also
        --------
        DistributionHead.init_bias_ : The member's method.

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> member = kleros.layers.IndependentNormal()
        >>> head = kleros.layers.EnsembleAverageDistribution(member=member, ensemble_size=4)
        >>> proj = kleros.layers.LinearEnsemble(
        ...     in_features=8, out_features=head.input_size, ensemble_size=4
        ... )
        >>> head.init_bias_(proj, zero_weight=True, loc=3.0)
        >>> with torch.no_grad():
        ...     head(proj(torch.randn(2, 4, 8)))["loc"][0]
        tensor([3., 3., 3., 3.])
        """
        self.member.init_bias_(proj, zero_weight, **values)

    def member_target(self, y: Tensor) -> Tensor:
        """Repeat the target for every member, the target of the members' loss.

        Inserts the member dim before the event dims, as a view that copies nothing.
        Give the result to a loss of the member, ``NLLLoss(head.member)``, with the
        params of the head.

        Parameters
        ----------
        y : Tensor of shape (*batch_shape, *event_shape)
            One target per row.

        Returns
        -------
        Tensor of shape (*batch_shape, ensemble_size, *event_shape)
            The same target for every member.

        Raises
        ------
        ValueError
            If ``y`` does not end in ``event_shape``.

        See Also
        --------
        kleros.losses.NLLLoss : The loss of each member.

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> member = kleros.layers.IndependentNormal(event_shape=2)
        >>> head = kleros.layers.EnsembleAverageDistribution(member=member, ensemble_size=4)
        >>> head.member_target(torch.zeros(8, 2)).shape
        torch.Size([8, 4, 2])
        """
        e = self.event_shape
        n = y.ndim - len(e)
        if n < 0 or tuple(y.shape[n:]) != e:
            raise ValueError(
                f"{type(self).__name__}.member_target expects y of shape [B..., *event_shape] "
                f"= [B..., {', '.join(map(str, e))}], one target per row, got "
                f"{_shape_str(y.shape)}"
            )
        return y.unsqueeze(n).expand(*y.shape[:n], self.ensemble_size, *e)

    # ------------------------------------------------------------------ checks

    def _check_params(self, p: Params) -> tuple[Params, tuple[int, ...]]:
        p, batch = self.member._check_params(p)
        k = self.ensemble_size
        if not batch or batch[-1] != k:
            raise ValueError(
                f"{self._call_repr()} takes the member's params with the member dim last in "
                f"the batch shape, [B..., {k}, ...], as head(raw) returns them; got the batch "
                f"shape {_shape_str(batch)}"
            )
        return p, batch[:-1]

    def _warn_training(self, p: Params) -> None:
        if (
            self.training
            and torch.is_grad_enabled()
            and any(isinstance(t, Tensor) and t.requires_grad for t in p.values())
        ):
            warnings.warn(_TRAINING_WARNING, UserWarning, stacklevel=4)

    def _k_dim(self, t: Tensor, trailing: int) -> int:
        """Return the member dim of ``t``, which ends in ``trailing`` dims after it."""
        return t.ndim - trailing - 1

    # ------------------------------------------------------------------ public methods

    @_no_autocast
    def log_prob(self, p: Params, y: Tensor) -> Tensor:
        r"""Compute the log density of the average distribution per element.

        Per vector for joint members. Out-of-support values give ``-inf``. It warns
        when the params require gradients and the head is in training mode: train the
        members with a loss of :attr:`member` instead.

        Parameters
        ----------
        p : dict of str to Tensor
            Distribution parameters returned by the head, ``[B..., k, ...]``.
        y : Tensor of shape (*batch_shape, *event_shape)
            Targets in original units, one per row.

        Returns
        -------
        Tensor of shape (*batch_shape, *event_shape)
            ``logsumexp`` of the members' log densities minus :math:`\log k`; without
            the last event dim for joint members.

        Raises
        ------
        TypeError
            If ``p`` is not the dict returned by the head.
        ValueError
            If the shapes of ``p`` or ``y`` do not match.

        Warns
        -----
        UserWarning
            If gradients are enabled, ``p`` requires them and the head is in training
            mode.

        See Also
        --------
        nll : The negative, summed over event dims.
        member_target : The target of the members' loss.

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> member = kleros.layers.IndependentNormal()
        >>> head = kleros.layers.EnsembleAverageDistribution(member=member, ensemble_size=2)
        >>> p = {"loc": torch.tensor([[-1.0, 1.0]]), "scale": torch.ones(1, 2)}
        >>> head.log_prob(p, torch.zeros(1)).round(decimals=4)
        tensor([-1.4189])
        """
        self._warn_training(p)
        return super().log_prob(p, y)

    @_no_autocast
    def noise_stddev(self, p: Params) -> Tensor:
        r"""Compute the root of the members' mean variance, the noise they predict.

        It is the part of :meth:`stddev` that remains where the members agree: the
        noise of the data, as each member sees it.

        Parameters
        ----------
        p : dict of str to Tensor
            Distribution parameters returned by the head.

        Returns
        -------
        Tensor of shape (*batch_shape, *event_shape)
            :math:`\sqrt{\frac1k \sum_i \sigma_i^2}`, in original units.

        Raises
        ------
        ValueError
            If the member has no mean or no standard deviation.

        See Also
        --------
        epistemic_stddev : The members' disagreement.
        stddev : Both parts: ``stddev**2 = noise_stddev**2 + epistemic_stddev**2``.

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> member = kleros.layers.IndependentNormal()
        >>> head = kleros.layers.EnsembleAverageDistribution(member=member, ensemble_size=2)
        >>> p = {"loc": torch.tensor([[-1.0, 1.0]]), "scale": torch.ones(1, 2)}
        >>> head.noise_stddev(p)
        tensor([1.])
        """
        self._check_summary("noise_stddev")
        p, _ = self._check_params(p)
        return torch.sqrt(self._moments(p)[1])

    @_no_autocast
    def epistemic_stddev(self, p: Params) -> Tensor:
        r"""Compute the standard deviation of the members' means, their disagreement.

        It grows where the members disagree, for example where the training data was
        sparse.

        Parameters
        ----------
        p : dict of str to Tensor
            Distribution parameters returned by the head.

        Returns
        -------
        Tensor of shape (*batch_shape, *event_shape)
            :math:`\sqrt{\frac1k \sum_i (\mu_i - \mu)^2}`, in original units.

        Raises
        ------
        ValueError
            If the member has no mean or no standard deviation.

        See Also
        --------
        noise_stddev : The noise the members predict.
        stddev : Both parts: ``stddev**2 = noise_stddev**2 + epistemic_stddev**2``.

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> member = kleros.layers.IndependentNormal()
        >>> head = kleros.layers.EnsembleAverageDistribution(member=member, ensemble_size=2)
        >>> p = {"loc": torch.tensor([[-1.0, 1.0]]), "scale": torch.ones(1, 2)}
        >>> head.epistemic_stddev(p)
        tensor([1.])
        """
        self._check_summary("epistemic_stddev")
        p, _ = self._check_params(p)
        return torch.sqrt(self._moments(p)[2])

    @_no_autocast
    def probs(self, p: Params) -> Tensor:
        """Compute the class probabilities, the mean of the members' probabilities.

        Computed in log space, as ``logsumexp`` of the members' log probabilities minus
        ``log k``, so that rare classes keep their relative accuracy.

        Parameters
        ----------
        p : dict of str to Tensor
            Distribution parameters returned by the head.

        Returns
        -------
        Tensor of shape (*batch_shape, *event_shape, num_categories)
            Probabilities that sum to 1 over the last dim.

        Raises
        ------
        ValueError
            If the member has no classes.

        See Also
        --------
        mode : The most probable class.

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> member = kleros.layers.IndependentCategorical(num_categories=2)
        >>> head = kleros.layers.EnsembleAverageDistribution(member=member, ensemble_size=2)
        >>> logits = torch.tensor([[[0.0, 50.0], [0.0, 0.0]]])
        >>> head.probs({"logits": logits})
        tensor([[0.2500, 0.7500]])
        """
        self._check_summary("probs")
        p, _ = self._check_params(p)
        return torch.exp(self._mixed_class_log_probs(p))

    @_no_autocast
    def mode(self, p: Params) -> Tensor:
        """Return the most probable class of the average distribution as ``int64``.

        It is the class with the largest mean probability over the members, which may
        differ from the class most members vote for.

        Parameters
        ----------
        p : dict of str to Tensor
            Distribution parameters returned by the head.

        Returns
        -------
        Tensor of shape (*batch_shape, *event_shape), dtype=int64
            Class indices, ``argmax`` of :meth:`probs`.

        Raises
        ------
        ValueError
            If the member has no classes.

        See Also
        --------
        probs : The class probabilities.

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> member = kleros.layers.IndependentCategorical(num_categories=2)
        >>> head = kleros.layers.EnsembleAverageDistribution(member=member, ensemble_size=2)
        >>> head.mode({"logits": torch.tensor([[[0.0, 50.0], [0.0, 0.0]]])})
        tensor([1])
        """
        self._check_summary("mode")
        p, _ = self._check_params(p)
        return torch.argmax(self._mixed_class_log_probs(p), -1)

    def to_torch(self, p: Params) -> torch.distributions.Distribution:
        """Return the equivalent ``torch.distributions`` object.

        A ``MixtureSameFamily`` with equal weights for location-scale, mixture and joint
        members, and the member's distribution with the averaged probabilities for
        label members.

        Parameters
        ----------
        p : dict of str to Tensor
            Distribution parameters returned by the head.

        Returns
        -------
        torch.distributions.Distribution
            Batch shape ``batch_shape`` and event shape ``event_shape``, as
            ``Independent`` over the event dims where the member is.

        Raises
        ------
        NotImplementedError
            If the member has no ``torch.distributions`` equivalent (histogram,
            multivariate Student's t).

        See Also
        --------
        log_prob : The same density, computed by the head.

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> member = kleros.layers.IndependentNormal()
        >>> head = kleros.layers.EnsembleAverageDistribution(member=member, ensemble_size=2)
        >>> p = {"loc": torch.tensor([[-1.0, 1.0]]), "scale": torch.ones(1, 2)}
        >>> head.to_torch(p).log_prob(torch.zeros(1)).round(decimals=4)
        tensor([-1.4189])
        """
        p, _ = self._check_params(p)
        m = self.member
        e = len(self.event_shape) - self.joint_ndims
        if isinstance(m, _JOINT):
            comp = m.to_torch(p)  # batch [B..., k], event (E,)
            weights = torch.zeros(comp.batch_shape, dtype=_dtype(p), device=_device(p))
            return torch.distributions.MixtureSameFamily(
                torch.distributions.Categorical(logits=weights), comp
            )
        if isinstance(m, _SAME_FAMILY):
            return m.to_torch(self._mixed_params(p))
        if isinstance(m, IndependentOrdinalLogistic):
            d: torch.distributions.Distribution = torch.distributions.Categorical(
                logits=self._mixed_class_log_probs(p)
            )
        else:
            assert self._view is not None
            d = self._view._to_torch(self._view_params(p))
        return torch.distributions.Independent(d, e) if e else d

    # ------------------------------------------------------------------ hooks

    def _member_means(self, p: Params) -> tuple[Tensor, Tensor, int]:
        """Return the members' means, their mean (keeping the member dim) and that dim."""
        m = self.member.mean(p)
        kd = self._k_dim(m, len(self.event_shape))
        return m, m.mean(kd, keepdim=True), kd

    def _moments(self, p: Params) -> tuple[Tensor, Tensor, Tensor]:
        """Return the mean, the mean member variance and the variance of the member means.

        Only for members with a standard deviation: the mean alone comes from
        :meth:`_member_means`, so that it is served where the variance does not exist.
        """
        m, mean, kd = self._member_means(p)
        s = self.member.stddev(p)
        return mean.squeeze(kd), (s * s).mean(kd), ((m - mean) ** 2).mean(kd)

    def _mixed_class_log_probs(self, p: Params) -> Tensor:
        """Return the log of the mean of the members' class probabilities, ``[B..., *E, K]``."""
        m = self.member
        if isinstance(m, IndependentOrdinalLogistic):
            lp = m._class_log_probs(p)
        else:
            lp = torch.log_softmax(p["logits"], -1)
        kd = self._k_dim(lp, len(self.event_shape) + 1)
        return torch.logsumexp(lp, kd) - math.log(self.ensemble_size)

    def _mixed_params(self, p: Params) -> Params:
        """Return the params of a same-family member with the averaged probabilities."""
        if isinstance(self.member, IndependentBernoulli):
            logits = p["logits"]
            kd = self._k_dim(logits, len(self.event_shape))
            # logit of the mean probability; the log k of both terms cancels.
            pos = torch.logsumexp(nn.functional.logsigmoid(logits), kd)
            neg = torch.logsumexp(nn.functional.logsigmoid(-logits), kd)
            return {"logits": pos - neg}
        return {"logits": self._mixed_class_log_probs(p)}

    def _view_params(self, p: Params) -> Params:
        """Return the params of the mixture view, the component dim last."""
        m = self.member
        e = len(self.event_shape)
        if isinstance(m, _MIXTURES):
            specs = m.param_specs()
            out: Params = {}
            for name in ("logits", "loc", "scale"):
                t = p[name]
                if name == "logits":
                    t = torch.log_softmax(t, -1)
                kd = self._k_dim(t, len(specs[name].shape))
                out[name] = t.movedim(kd, -2).flatten(-2)
            return out
        loc = p["loc"]
        scale = m._sigma(p) if isinstance(m, _JOINT) else p["scale"]
        kd = self._k_dim(loc, e)
        loc, scale = loc.movedim(kd, -1), scale.movedim(kd, -1)
        return {"logits": torch.zeros_like(loc), "loc": loc, "scale": scale}

    def _log_prob(self, p: Params, y: Tensor) -> Tensor:
        lp = self.member.log_prob(p, self.member_target(y))
        kd = self._k_dim(lp, len(self.event_shape) - self.joint_ndims)
        return torch.logsumexp(lp, kd) - math.log(self.ensemble_size)

    def _cdf(self, p: Params, y: Tensor) -> Tensor:
        if isinstance(self.member, IndependentCategorical):
            raise NotImplementedError(
                f"{type(self).__name__} of an IndependentCategorical member has no cdf: class "
                "labels have no order. Use log_prob, probs or mode"
            )
        c = self.member.cdf(p, self.member_target(y))
        return c.mean(self._k_dim(c, len(self.event_shape)))

    def _cdf_below(self, p: Params, y: Tensor) -> Tensor:
        if isinstance(self.member, IndependentCategorical):
            return self._cdf(p, y)  # raises: labels have no order
        c = self.member.cdf_below(p, self.member_target(y))
        return c.mean(self._k_dim(c, len(self.event_shape)))

    def _mean(self, p: Params) -> Tensor:
        _, mean, kd = self._member_means(p)
        return mean.squeeze(kd)

    def _stddev(self, p: Params) -> Tensor:
        _, noise, epistemic = self._moments(p)
        return torch.sqrt(noise + epistemic)

    def _quantiles(self, p: Params, levels: list[float]) -> Tensor:
        m = self.member
        if isinstance(m, IndependentCategorical):
            raise NotImplementedError(
                f"{type(self).__name__} of an IndependentCategorical member has no quantiles: "
                "class labels have no order. Use probs or mode, and pass quantiles=() to "
                "export_onnx"
            )
        if isinstance(m, IndependentOrdinalLogistic):
            # The smallest class whose cdf reaches q.
            cum = torch.cumsum(torch.exp(self._mixed_class_log_probs(p)), -1)
            q = torch.tensor(levels, dtype=cum.dtype, device=cum.device)
            below = (cum[..., None, :] < q[:, None]).sum(-1)
            return below.clamp(max=m.num_categories - 1).to(cum.dtype)
        if isinstance(m, _SAME_FAMILY):
            return m.quantiles(self._mixed_params(p), levels)
        assert self._view is not None
        return self._view.quantiles(self._view_params(p), levels)

    def _tail_view(self, p: Params) -> tuple[DistributionHead, Params]:
        """Return the head and params whose tails are those of the average distribution.

        The member with averaged probabilities for histogram and Bernoulli members, else
        the mixture view, as for the quantiles. Raises ``ValueError`` without a mean.
        """
        if "mean" not in self.supported_summaries():
            df = getattr(self.member, "df", None)
            raise ValueError(
                f"{type(self).__name__} of {type(self.member).__name__} members has no mean "
                f"for df <= 1, got df={df!r}, so its expected excess and conditional values "
                "at risk are infinite; use df > 1"
            )
        if isinstance(self.member, _SAME_FAMILY):
            return self.member, self._mixed_params(p)
        assert self._view is not None
        return self._view, self._view_params(p)

    def _expected_excess(self, p: Params, k: Tensor) -> Tensor:
        head, q = self._tail_view(p)
        return head._expected_excess(q, k)

    def _expected_deficit(self, p: Params, k: Tensor) -> Tensor:
        head, q = self._tail_view(p)
        return head._expected_deficit(q, k)

    def _tail_means(self, p: Params, levels: list[float], upper: bool) -> Tensor:
        head, q = self._tail_view(p)
        return head._tail_means(q, levels, upper)

    def _safe_value(self, p: Params) -> Tensor:
        v = self.member.safe_value(p)
        return v.select(self._k_dim(v, len(self.event_shape)), 0)

    def _kl(self, p: Params, q: Params) -> Tensor:
        if isinstance(self.member, IndependentOrdinalLogistic):
            lp, lq = self._mixed_class_log_probs(p), self._mixed_class_log_probs(q)
            return (torch.exp(lp) * (lp - lq)).sum(-1)
        return self.member.kl_divergence(self._mixed_params(p), self._mixed_params(q))

    def _crps(self, p: Params, y: Tensor) -> Tensor:
        if isinstance(self.member, IndependentHistogram | IndependentBernoulli):
            return self.member.crps(self._mixed_params(p), y)
        assert self._view is not None
        return self._view.crps(self._view_params(p), y)

    def _draw_noise(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        device: torch.device,
        generator: torch.Generator | None,
    ) -> Noise:
        choice = shape[: len(shape) - self.joint_ndims]
        u = torch.rand(choice, dtype=dtype, device=device, generator=generator)
        inner = self.member._draw_noise(shape, dtype, device, generator)
        return {"member": u, **(inner if isinstance(inner, dict) else {"noise": inner})}

    def _noise_tail(self, part: str) -> tuple[int, ...]:
        if part == "member":
            return self.event_shape[: len(self.event_shape) - self.joint_ndims]
        return self.member._noise_tail("" if part == "noise" else part)

    def _transform_noise(self, p: Params, noise: Noise) -> Tensor:
        assert isinstance(noise, dict)
        u = noise["member"]
        k = self.ensemble_size
        # One member per element (per vector for joint members), [S..., B..., *E'].
        index = torch.floor(u * k).clamp(0, k - 1).long()
        e = len(self.event_shape) - self.joint_ndims
        specs = self.member.param_specs()
        chosen: Params = {}
        lead = index.ndim - e  # sample and batch dims
        for name, t in p.items():
            kd = self._k_dim(t, len(specs[name].shape))  # = number of batch dims
            tail = tuple(t.shape[kd + 1 + e :])  # dims after the elements
            at = index.unsqueeze(lead).reshape(
                *index.shape[:lead], 1, *index.shape[lead:], *([1] * len(tail))
            )
            at = at.expand(*at.shape[: lead + 1 + e], *tail)
            source = t.expand(*index.shape[: lead - kd], *t.shape)
            chosen[name] = torch.gather(source, lead, at).squeeze(lead)
        inner: Noise = (
            noise["noise"]
            if "noise" in noise
            else {n: v for n, v in noise.items() if n != "member"}
        )
        return self.member._transform_noise(chosen, inner)

    def _to_support(self, y: Tensor) -> Tensor:
        return self.member._to_support(y)


def _dtype(p: Params) -> torch.dtype:
    return next(iter(p.values())).dtype


def _device(p: Params) -> torch.device:
    return next(iter(p.values())).device
