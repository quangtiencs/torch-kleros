"""Training losses."""

import math
import os
import sys
import warnings
from typing import ClassVar, Literal

import torch
from torch import Tensor, nn

from kleros._typing import Params
from kleros.infer import _bayesian_modules, kl_divergence
from kleros.layers.bayesian._base import BayesianModule
from kleros.layers.heads._base import DistributionHead, _expand_per_element, _shape_str

__all__ = ["CRPSLoss", "ELBOLoss", "NLLLoss"]

_REDUCTIONS = ("mean", "sum", "none")

# Targets in standardised units should have a spread near 1. Outside these bounds training
# is slow (large raw outputs) or limited by the scale floor min_positive (tiny spreads).
_SPREAD_BOUNDS = (1e-3, 1e3)
_MAX_CENTRE = 1e3
# Fewer observed values per element give a batch std too noisy to judge (affine heads).
_MIN_VALUES = 8
_LIBRARY_DIRS = tuple(
    os.path.dirname(m.__file__) + os.sep for m in (torch, sys.modules["kleros"]) if m.__file__
)


def _user_stacklevel() -> int:
    """Return the ``stacklevel`` of the first caller outside torch and kleros.

    A loss is called through ``nn.Module.__call__``, so a fixed ``stacklevel`` would point
    at torch's dispatch code rather than at the line of the training loop.
    """
    level, frame = 1, sys._getframe(1)
    while frame.f_code.co_filename.startswith(_LIBRARY_DIRS) and frame.f_back is not None:
        frame, level = frame.f_back, level + 1
    return level


def _target_scale_message(
    head: DistributionHead, y: Tensor, observed: Tensor, label: str
) -> str | None:
    """Describe targets whose standardised scale is far from 1, or return ``None``."""
    moments = head._standardised_moments(y, observed)
    if moments is None:
        return None
    n, centre, spread = moments
    # A zero spread (constant targets, or only zeros for a count head) says nothing about
    # the scale; estimate_target_stats_ rejects it separately.
    valid = (n >= (1 if head._scale_only else _MIN_VALUES)) & (spread > 0)
    lo, hi = _SPREAD_BOUNDS
    off = valid & ((spread < lo) | (spread > hi))
    if not head._scale_only:
        off = off | (valid & (centre.abs() > _MAX_CENTRE))
    if not bool(off.any()):
        return None
    # Report the element furthest from a spread of 1 and a centre of 0.
    badness = torch.where(off, spread.log().abs() + centre.abs().log1p(), -1.0)
    i = int(badness.flatten().argmax())
    c, s = float(centre.flatten()[i]), float(spread.flatten()[i])
    loc, scale = (t.flatten()[i] for t in head._buffers_in(torch.float64, y.device))
    stats = (
        f"target_scale={float(scale):.3g}"
        if head._scale_only
        else f"target_loc={float(loc):.3g}, target_scale={float(scale):.3g}"
    )
    if head.event_shape:
        index = tuple(int(k) for k in torch.unravel_index(torch.tensor(i), head.event_shape))
        where = f" (element {index[0] if len(index) == 1 else index})"
    else:
        where = ""
    found = (
        f"a mean of {s:.3g}"
        if head._scale_only
        else f"a mean of {c:.3g} and a standard deviation of {s:.3g}"
    )
    expected = "about 1" if head._scale_only else "about 0 and 1"
    if s < lo:
        effect = (
            f"so the scale floor min_positive={head.min_positive:g}, in standardised units, "
            "is coarser than the targets"
        )
    else:
        effect = "so the network must output large values and training is slow"
    fix = "target_scale" if head._scale_only else "target_loc and target_scale"
    return (
        f"{label}: the targets of {head._call_repr()}{where} have {found} in standardised "
        f"units, expected {expected}, with {stats}, {effect}. Call "
        f"head.estimate_target_stats_(y_train) before training, or pass {fix} to the "
        f"constructor. {label}(validate=False) skips this check"
    )


class _HeadLoss(nn.Module):
    """The masks, weights, reductions and checks that the losses of a head share (SPEC §10).

    A subclass names itself in ``_label``, rejects the heads it does not train in
    ``_check_head`` and returns its per-element loss from ``_element_loss``.
    """

    head: DistributionHead
    _label: ClassVar[str]

    def __init__(
        self,
        head: DistributionHead,
        reduction: Literal["mean", "sum", "none"] = "mean",
        validate: bool = True,
    ) -> None:
        super().__init__()
        label = self._label
        if not isinstance(head, DistributionHead):
            raise TypeError(
                f"{label} takes the head object, e.g. {label}(head), got {type(head).__name__}"
            )
        if head._loss_error is not None:
            raise TypeError(f"{type(head).__name__} {head._loss_error}")
        if reduction not in _REDUCTIONS:
            raise ValueError(f"reduction must be one of {_REDUCTIONS}, got {reduction!r}")
        self._check_head(head)
        object.__setattr__(self, "head", head)
        self.reduction = reduction
        self.validate = bool(validate)
        self._scale_checked = False

    def _check_head(self, head: DistributionHead) -> None:
        """Raise for a head that this loss does not train."""

    def _element_loss(self, params: Params, y: Tensor) -> Tensor:
        """Return the loss per element (per vector for a joint head)."""
        raise NotImplementedError

    def _reduce(
        self,
        params: Params,
        y: Tensor,
        weight: Tensor | None,
        mask: Tensor | None,
    ) -> Tensor:
        """Check the inputs, mask, weight and reduce the per-element loss."""
        head, label = self.head, self._label
        _, batch = head._check_params(params)
        full = batch + head.event_shape
        e = len(head.event_shape)
        if tuple(y.shape) != full:
            head._check_y(y, batch, y.dtype, label)
        observed = (
            torch.ones(full, dtype=torch.bool, device=y.device)
            if mask is None
            else _expand_per_element(mask, full, e, "mask").to(y.device)
        )
        if self.validate:
            bad = observed & ~head._in_support_given(params, y, observed)
            if bool(bad.any()):
                where = [tuple(int(i) for i in idx) for idx in bad.nonzero()[:5].tolist()]
                raise ValueError(
                    f"{label} found observed targets outside the support of "
                    f"{head._call_repr()} at positions {where}"
                    f"{' (first 5)' if int(bad.sum()) > 5 else ''}; fix y, or set those "
                    "entries to False in mask"
                )
            if not self._scale_checked and not torch.compiler.is_compiling():
                # One eager check on the first call (SPEC §8, §10): it costs one sync.
                self._scale_checked = True
                message = _target_scale_message(head, y, observed, label)
                if message is not None:
                    warnings.warn(message, UserWarning, stacklevel=_user_stacklevel())
                for message in head._loss_warnings(params, y, observed):
                    warnings.warn(message, UserWarning, stacklevel=_user_stacklevel())
        safe = head.safe_value(params).to(y.dtype)
        y_safe = torch.where(observed, y, safe)
        joint = head.joint_ndims
        if joint:
            # Joint heads: one term per vector. With a mask the head returns the exact
            # marginal of the observed elements (AnyOrderCategorical: the chain over them,
            # SPEC §10.6); weights must be constant within a vector.
            per_element_mask = mask is not None and not bool(observed.all())
            if per_element_mask:
                term = -head._log_prob_observed(params, y_safe, observed)
            else:
                term = self._element_loss(params, y_safe)
            any_observed = observed
            for _ in range(joint):
                any_observed = any_observed.any(-1)
            if weight is not None:
                w = _expand_per_element(weight, full, e, "weight")
                w_vec = w[(...,) + (0,) * joint]
                if not bool((w == w_vec[(...,) + (None,) * joint]).all()):
                    raise ValueError(
                        f"{head._call_repr()} is a joint head, so weight must be constant within "
                        "a vector: pass one weight per sample or per vector"
                    )
                term = term * w_vec.to(term.dtype)
            term = torch.where(any_observed, term, torch.zeros_like(term))
            rest = e - joint
        else:
            term = self._element_loss(params, y_safe)
            if weight is not None:
                w = _expand_per_element(weight, full, e, "weight").to(term.dtype)
                term = term * w
            term = torch.where(observed, term, torch.zeros_like(term))
            rest = e
        per_sample = term.sum(tuple(range(term.ndim - rest, term.ndim))) if rest else term
        if self.reduction == "none":
            return per_sample
        total = per_sample.sum()
        if self.reduction == "sum":
            return total
        n = per_sample.numel()
        if n == 0:
            raise ValueError(f"{label} got an empty batch {_shape_str(batch)}")
        return total / n

    def extra_repr(self) -> str:
        """Return the head, reduction and validation flag shown by ``repr``."""
        return (
            f"head={self.head._call_repr()}, reduction={self.reduction!r}, validate={self.validate}"
        )


class NLLLoss(_HeadLoss):
    r"""Negative log likelihood of a distribution head, with masks and weights.

    Computes the head's per-element training loss (``head.train_nll``, which is
    ``-log_prob`` unless the head documents an override), removes masked elements, sums
    over event dims, applies weights and reduces over the batch. Targets and distribution
    parameters are in original units; the head standardises internally.

    Read more in the :ref:`User Guide <training>`.

    Parameters
    ----------
    head : DistributionHead
        The head whose distribution parameters the loss receives. Stored, not registered as
        a submodule, so the loss has no state and ``loss_fn.to(...)`` does not touch it.
    reduction : {"mean", "sum", "none"}, default="mean"
        ``"mean"`` divides the weighted sum by the number of samples, even with ``weight``
        (unlike torch's weighted mean). ``"sum"`` returns the total and ``"none"`` the loss
        per sample.
    validate : bool, default=True
        Check eagerly that observed targets lie in the head's support and raise
        otherwise, and, on the first call only, that they are of order one in
        standardised units. Both checks sync the device. Pass ``False`` under
        ``torch.compile``.

    Attributes
    ----------
    head : DistributionHead
        The head.

    Raises
    ------
    TypeError
        If ``head`` is not a :class:`~kleros.layers.DistributionHead`, is also a
        :class:`~kleros.layers.BayesianModule` (a last-layer head), which trains with
        :class:`ELBOLoss`, is a head that maximum likelihood does not train
        (:class:`~kleros.layers.IndependentSplineQuantile`), which trains with
        :class:`CRPSLoss`, or is an :class:`~kleros.layers.EnsembleAverageDistribution`,
        whose members train on their own loss.
    ValueError
        If ``reduction`` is unknown.

    See Also
    --------
    kleros.layers.DistributionHead.nll : The unmasked, unweighted NLL per sample.
    CRPSLoss : The loss for heads trained with the CRPS.

    Notes
    -----
    The checks of ``validate=True`` are the one place where training code reads tensor
    values on the host (SPEC §8). The support check runs on every call. The scale check
    runs once per loss, on its first call: it standardises the observed targets of that
    batch with the head's statistics, after the head's own target transform, and warns
    when an element has a spread outside :math:`[10^{-3}, 10^{3}]` (the standard
    deviation for affine heads, from 8 or more values; the mean for scale-only heads) or
    an affine head's mean exceeds :math:`10^{3}` in absolute value. Large values make
    training slow; tiny ones fall below the scale floor ``min_positive``. Zero spreads
    and heads without statistics are not judged. The check uses the head's buffers: the
    loss never sees :term:`per-row statistics` passed to the head's ``forward``.

    Masked targets may be NaN: they are replaced by ``head.safe_value(params)`` before the
    loss, and their terms are removed with ``torch.where``, never by multiplying (because
    ``NaN * 0 = NaN``). With :math:`m` the mask, :math:`w` the weight and :math:`N` the
    number of samples, ``reduction="mean"`` gives

    .. math::

        L = \frac{1}{N} \sum_{n} \sum_{e} m_{ne} \, w_{ne} \, \ell_{ne}

    where :math:`\ell` is the per-element training loss.

    Examples
    --------
    >>> import torch
    >>> import kleros
    >>> head = kleros.layers.IndependentNormal(event_shape=2)
    >>> loss_fn = kleros.losses.NLLLoss(head)
    >>> params = head(torch.zeros(4, head.input_size))
    >>> y = torch.tensor([[0.0, float("nan")]] * 4)
    >>> mask = ~torch.isnan(y)
    >>> loss_fn(params, y, mask=mask)
    tensor(0.5524)
    """

    _label = "NLLLoss"
    # Last-layer heads are Bayesian modules: only ELBOLoss, which adds their KL, takes them.
    _allows_bayesian_head: ClassVar[bool] = False

    def _check_head(self, head: DistributionHead) -> None:
        if isinstance(head, BayesianModule) and not self._allows_bayesian_head:
            raise TypeError(
                f"{type(head).__name__} is a Bayesian module: train it with "
                "kleros.losses.ELBOLoss(head, model, num_train=N); without the KL divergence "
                "its posterior covariance collapses to 0"
            )
        if head._nll_error is not None:
            raise TypeError(f"{type(head).__name__} {head._nll_error}")

    def _element_loss(self, params: Params, y: Tensor) -> Tensor:
        return self.head.train_nll(params, y)

    def forward(
        self,
        params: Params,
        y: Tensor,
        weight: Tensor | None = None,
        mask: Tensor | None = None,
    ) -> Tensor:
        """Compute the loss.

        Masked targets are replaced by an in-support value before the head sees them, so
        NaNs at masked positions never reach the loss or its gradients.

        Parameters
        ----------
        params : dict of str to Tensor
            Distribution parameters returned by the head.
        y : Tensor of shape (*batch_shape, *event_shape)
            Targets in original units. Masked entries may be NaN.
        weight : Tensor of shape batch_shape or (*batch_shape, *event_shape), default=None
            Per-sample or per-element weights. ``None`` means 1.
        mask : Tensor of shape batch_shape or (*batch_shape, *event_shape), dtype=bool, \
default=None
            ``True`` marks observed targets. ``None`` means all observed.

        Returns
        -------
        Tensor
            A scalar for ``"mean"`` and ``"sum"``, shape ``batch_shape`` for ``"none"``.

        Raises
        ------
        TypeError
            If ``params`` is not the dict returned by the head, or ``mask`` is not bool.
        ValueError
            If a shape does not match, or (with ``validate=True``) an observed target is
            out of support.

        Warns
        -----
        UserWarning
            With ``validate=True``, on the first call only, if the observed targets are
            far from order one in standardised units, which usually means that
            :meth:`~kleros.layers.DistributionHead.estimate_target_stats_` was not
            called.

        See Also
        --------
        kleros.layers.DistributionHead.train_nll : The per-element loss.

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> head = kleros.layers.IndependentNormal()
        >>> loss_fn = kleros.losses.NLLLoss(head, reduction="none")
        >>> loss_fn(head(torch.zeros(3, 2)), torch.zeros(3)).shape
        torch.Size([3])
        """
        return self._reduce(params, y, weight, mask)


class CRPSLoss(_HeadLoss):
    r"""Continuous ranked probability score of a distribution head, with masks and weights.

    Computes the head's per-element score (``head.crps``), divides it by the head's
    ``target_scale``, removes masked elements, sums over event dims, applies weights and
    reduces over the batch, exactly as :class:`NLLLoss` does for the likelihood. It is the
    only loss of :class:`~kleros.layers.IndependentSplineQuantile`, whose density maximum
    likelihood cannot fit, and an alternative to the likelihood for the other heads with a
    closed-form score: one distant target moves the fit less.

    Read more in the :ref:`User Guide <training-crps>`.

    .. versionchanged:: 0.9.0
        Trains eleven more heads; before, :class:`~kleros.layers.IndependentSplineQuantile`
        only.

    .. versionchanged:: 0.19.0
        Trains eighteen more heads: counts and ordered classes with the ranked probability
        score, bounded, skewed and zero-mass heads, two more mixtures, and
        :class:`~kleros.layers.IndependentVonMises` with the circular score.

    Parameters
    ----------
    head : DistributionHead
        A head with a closed-form score (``head.has_crps``). Stored, not registered as a
        submodule, so the loss has no state and ``loss_fn.to(...)`` does not touch it.
    reduction : {"mean", "sum", "none"}, default="mean"
        ``"mean"`` divides the weighted sum by the number of samples, even with ``weight``
        (unlike torch's weighted mean). ``"sum"`` returns the total and ``"none"`` the loss
        per sample.
    validate : bool, default=True
        Check eagerly that observed targets are finite and inside the support of the head,
        and raise otherwise, and, on the first call only, that they are of order one in
        standardised units. Both checks sync the device. Pass ``False`` under
        ``torch.compile``.

    Attributes
    ----------
    head : DistributionHead
        The head.

    Raises
    ------
    TypeError
        If ``head`` is not a :class:`~kleros.layers.DistributionHead`, or is an
        :class:`~kleros.layers.EnsembleAverageDistribution`, whose members train on their
        own loss.
    NotImplementedError
        If the head has no closed-form score (``head.has_crps`` is ``False``).
    ValueError
        If ``reduction`` is unknown; at the first call, if the head's score does not exist
        for its fixed ``df`` (:class:`~kleros.layers.IndependentStudentT` with
        ``df <= 1/2``, :class:`~kleros.layers.IndependentSkewStudentT` with ``df <= 1``).

    See Also
    --------
    NLLLoss : The likelihood: every head has it, and it weighs the tails more.
    kleros.layers.DistributionHead.crps : The score per element, in original units.

    Notes
    -----
    The score has the units of the target, unlike the likelihood. A sum over elements in
    original units would be dominated by the element with the largest unit, so the loss
    is in standardised units: with :math:`s_e` the head's ``target_scale``, :math:`m` the
    mask, :math:`w` the weight and :math:`N` the number of samples, ``reduction="mean"``
    gives

    .. math::

        L = \frac{1}{N} \sum_{n} \sum_{e} m_{ne} \, w_{ne} \,
            \frac{\mathrm{CRPS}(F_{ne}, y_{ne})}{s_e}

    The loss sees the head's buffers only, never :term:`per-row statistics` passed to the
    head's ``forward``: with those, pass ``weight = 1 / target_scale`` of each row. For
    the score in original units call ``head.crps``. The statistics of
    :class:`~kleros.layers.IndependentLogNormal`,
    :class:`~kleros.layers.IndependentMixtureLogNormal` and
    :class:`~kleros.layers.IndependentHurdleLogNormal` describe ``log y``, so their unit
    of ``y`` is ``exp(target_loc) * target_scale``.

    The score is a proper scoring rule [1]_, as the likelihood is: the expectation of
    either is smallest at the true distribution, so both recover it when the head's
    family contains it. They differ when it does not, and in what one target can do. The
    gradient of the score in ``y`` is bounded by 1, while that of the likelihood grows
    with the distance of ``y``, so a few distant targets widen a fit by the likelihood
    much more. In return the likelihood weighs the tails more and fits extreme quantiles
    slightly better on clean data. The :ref:`User Guide <training-crps>` gives the
    measured differences. Masked targets may be NaN, as in :class:`NLLLoss`.

    References
    ----------
    .. [1] T. Gneiting and A. E. Raftery, "Strictly proper scoring rules, prediction, and
       estimation", Journal of the American Statistical Association 102(477), 359-378,
       2007. :doi:`10.1198/016214506000001437`

    Examples
    --------
    >>> import torch
    >>> import kleros
    >>> head = kleros.layers.IndependentSplineQuantile(event_shape=2, num_knots=5)
    >>> loss_fn = kleros.losses.CRPSLoss(head)
    >>> params = head(torch.zeros(4, head.input_size))
    >>> y = torch.tensor([[0.0, float("nan")]] * 4)
    >>> mask = ~torch.isnan(y)
    >>> loss_fn(params, y, mask=mask)
    tensor(0.3530)
    """

    _label = "CRPSLoss"

    def _check_head(self, head: DistributionHead) -> None:
        if not head.has_crps:
            other = (
                "kleros.losses.ELBOLoss(head, model, num_train=N)"
                if isinstance(head, BayesianModule)
                else "kleros.losses.NLLLoss(head)"
            )
            raise NotImplementedError(
                f"CRPSLoss needs a head with a closed-form CRPS (head.has_crps), and "
                f"{type(head).__name__} has none; train it with {other}"
            )

    def _element_loss(self, params: Params, y: Tensor) -> Tensor:
        term = self.head.crps(params, y)
        unit = self.head._crps_unit(term.dtype, term.device)
        return term if unit is None else term / unit

    def forward(
        self,
        params: Params,
        y: Tensor,
        weight: Tensor | None = None,
        mask: Tensor | None = None,
    ) -> Tensor:
        """Compute the loss.

        Masked targets are replaced by an in-support value before the head sees them, so
        NaNs at masked positions never reach the loss or its gradients.

        Parameters
        ----------
        params : dict of str to Tensor
            Distribution parameters returned by the head.
        y : Tensor of shape (*batch_shape, *event_shape)
            Targets in original units. Masked entries may be NaN.
        weight : Tensor of shape batch_shape or (*batch_shape, *event_shape), default=None
            Per-sample or per-element weights. ``None`` means 1.
        mask : Tensor of shape batch_shape or (*batch_shape, *event_shape), dtype=bool, \
default=None
            ``True`` marks observed targets. ``None`` means all observed.

        Returns
        -------
        Tensor
            A scalar for ``"mean"`` and ``"sum"``, shape ``batch_shape`` for ``"none"``,
            in standardised units.

        Raises
        ------
        TypeError
            If ``params`` is not the dict returned by the head, or ``mask`` is not bool.
        ValueError
            If a shape does not match, or (with ``validate=True``) an observed target is
            not finite or outside the support of the head. The score of a target outside
            the support is finite, but such a target usually is an error in the data.

        Warns
        -----
        UserWarning
            With ``validate=True``, on the first call only, if the observed targets are
            far from order one in standardised units, which usually means that
            :meth:`~kleros.layers.DistributionHead.estimate_target_stats_` was not
            called.

        See Also
        --------
        kleros.layers.DistributionHead.crps : The per-element score.

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> head = kleros.layers.IndependentSplineQuantile()
        >>> loss_fn = kleros.losses.CRPSLoss(head, reduction="none")
        >>> loss_fn(head(torch.zeros(3, head.input_size)), torch.zeros(3)).shape
        torch.Size([3])
        """
        return self._reduce(params, y, weight, mask)


class ELBOLoss(nn.Module):
    r"""Negative evidence lower bound of a model with Bayesian modules.

    The negative log likelihood of :class:`NLLLoss` plus the KL divergence of every weight
    posterior in ``model`` to its prior, divided by the number of training samples, so
    that one epoch of mini-batches adds up to the negative ELBO of the whole training set.
    Minimising it trains the weight posteriors of the Bayesian modules (variational Bayes
    by backpropagation).

    Read more in the :ref:`User Guide <bayesian>`.

    Parameters
    ----------
    head : DistributionHead
        The head whose distribution parameters the loss receives. Stored, not registered.
    model : nn.Module
        The model whose Bayesian modules' :meth:`~kleros.layers.BayesianModule.kl` is
        added. Stored, not registered, so the loss has no state.
    num_train : int
        Number of samples in the training set :math:`N`, which scales the KL term.
    kl_weight : float, default=1.0
        Factor :math:`\beta` of the KL term; values below 1 during the first epochs (KL
        warm-up) let the network fit the data before the prior pulls the posterior in.
    validate : bool, default=True
        As in :class:`NLLLoss`.

    Attributes
    ----------
    head : DistributionHead
        The head.
    model : nn.Module
        The model.

    Raises
    ------
    TypeError
        If ``head`` is not a :class:`~kleros.layers.DistributionHead`, is a head that
        maximum likelihood does not train
        (:class:`~kleros.layers.IndependentSplineQuantile`), is an
        :class:`~kleros.layers.EnsembleAverageDistribution`, whose members train on their
        own loss, or ``model`` is not an :class:`torch.nn.Module`.
    ValueError
        If ``num_train`` is not a positive int, ``kl_weight`` is not a finite number
        ``>= 0`` (a bool is not one),
        ``model`` has no Bayesian module, or ``head`` was built for another ``num_train`` or
        ``kl_weight`` (:class:`~kleros.layers.VariationalRegressionStudentT`).

    See Also
    --------
    NLLLoss : The loss for models without Bayesian modules.
    kleros.infer.kl_divergence : The KL term alone.

    Notes
    -----
    With the per-sample mean NLL of :class:`NLLLoss`,

    .. math::

        L = \frac{1}{B} \sum_{n \in \text{batch}} -\log p(y_n \mid x_n, w)
            + \beta \, \frac{\mathrm{KL}(q(w) \,\|\, p(w))}{N},

    an unbiased estimate of the negative ELBO divided by :math:`N`, with :math:`w` drawn
    from the posterior by the Bayesian modules in training mode.

    Examples
    --------
    >>> import torch
    >>> import torch.nn as nn
    >>> import kleros
    >>> head = kleros.layers.IndependentNormal(event_shape=1)
    >>> model = nn.Sequential(kleros.layers.BayesianLinear(in_features=3, out_features=2), head)
    >>> loss_fn = kleros.losses.ELBOLoss(head, model, num_train=1000)
    >>> loss = loss_fn(model(torch.randn(8, 3)), torch.randn(8, 1))
    >>> loss.shape
    torch.Size([])
    """

    head: DistributionHead
    model: nn.Module
    _nll: NLLLoss

    def __init__(
        self,
        head: DistributionHead,
        model: nn.Module,
        *,
        num_train: int,
        kl_weight: float = 1.0,
        validate: bool = True,
    ) -> None:
        super().__init__()
        if not isinstance(head, DistributionHead):
            raise TypeError(
                f"ELBOLoss takes the head object, e.g. ELBOLoss(head, model, num_train=N), got "
                f"{type(head).__name__}"
            )
        if head._loss_error is not None:
            raise TypeError(f"{type(head).__name__} {head._loss_error}")
        if isinstance(num_train, bool) or not isinstance(num_train, int) or num_train < 1:
            raise ValueError(f"ELBOLoss needs an int num_train >= 1, got {num_train!r}")
        if (
            isinstance(kl_weight, bool)
            or not isinstance(kl_weight, int | float)
            or not math.isfinite(kl_weight)
            or kl_weight < 0
        ):
            raise ValueError(f"ELBOLoss needs a finite kl_weight >= 0, got {kl_weight!r}")
        if not _bayesian_modules(model):
            raise ValueError(
                f"ELBOLoss found no Bayesian module in {type(model).__name__}; use "
                "kleros.losses.NLLLoss for a model without one"
            )
        object.__setattr__(self, "head", head)
        object.__setattr__(self, "model", model)
        head._check_elbo(num_train, float(kl_weight))
        object.__setattr__(self, "_nll", _ELBOTerm(head, "mean", validate))
        self.num_train = num_train
        self.kl_weight = float(kl_weight)

    def forward(
        self,
        params: Params,
        y: Tensor,
        weight: Tensor | None = None,
        mask: Tensor | None = None,
    ) -> Tensor:
        """Compute the loss.

        The mean negative log likelihood of :class:`NLLLoss` over the batch, plus
        ``kl_weight * kl_divergence(model) / num_train``.

        Parameters
        ----------
        params : dict of str to Tensor
            Distribution parameters returned by the head.
        y : Tensor of shape (*batch_shape, *event_shape)
            Targets in original units. Masked entries may be NaN.
        weight, mask : Tensor, default=None
            As in :meth:`NLLLoss.forward`.

        Returns
        -------
        Tensor
            A scalar.

        Raises
        ------
        TypeError, ValueError
            As :meth:`NLLLoss.forward`.

        See Also
        --------
        NLLLoss.forward : The likelihood term.

        Examples
        --------
        >>> import torch
        >>> import torch.nn as nn
        >>> import kleros
        >>> head = kleros.layers.IndependentNormal()
        >>> model = nn.Sequential(kleros.layers.BayesianLinear(in_features=2, out_features=2), head)
        >>> loss_fn = kleros.losses.ELBOLoss(head, model, num_train=100, kl_weight=0.1)
        >>> loss_fn(model(torch.randn(4, 2)), torch.zeros(4)).shape
        torch.Size([])
        """
        nll: Tensor = self._nll(params, y, weight=weight, mask=mask)
        kl = kl_divergence(self.model).to(nll.device)
        return nll + (self.kl_weight / self.num_train) * kl.to(nll.dtype)

    def extra_repr(self) -> str:
        """Return the head, the training set size and the KL weight shown by ``repr``."""
        return (
            f"head={self.head._call_repr()}, num_train={self.num_train}, kl_weight={self.kl_weight}"
        )


class _ELBOTerm(NLLLoss):
    """The likelihood term of :class:`ELBOLoss`, which also takes Bayesian heads."""

    _label = "ELBOLoss"  # its errors name the loss that the user built

    _allows_bayesian_head: ClassVar[bool] = True
