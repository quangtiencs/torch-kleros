"""Training losses."""

import os
import sys
import warnings
from typing import Literal

import torch
from torch import Tensor, nn

from kleros._typing import Params
from kleros.layers.heads._base import DistributionHead, _expand_per_element, _shape_str

__all__ = ["NLLLoss"]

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


def _target_scale_message(head: DistributionHead, y: Tensor, observed: Tensor) -> str | None:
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
        f"NLLLoss: the targets of {head._call_repr()}{where} have {found} in standardised "
        f"units, expected {expected}, with {stats}, {effect}. Call "
        f"head.estimate_target_stats_(y_train) before training, or pass {fix} to the "
        "constructor. NLLLoss(validate=False) skips this check"
    )


class NLLLoss(nn.Module):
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
        If ``head`` is not a :class:`~kleros.layers.DistributionHead`.
    ValueError
        If ``reduction`` is unknown.

    See Also
    --------
    kleros.layers.DistributionHead.nll : The unmasked, unweighted NLL per sample.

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

    head: DistributionHead

    def __init__(
        self,
        head: DistributionHead,
        reduction: Literal["mean", "sum", "none"] = "mean",
        validate: bool = True,
    ) -> None:
        super().__init__()
        if not isinstance(head, DistributionHead):
            raise TypeError(
                f"NLLLoss takes the head object, e.g. NLLLoss(head), got {type(head).__name__}"
            )
        if reduction not in _REDUCTIONS:
            raise ValueError(f"reduction must be one of {_REDUCTIONS}, got {reduction!r}")
        object.__setattr__(self, "head", head)
        self.reduction = reduction
        self.validate = bool(validate)
        self._scale_checked = False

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
        head = self.head
        _, batch = head._check_params(params)
        full = batch + head.event_shape
        e = len(head.event_shape)
        if tuple(y.shape) != full:
            head._check_y(y, batch, y.dtype, "NLLLoss")
        observed = (
            torch.ones(full, dtype=torch.bool, device=y.device)
            if mask is None
            else _expand_per_element(mask, full, e, "mask").to(y.device)
        )
        if self.validate:
            bad = observed & ~head._in_support_observed(y, observed)
            if bool(bad.any()):
                where = [tuple(int(i) for i in idx) for idx in bad.nonzero()[:5].tolist()]
                raise ValueError(
                    f"NLLLoss found observed targets outside the support of "
                    f"{head._call_repr()} at positions {where}"
                    f"{' (first 5)' if int(bad.sum()) > 5 else ''}; fix y, or set those "
                    "entries to False in mask"
                )
            if not self._scale_checked and not torch.compiler.is_compiling():
                # One eager check on the first call (SPEC §8, §10): it costs one sync.
                self._scale_checked = True
                message = _target_scale_message(head, y, observed)
                if message is not None:
                    warnings.warn(message, UserWarning, stacklevel=_user_stacklevel())
        safe = head.safe_value(params).to(y.dtype)
        y_safe = torch.where(observed, y, safe)
        joint = head.joint_ndims
        if joint:
            # Joint heads: one term per vector. With a mask the head returns the exact
            # marginal of the observed elements; weights must be constant within a vector.
            per_element_mask = mask is not None and not bool(observed.all())
            if per_element_mask:
                term = -head._log_prob_observed(params, y_safe, observed)
            else:
                term = head.train_nll(params, y_safe)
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
            term = head.train_nll(params, y_safe)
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
            raise ValueError(f"NLLLoss got an empty batch {_shape_str(batch)}")
        return total / n

    def extra_repr(self) -> str:
        """Return the head, reduction and validation flag shown by ``repr``."""
        return (
            f"head={self.head._call_repr()}, reduction={self.reduction!r}, validate={self.validate}"
        )
