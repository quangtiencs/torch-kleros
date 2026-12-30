"""Base class of distribution heads: layout, standardisation, validation and sampling."""

import copy
import functools
import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar, Self, TypeVar, cast

import torch
from torch import Tensor, nn

from kleros import _math, constraints
from kleros._typing import Noise, Params
from kleros.layers.ensemble.linear import LinearEnsemble
from kleros.layers.heads import _calibration
from kleros.layers.matryoshka.linear import MatryoshkaLinear

__all__ = ["BoundDistribution", "DistributionHead", "ParamSpec"]

_ROLES = ("location", "scale")
# Calibration buffers of design 0034 and their identity values. A state_dict saved before a
# buffer existed loads with the identity (``_identity_calibration``).
_CALIBRATION_IDENTITY = {"calibration_scale": 1.0, "logit_scale": 1.0, "logit_bias": 0.0}
# The buffers that fit_calibration_ writes (designs 0029, 0034).
_CALIBRATION_BUFFERS = frozenset({"temperature", *_CALIBRATION_IDENTITY})
_SOURCES = ("raw", "known", "head")
_FuncT = TypeVar("_FuncT", bound=Callable[..., Any])


@dataclass(frozen=True, repr=False)
class ParamSpec:
    """Declaration of one distribution parameter of a head.

    A head declares its distribution parameters in :meth:`DistributionHead.param_specs`.
    From these declarations the base class derives the input size, the raw layout,
    standardisation and the slices that ``init_bias_`` sets.

    Parameters
    ----------
    shape : tuple of int
        Shape of the constrained distribution parameter, without batch dims. Distribution
        parameters with a role start with the head's ``event_shape``.
    constraint : {"real", "positive", "positive_exp", "unit_interval", "logits_softmax", \
"logits_sigmoid"}
        Name of the constraint in :mod:`kleros.constraints` that maps raw outputs to values.
    role : {None, "location", "scale"}, default=None
        How standardisation transforms the value: ``"location"`` becomes
        ``target_loc + target_scale * v``, ``"scale"`` becomes ``target_scale * v`` and
        ``None`` (unitless) stays unchanged.
    source : {"raw", "known", "head"}, default="raw"
        Where the value comes from: the raw outputs, through ``constraint``; a **known**
        value passed to ``forward`` by name or given to the constructor (the number of
        trials of a binomial head); or the **head** itself, which owns it as a weight (the
        cutpoints of an ordinal head). Only ``"raw"`` distribution parameters take raw
        values, a role, or ``init_bias_``.

    Raises
    ------
    ValueError
        If the shape has non-positive sizes, the constraint, role or source is unknown, or a
        distribution parameter that is not from raw has a role.

    See Also
    --------
    DistributionHead : The base class that consumes the declarations.

    Examples
    --------
    >>> import kleros
    >>> kleros.layers.ParamSpec((3,), "positive", role="scale")
    ParamSpec(shape=(3,), constraint='positive', role='scale')
    """

    shape: tuple[int, ...]
    constraint: str
    role: str | None = None
    source: str = "raw"

    def __post_init__(self) -> None:
        """Validate the declaration."""
        if not all(isinstance(s, int) and s >= 1 for s in self.shape):
            raise ValueError(f"ParamSpec.shape must hold positive ints, got {self.shape!r}")
        constraints.get(self.constraint)
        if self.role is not None and self.role not in _ROLES:
            raise ValueError(
                f"ParamSpec.role must be None, 'location' or 'scale', got {self.role!r}"
            )
        if self.source not in _SOURCES:
            raise ValueError(
                f"ParamSpec.source must be 'raw', 'known' or 'head', got {self.source!r}"
            )
        if self.source != "raw" and self.role is not None:
            raise ValueError(
                f"ParamSpec with source={self.source!r} takes no role, got {self.role!r}; only "
                "distribution parameters from raw are standardised"
            )

    def __repr__(self) -> str:
        """Return the declaration; ``source`` only when it is not ``"raw"``."""
        source = "" if self.source == "raw" else f", source={self.source!r}"
        return (
            f"ParamSpec(shape={self.shape!r}, constraint={self.constraint!r}, "
            f"role={self.role!r}{source})"
        )


def _as_event_shape(event_shape: int | Sequence[int]) -> tuple[int, ...]:
    shape = (event_shape,) if isinstance(event_shape, int) else tuple(event_shape)
    if not all(isinstance(s, int) and not isinstance(s, bool) and s >= 1 for s in shape):
        raise ValueError(
            f"event_shape must be a positive int or a tuple of positive ints, got {event_shape!r}"
        )
    return shape


# The interquartile range of a standard normal, 2 * ndtri(0.75).
_IQR_PER_STD = 1.3489795003921634


_ObjT = TypeVar("_ObjT")


def _to_cpu(value: _ObjT) -> _ObjT:
    """Return a tensor on the CPU; anything else unchanged, for the checks to reject."""
    return cast(_ObjT, value.cpu()) if isinstance(value, Tensor) else value


def _shape_str(shape: Iterable[int]) -> str:
    return "[" + ", ".join(str(int(s)) for s in shape) + "]"


def _first_device(args: Iterable[object]) -> str:
    for a in args:
        if isinstance(a, Tensor):
            return a.device.type
        if isinstance(a, dict):
            for v in a.values():
                if isinstance(v, Tensor):
                    return v.device.type
    return "cpu"


def _identity_calibration(
    module: nn.Module, state_dict: dict[str, Tensor], prefix: str, *args: object
) -> None:
    """Fill the calibration buffers missing from a state_dict saved before design 0034."""
    for name, value in _CALIBRATION_IDENTITY.items():
        buffer = module._buffers.get(name)
        if buffer is not None and prefix + name not in state_dict:
            state_dict[prefix + name] = torch.full_like(buffer, value)


def _no_autocast(fn: _FuncT) -> _FuncT:
    """Run a head method with autocast disabled on the input's device, only if enabled there."""

    @functools.wraps(fn)
    def wrapper(self: object, *args: object, **kwargs: object) -> object:
        device = _first_device(args)
        if torch.is_autocast_enabled(device):
            with torch.autocast(device, enabled=False):
                return fn(self, *args, **kwargs)
        return fn(self, *args, **kwargs)

    return cast(_FuncT, wrapper)


def _observed_quantiles(
    y: Tensor, observed: Tensor, event_shape: tuple[int, ...], levels: Sequence[float]
) -> list[Tensor]:
    """Return quantiles per element of the observed values of ``y``, one per level.

    ``y`` is ``[N..., *event_shape]``; every element needs at least one observed value.
    Sorts each element's values (unobserved ones last, as ``inf``) and interpolates
    linearly between order statistics, as :func:`numpy.quantile` does, at any size.
    """
    flat = torch.where(observed, y, torch.inf).reshape((-1, *event_shape))
    n = observed.reshape((-1, *event_shape)).sum(0)
    ordered = flat.sort(0).values
    out = []
    for q in levels:
        pos = q * (n - 1).to(ordered.dtype)
        lo = pos.floor().long()
        hi = torch.minimum(lo + 1, n - 1)
        v_lo = ordered.gather(0, lo[None]).squeeze(0)
        v_hi = ordered.gather(0, hi[None]).squeeze(0)
        out.append(v_lo + (pos - lo.to(pos.dtype)) * (v_hi - v_lo))
    return out


class DistributionHead(nn.Module):
    """Base class of distribution heads.

    A head maps the raw output of a network to the distribution parameters of the
    conditional distribution ``p(y | x)``, in original units. Subclasses declare their
    distribution parameters in :meth:`param_specs`; everything else (input size, layout,
    standardisation, validation, initialisation, sampling and the bound distribution)
    comes from this class. Every method takes and returns original units.

    Users never constrain anything by hand: ``head(raw)`` maps any raw values to valid
    distribution parameters. Methods trust the dict they receive and do not re-check its
    values, so a hand-built dict must already be valid (for example ``scale > 0``).

    Read more in the :ref:`User Guide <heads>`.

    Parameters
    ----------
    event_shape : int or tuple of int, default=()
        Shape of one target. ``()`` means one scalar target per sample.
    target_loc, target_scale : float or Tensor of shape event_shape, default=None
        Standardisation statistics. ``None`` means 0 and 1. Only heads with a distribution
        parameter of role ``"location"`` or ``"scale"`` accept them; scale-only heads (a scale
        role but no location) accept only ``target_scale``. See :meth:`estimate_target_stats_`.
    min_positive : float, default=1e-6
        Floor of every positive distribution parameter, relative to ``target_scale`` for
        the role ``"scale"``.

    Attributes
    ----------
    event_shape : tuple of int
        Shape of one target.
    input_size : int
        Number of raw features the head expects.
    has_rsample : bool
        Whether :meth:`rsample` exists for this head.
    has_kl : bool
        Whether :meth:`kl_divergence` has a closed form for this head.
    has_crps : bool
        Whether :meth:`crps` has a closed form for this head.
    has_entropy : bool
        Whether :meth:`entropy` has a closed form for this head; it is then also the
        summary ``"entropy"``.
    has_cvar : bool
        Whether :meth:`expected_excess`, :meth:`upper_cvar` and :meth:`lower_cvar` have
        closed forms for this head. Where one is infinite (no mean), it raises
        ``ValueError`` instead.
    target_loc, target_scale : Tensor of shape event_shape
        Standardisation buffers, float32 by default. Only on heads with a role; scale-only
        heads have ``target_scale`` only.

    Raises
    ------
    TypeError
        If ``target_loc`` or ``target_scale`` is passed to a head without a role, or
        ``target_loc`` to a scale-only head.
    ValueError
        If ``event_shape``, ``min_positive`` or the statistics are invalid.

    See Also
    --------
    ParamSpec : The declaration of one distribution parameter.
    kleros.losses.NLLLoss : The training loss.
    kleros.serving.export_onnx : Export a model that ends in a head.

    Notes
    -----
    Subclasses set their own hyper-parameters (for example ``df``) before calling
    ``super().__init__``, because the base class reads :meth:`param_specs` while it
    initialises. They implement the private hooks ``_log_prob``, ``_cdf``, ``_mean``,
    ``_stddev``, ``_quantiles``, ``_draw_noise``, ``_transform_noise`` and ``_to_torch``.
    A head whose distribution has atoms (integer support, a point mass at a bound or at
    0) also implements ``_cdf_below``, ``P(Y < y)``; the default, ``_cdf``, is right
    only for a distribution without atoms, and a wrong one makes
    :func:`kleros.metrics.pit` non-uniform for a correct model.

    Examples
    --------
    >>> import torch
    >>> import kleros
    >>> head = kleros.layers.IndependentNormal(event_shape=2)
    >>> # raw is unconstrained; the head applies each constraint, e.g. scale > 0
    >>> params = head(torch.zeros(4, head.input_size))
    >>> sorted(params), params["loc"].shape
    (['loc', 'scale'], torch.Size([4, 2]))
    """

    # Whether rsample exists for this head (documented under Attributes).
    has_rsample: ClassVar[bool] = False
    # Whether kl_divergence has a closed form for this head.
    has_kl: ClassVar[bool] = False
    # Whether crps has a closed form for this head (design 0010).
    has_crps: ClassVar[bool] = False
    # Whether entropy has a closed form for this head (design 0027).
    has_entropy: ClassVar[bool] = False
    # Whether expected_excess, upper_cvar and lower_cvar have closed forms (design 0027).
    has_cvar: ClassVar[bool] = False
    # Why NLLLoss does not train this head and what does, or None when it does (§10).
    _nll_error: ClassVar[str | None] = None
    # Why no loss of kleros.losses trains this head and what does, or None (design 0018).
    _loss_error: ClassVar[str | None] = None
    # Why the tail risk has no meaning for this head and what to use, or None (§9.17).
    _tail_error: ClassVar[str | None] = None
    # Why the exporters do not serve this head's tail means, which it computes, and what
    # to use, or None (§9.16: the Johnson SU head, design 0045).
    _serve_tail_error: ClassVar[str | None] = None
    # Why this head has a cdf but no quantiles, base_noise or transform_noise, and what to
    # use, or None (§9.1: the Tweedie head, design 0031, D7).
    _quantile_error: ClassVar[str | None] = None
    # The statistic estimate_target_stats_ sets target_scale to on a scale-only head (§7.2).
    _scale_statistic: ClassVar[str] = "the mean of y"
    # Trailing event dims that form one random vector (joint heads: 1). log_prob, nll and
    # train_nll are per vector; cdf, mean, stddev and quantiles stay marginal (design D5).
    joint_ndims: ClassVar[int] = 0
    # Names of the parts of multi-part noise, or None for one noise tensor.
    _noise_names: ClassVar[tuple[str, ...] | None] = None

    target_loc: Tensor
    target_scale: Tensor
    calibration_scale: Tensor

    def __init__(
        self,
        *,
        event_shape: int | Sequence[int] = (),
        target_loc: float | Tensor | None = None,
        target_scale: float | Tensor | None = None,
        min_positive: float = 1e-6,
    ) -> None:
        super().__init__()
        self.event_shape: tuple[int, ...] = _as_event_shape(event_shape)
        min_positive = float(min_positive)
        if not (math.isfinite(min_positive) and min_positive > 0):
            raise ValueError(f"min_positive must be finite and > 0, got {min_positive!r}")
        self.min_positive = min_positive

        specs = self.param_specs()
        if type(specs) is not dict or not specs:
            raise TypeError(
                f"{type(self).__name__}.param_specs() must return a non-empty dict of ParamSpec"
            )
        layout: list[tuple[str, ParamSpec, int, int]] = []
        offset = 0
        for name, spec in specs.items():
            if not isinstance(spec, ParamSpec):
                raise TypeError(f"param_specs()[{name!r}] must be a ParamSpec, got {spec!r}")
            if spec.role is not None and spec.shape[: len(self.event_shape)] != self.event_shape:
                raise ValueError(
                    f"distribution parameter {name!r} has role {spec.role!r}, so its shape "
                    f"{spec.shape} must start with event_shape {self.event_shape}"
                )
            size = (
                constraints.get(spec.constraint).raw_size(spec.shape) if spec.source == "raw" else 0
            )
            layout.append((name, spec, offset, size))
            offset += size
        self._layout = layout
        self._input_size = offset
        roles = {spec.role for spec in specs.values()}
        self._has_buffers = bool(roles - {None})
        # Scale-only standardisation: a scale role but no location (positive supports, counts).
        self._scale_only = "scale" in roles and "location" not in roles

        if self._scale_only:
            if target_loc is not None:
                raise TypeError(
                    f"{type(self).__name__} is scale-only (it has no location role, because "
                    "shifting y would leave its support), so it takes target_scale but no "
                    "target_loc; remove target_loc"
                )
            self.register_buffer(
                "target_scale", self._stat_tensor(target_scale, "target_scale", 1.0)
            )
        elif self._has_buffers:
            self.register_buffer("target_loc", self._stat_tensor(target_loc, "target_loc", 0.0))
            self.register_buffer(
                "target_scale", self._stat_tensor(target_scale, "target_scale", 1.0)
            )
        elif target_loc is not None or target_scale is not None:
            raise TypeError(
                f"{type(self).__name__} has no distribution parameter with a location or scale "
                "role, so it takes no target_loc or target_scale; remove them"
            )
        # σ-scaling (design 0034): a factor of every scale role, on heads with a location.
        self._scale_calibrated = {"location", "scale"} <= roles
        if self._scale_calibrated:
            self.register_buffer(
                "calibration_scale", torch.ones(self.event_shape, dtype=torch.float32)
            )
        self.register_load_state_dict_pre_hook(_identity_calibration)  # type: ignore[no-untyped-call]

    # ------------------------------------------------------------------ declaration

    def param_specs(self) -> dict[str, ParamSpec]:
        """Declare the distribution parameters of the head.

        This is the single source of truth of a head (SPEC §5): the input size, the raw
        layout, standardisation and the ``init_bias_`` slices all derive from it. The raw
        last dim concatenates the distribution parameters in this order, each flattened
        row-major.

        Returns
        -------
        dict of str to ParamSpec
            One entry per distribution parameter, in raw-layout order.

        See Also
        --------
        ParamSpec : The declaration of one distribution parameter.

        Examples
        --------
        >>> import kleros
        >>> kleros.layers.IndependentNormal(event_shape=3).param_specs()["scale"]
        ParamSpec(shape=(3,), constraint='positive', role='scale')
        """
        raise NotImplementedError

    @property
    def input_size(self) -> int:
        """Number of raw features the head expects.

        Size the projection that feeds the head with it, as
        ``nn.Linear(n, head.input_size)`` or ``nn.LazyLinear(head.input_size)``.

        See Also
        --------
        params_size : The same number without an instance.

        Examples
        --------
        >>> import kleros
        >>> kleros.layers.IndependentNormal(event_shape=3).input_size
        6
        """
        return self._input_size

    @classmethod
    def params_size(cls, **kwargs: object) -> int:
        """Return the input size of a head built with ``kwargs``.

        It builds a throwaway instance, which is cheap because constructors only store
        hyper-parameters.

        Parameters
        ----------
        **kwargs
            The constructor arguments of the head.

        Returns
        -------
        int
            Equal to ``cls(**kwargs).input_size``.

        See Also
        --------
        input_size : The same number on an instance.

        Examples
        --------
        >>> import kleros
        >>> kleros.layers.IndependentNormal.params_size(event_shape=3)
        6
        """
        return int(cast(Any, cls)(**kwargs).input_size)

    def default_summaries(self) -> tuple[str, ...]:
        """Return the summaries that ``export_onnx`` serves by default.

        The defaults are listed per head in CATALOG.md; quantile levels are separate, see
        :meth:`default_quantiles`.

        Returns
        -------
        tuple of str
            Names among :meth:`supported_summaries`.

        See Also
        --------
        supported_summaries : All summaries the head can serve.
        default_quantiles : The quantile levels served by default.

        Examples
        --------
        >>> import kleros
        >>> kleros.layers.IndependentNormal().default_summaries()
        ('mean',)
        """
        return ("mean",)

    def default_quantiles(self) -> tuple[float, ...]:
        """Return the quantile levels that ``export_onnx`` serves by default.

        Each level becomes one output, named as in SPEC §14 (``0.5`` gives ``"p50"``).

        Returns
        -------
        tuple of float
            Levels in ``(0, 1)``.

        See Also
        --------
        default_summaries : The non-quantile summaries served by default.

        Examples
        --------
        >>> import kleros
        >>> kleros.layers.IndependentNormal().default_quantiles()
        (0.5, 0.9)
        """
        return (0.5, 0.9)

    def supported_summaries(self) -> tuple[str, ...]:
        """Return the non-quantile summaries this head can serve.

        A summary is missing when it does not exist for the distribution, for example the
        mean of a Student's t distribution with ``df <= 1``.

        Returns
        -------
        tuple of str
            Names of head methods that take ``p``: ``("mean", "stddev")`` for most heads,
            ``("probs", "mode")`` for categorical heads, followed by ``"entropy"`` for
            heads with ``has_entropy``.

        See Also
        --------
        default_summaries : The summaries served by default.

        Examples
        --------
        >>> import kleros
        >>> kleros.layers.IndependentNormal().supported_summaries()
        ('mean', 'stddev', 'entropy')
        """
        return ("mean", "stddev") + self._entropy_summary()

    def _entropy_summary(self) -> tuple[str, ...]:
        """Return ``("entropy",)`` for a head with ``has_entropy``, else ``()``.

        Every override of :meth:`supported_summaries` appends it, so that the summary
        and the flag agree (the contract test checks them).
        """
        return ("entropy",) if self.has_entropy else ()

    def _no_noise(self, name: str) -> None:
        """Raise ``NotImplementedError`` from ``name`` for a head without quantiles."""
        if self._quantile_error is not None:
            raise NotImplementedError(
                f"{type(self).__name__} has no {name}: {self._quantile_error}"
            )

    def _signature_kwargs(self) -> dict[str, object]:
        """Return the constructor arguments that identify the head in error messages."""
        e = self.event_shape
        return {"event_shape": e[0] if len(e) == 1 else e}

    def _constructor_kwargs(self) -> dict[str, object]:
        """Return the constructor arguments without the statistics, for export metadata."""
        kwargs = dict(self._signature_kwargs())
        kwargs["event_shape"] = list(self.event_shape)
        kwargs["min_positive"] = self.min_positive
        return kwargs

    def _call_repr(self) -> str:
        args = ", ".join(f"{k}={v!r}" for k, v in self._signature_kwargs().items())
        return f"{type(self).__name__}({args})"

    def extra_repr(self) -> str:
        """Return the hyper-parameters shown by ``repr``."""
        return ", ".join(f"{k}={v!r}" for k, v in self._signature_kwargs().items())

    # ------------------------------------------------------------------ standardisation

    def _stat_tensor(self, value: float | Tensor | None, name: str, default: float) -> Tensor:
        if value is None:
            return torch.full(self.event_shape, default, dtype=torch.float32)
        t = torch.as_tensor(value, dtype=torch.float64).detach().cpu()
        if t.shape != () and tuple(t.shape) != self.event_shape:
            raise ValueError(
                f"{name} must be a scalar or exactly event_shape {self.event_shape}, got shape "
                f"{tuple(t.shape)}"
            )
        if not bool(torch.isfinite(t).all()):
            raise ValueError(f"{name} must be finite, got {t.flatten()[:4].tolist()}")
        if name == "target_scale" and not bool((t > 0).all()):
            raise ValueError(f"target_scale must be > 0, got a minimum of {float(t.min()):g}")
        return t.expand(self.event_shape).to(torch.float32).clone()

    def _stats_mask(self, y: Tensor) -> Tensor:
        """Return the entries that ``estimate_target_stats_`` uses (hurdle heads: ``y > 0``)."""
        return torch.ones_like(y, dtype=torch.bool)

    def _target_transform(self, y: Tensor) -> Tensor:
        """Apply the head's own transform of ``y`` before standardisation (identity by default)."""
        return y

    @torch.no_grad()
    def estimate_target_stats_(
        self, y: Tensor, mask: Tensor | None = None, *, robust: bool = False
    ) -> Self:
        """Set ``target_loc`` and ``target_scale`` from training targets.

        Computes the population mean and standard deviation (``ddof=0``) of every target
        element, accumulated in float64, over all dims except the trailing event dims.
        Masked entries and NaNs are ignored. The head's own target transform (for example
        ``log y`` for the log-normal head) is applied first. Scale-only heads (a scale role
        but no location, for positive targets and counts) set ``target_scale`` to the mean of
        ``y`` instead and have no ``target_loc``; :class:`~kleros.layers.IndependentLevy`,
        whose mean does not exist, to the harmonic mean, its maximum-likelihood scale, and
        :class:`~kleros.layers.IndependentLogLogistic` and
        :class:`~kleros.layers.IndependentDagum`, whose mean may not exist, to the
        geometric mean, which always does.

        Read more in the :ref:`User Guide <standardisation>`.

        Parameters
        ----------
        y : Tensor of shape (*N, *event_shape)
            Training targets in original units.
        mask : Tensor of shape (*N,) or (*N, *event_shape), dtype=bool, default=None
            ``True`` marks observed entries. ``None`` means all observed.
        robust : bool, default=False
            Use the median and the interquartile range divided by 1.349 (the standard
            deviation of a normal sample) instead of the mean and standard deviation. A
            few extreme targets then cannot set the scale for the bulk of the data, as
            they do for heavy-tailed or very skewed targets. Affine heads only: scale-only
            heads divide by a scale and never shift ``y``, and their statistic (the mean,
            or the harmonic or geometric mean of the Lévy, log-logistic and Dagum heads) keeps
            their standardised scale at 1.

        Returns
        -------
        Self
            The head, so that calls chain.

        Raises
        ------
        TypeError
            If the head has no distribution parameter with a role, ``mask`` is not bool, or
            ``robust=True`` is passed to a scale-only head.
        ValueError
            If the shapes do not match, an observed value is out of support or infinite, or
            an element has fewer than 2 observed values or zero spread (with ``robust=True``,
            a zero interquartile range; scale-only heads: no observed value, or a mean that
            is not positive).

        See Also
        --------
        kleros.losses.NLLLoss : Trains in standardised units through the head.

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> y = torch.tensor([[1.0], [3.0]])
        >>> head = kleros.layers.IndependentNormal(event_shape=1)
        >>> head = head.estimate_target_stats_(y)
        >>> head.target_loc, head.target_scale
        (tensor([2.]), tensor([1.]))
        """
        name = type(self).__name__
        if not self._has_buffers:
            raise TypeError(f"{name} has no location or scale role, so it has no target stats")
        if robust and self._scale_only:
            raise TypeError(
                f"{name} is scale-only, so its target_scale is {self._scale_statistic}, "
                "which keeps the standardised scale at 1; robust=True applies to heads with a "
                "location role. Remove robust=True, or pass target_scale= to the constructor"
            )
        e = len(self.event_shape)
        if y.ndim <= e or tuple(y.shape[y.ndim - e :]) != self.event_shape:
            raise ValueError(
                f"{name}.estimate_target_stats_ expects y of shape [N..., *event_shape] with "
                f"event_shape {self.event_shape} and at least one sample dim, got "
                f"{_shape_str(y.shape)}"
            )
        y64 = y.detach().to(torch.float64)
        observed = ~torch.isnan(y64)
        if mask is not None:
            observed = observed & _expand_per_element(mask, tuple(y.shape), e, "mask")
        y64 = torch.where(observed, y64, torch.ones_like(y64))
        in_support = self._in_support_observed(y64, observed)
        if bool((observed & ~in_support).any()):
            raise ValueError(
                f"{name}.estimate_target_stats_ found observed values out of support; check y, or "
                "mask those entries"
            )
        n, mean, std = self._target_moments(y64, observed)
        if self._scale_only:
            # The mean, not the std: defined with zeros and for constant data (design Q2).
            if bool((n < 1).any()) or not bool((mean > 0).all()):
                raise ValueError(
                    f"{name}.estimate_target_stats_ sets target_scale to {self._scale_statistic}, "
                    f"which must be > 0 with at least one observed value per element; got a "
                    f"minimum of "
                    f"{float(mean.min()):g}. Pass target_scale= to the constructor instead"
                )
            self.target_scale.copy_(mean.to(self.target_scale.dtype))
            return self
        if bool((n < 2).any()):
            raise ValueError(
                f"{name}.estimate_target_stats_ needs at least 2 observed values per element, got "
                f"{int(n.min())}; pass target_loc= and target_scale= to the constructor instead"
            )
        if robust:
            mean, std = self._robust_moments(y64, observed)
        if bool((std == 0).any()):
            extra = ", or use robust=False" if robust else ""
            raise ValueError(
                f"{name}.estimate_target_stats_ found an element with zero spread; pass "
                f"target_scale= to the constructor instead{extra}"
            )
        self.target_loc.copy_(mean.to(self.target_loc.dtype))
        self.target_scale.copy_(std.to(self.target_scale.dtype))
        return self

    def _robust_moments(self, y64: Tensor, observed: Tensor) -> tuple[Tensor, Tensor]:
        """Return the median and ``IQR / 1.349`` per element of the transformed targets.

        Sorts each element's values (unobserved ones last, as ``inf``) and interpolates
        linearly between order statistics, as :func:`numpy.quantile` does, at any size.
        """
        observed = observed & self._stats_mask(y64)
        t = self._target_transform(torch.where(observed, y64, torch.ones_like(y64)))
        q = _observed_quantiles(t, observed, self.event_shape, (0.25, 0.5, 0.75))
        return q[1], (q[2] - q[0]) / _IQR_PER_STD

    def _target_moments(self, y64: Tensor, observed: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Return the count, mean and std per element of the transformed targets.

        ``y64`` is float64 and in support where ``observed``. The statistics use the
        head's stats mask and target transform, as :meth:`estimate_target_stats_` does.
        """
        observed = observed & self._stats_mask(y64)
        t = self._target_transform(torch.where(observed, y64, torch.ones_like(y64)))
        dims = tuple(range(t.ndim - len(self.event_shape)))
        n = observed.sum(dims)
        mean = torch.where(observed, t, 0).sum(dims) / n.clamp(min=1)
        var = torch.where(observed, (t - mean) ** 2, 0).sum(dims) / n.clamp(min=1)
        return n, mean, var.sqrt()

    def _standardised_moments(
        self, y: Tensor, observed: Tensor
    ) -> tuple[Tensor, Tensor, Tensor] | None:
        """Return the moments of observed targets in standardised units.

        Returns ``(n, centre, spread)`` per element, or ``None`` for heads without
        statistics, with ``n`` the number of observed values used. Affine heads: the
        mean and std of ``(t - target_loc) / target_scale``. Scale-only heads: the mean
        of ``t / target_scale`` (the harmonic mean for the Lévy head, the geometric mean
        for the log-logistic and Dagum heads) as both centre and
        spread. Correctly standardised
        targets give a centre near 0 (affine) or 1 (scale-only) and a spread near 1.
        """
        if not self._has_buffers:
            return None
        y64 = y.detach().to(torch.float64)
        observed = observed & ~torch.isnan(y64)
        y64 = torch.where(observed, y64, torch.ones_like(y64))
        observed = observed & self._in_support_observed(y64, observed)
        n, mean, std = self._target_moments(y64, observed)
        loc, scale = self._buffers_in(torch.float64, y64.device)
        if self._scale_only:
            centre = mean / scale
            return n, centre, centre
        return n, (mean - loc) / scale, std / scale

    def _buffers_in(self, dtype: torch.dtype, device: torch.device) -> tuple[Tensor, Tensor]:
        scale = self.target_scale
        # Scale-only heads have no location role, so this zero location is never applied.
        loc = torch.zeros_like(scale) if self._scale_only else self.target_loc
        if loc.dtype not in (torch.float32, torch.float64) or scale.dtype not in (
            torch.float32,
            torch.float64,
        ):
            raise TypeError(
                f"{type(self).__name__} found target buffers of dtype {loc.dtype}; heads keep "
                "them in float32 or float64. Use torch.autocast instead of .half(): fp16 "
                "overflows above 65504 and bf16 keeps about 3 significant digits"
            )
        return loc.to(dtype=dtype, device=device), scale.to(dtype=dtype, device=device)

    # ------------------------------------------------------------------ calibration

    @property
    def calibration_methods(self) -> tuple[str, ...]:
        """Return the maps that :meth:`fit_calibration_` fits, the default first.

        ``("sigma",)`` for a head with a location and a scale role, ``("temperature",
        "platt")`` for :class:`IndependentBernoulli`, ``("temperature", "vector")`` for
        :class:`IndependentCategorical`, and ``()`` for every other head.

        Returns
        -------
        tuple of str
            The names accepted by ``fit_calibration_(method=...)``.

        See Also
        --------
        fit_calibration_ : Fit one of these maps on held-out data.

        Examples
        --------
        >>> import kleros
        >>> kleros.layers.IndependentNormal().calibration_methods
        ('sigma',)
        >>> kleros.layers.IndependentGamma().calibration_methods
        ()
        """
        return ("sigma",) if self._scale_calibrated else ()

    @torch.no_grad()
    def fit_calibration_(
        self,
        raw: Tensor,
        y: Tensor,
        mask: Tensor | None = None,
        *,
        method: str | None = None,
        target_loc: Tensor | None = None,
        target_scale: Tensor | None = None,
        **known: Tensor,
    ) -> Self:
        r"""Recalibrate the head on held-out data, keeping the network fixed.

        A network that fits its training rows closely is overconfident on new rows: its
        probabilities are too close to 0 and 1, its scales too small. This method fits a
        small map from the predictions to recalibrated predictions, minimising the NLL of
        held-out targets, and stores it in buffers of the head, so that ``forward``, the
        ``state_dict`` and the exported graphs all apply it. The fit takes the raw output
        of the network, so it does not depend on the current calibration, and fitting
        twice gives the same values.

        Read more in the :ref:`User Guide <calibration-after-training>`.

        Parameters
        ----------
        raw : Tensor of shape (*N, input_size)
            Output of the projection that feeds the head, on held-out rows, never on the
            training rows, where the network is overconfident by construction.
        y : Tensor of shape (*N, *event_shape)
            Targets of the same rows. NaN marks an unobserved entry.
        mask : Tensor of shape (*N,) or (*N, *event_shape), dtype=bool, default=None
            ``True`` marks observed entries. ``None`` means all observed.
        method : str, default=None
            The map, one of :attr:`calibration_methods`; ``None`` means the first:

            * ``"sigma"`` (heads with a location and a scale role): every distribution
              parameter of role scale times a factor :math:`s > 0` per element (per
              vector for a joint head), in the buffer ``calibration_scale``.
            * ``"temperature"`` (Bernoulli and categorical heads): the logits divided by
              one :math:`T > 0`, in the buffer ``temperature``.
            * ``"platt"`` (Bernoulli head): :math:`a \ell + b` per element, in the buffers
              ``logit_scale`` and ``logit_bias``.
            * ``"vector"`` (categorical head): :math:`a_k \ell_k + b_k` per element and
              class, in the same buffers.

            A fit resets the buffers of the other maps to the identity.
        target_loc, target_scale : Tensor of shape (*N, *event_shape), default=None
            :term:`Per-row statistics <per-row statistics>` of the rows, as in
            :meth:`forward`.
        **known : Tensor of shape (*N, *spec.shape)
            Known distribution parameters of the rows, as in :meth:`forward`.

        Returns
        -------
        Self
            The head, with its calibration buffers set.

        Raises
        ------
        NotImplementedError
            If the head has no calibration map (:attr:`calibration_methods` is empty).
        TypeError
            If ``mask`` is not bool, or ``target_loc``, ``target_scale`` or ``known`` is
            not accepted by :meth:`forward`.
        ValueError
            If ``method`` is not one of :attr:`calibration_methods`; ``raw`` or ``y`` has
            the wrong shape; ``raw`` is not finite on an observed row; an observed target is
            outside the support; no entry is observed. For ``"sigma"``: an element without
            an observed target, or a best factor at an end of :math:`[10^{-3}, 10^3]`. For
            the classifiers: the logits predict no better than equal probabilities, or the
            opposite of the targets; they separate the targets; a Platt element whose
            observed targets are all equal; a class that no observed target of an element
            takes (vector scaling).

        See Also
        --------
        kleros.metrics.reliability : Check the calibration of a classifier.
        kleros.metrics.pit : Check the calibration of a regression head.

        Notes
        -----
        Every fit minimises the mean NLL of the observed entries in float64 on the CPU,
        whatever the device of the head, since MPS has no float64. A head with a tensor
        on another device fits a copy of itself on the CPU and writes the fitted buffers
        back, in their device and dtype; ``raw`` and ``y`` may be on any device.

        **Temperature** [1]_: :math:`\ell / T`, with :math:`\ell` the logits at temperature
        1 (after the link of the Bernoulli head). The NLL is convex in :math:`1 / T`;
        Newton's method, safeguarded by bisection, finds its minimum. It never changes the
        most probable class.

        **Platt** [2]_ **and vector scaling** [1]_: :math:`a \ell + b`, with one
        :math:`(a, b)` per element of the Bernoulli head and per element and class of the
        categorical head. The NLL is convex in :math:`(a, b)` (a logistic regression on
        the fixed feature :math:`\ell`); Newton's method with a backtracking line search
        finds its minimum, for every element at once. The intercept moves the base rate,
        which a temperature cannot. Vector scaling may change the most probable class.

        **Sigma** [3]_: every distribution parameter of role scale times :math:`s`, the
        location unchanged. For a location-scale family this scales the predictive
        distribution around its location; a mixture widens each component around its own
        location; the log-normal heads scale log ``y``. The NLL is not convex in
        :math:`\log s` in general, so a grid of 112 points over :math:`[10^{-3}, 10^3]`,
        111 equal steps of about 1/8 in :math:`\log s`, finds the best point, which
        golden-section search refines until the interval is below :math:`10^{-10}`; on a
        flat minimum the rounding of the NLL limits the factor to about :math:`10^{-8}`
        relative. Each evaluation is one pass of ``log_prob`` over the held-out rows,
        about 160 in all.

        References
        ----------
        .. [1] Guo, C., Pleiss, G., Sun, Y. and Weinberger, K. Q. (2017). On calibration
           of modern neural networks. In Proceedings of the 34th International Conference
           on Machine Learning, 1321-1330. :arxiv:`1706.04599`
        .. [2] Platt, J. C. (1999). Probabilistic outputs for support vector machines and
           comparisons to regularized likelihood methods. In Advances in Large Margin
           Classifiers, 61-74. MIT Press.
        .. [3] Laves, M.-H., Ihler, S., Fast, J. F., Kahrs, L. A. and Ortmaier, T. (2020).
           Well-calibrated regression uncertainty in medical imaging with deep learning.
           In Proceedings of the Third Conference on Medical Imaging with Deep Learning,
           PMLR 121, 393-412.

        Examples
        --------
        A regression head that predicts too small a scale:

        >>> import torch
        >>> import kleros
        >>> g = torch.Generator().manual_seed(0)
        >>> head = kleros.layers.IndependentNormal()
        >>> raw = torch.zeros(20000, head.input_size)
        >>> head(raw[:1])["scale"].round(decimals=2)
        tensor([0.6900])
        >>> y = 2 * torch.randn(20000, generator=g)  # the true scale is 2
        >>> head.fit_calibration_(raw, y)(raw[:1])["scale"].round(decimals=1)
        tensor([2.])
        """
        name = type(self).__name__
        methods = self.calibration_methods
        if not methods:
            raise NotImplementedError(
                f"{name} has no calibration map: fit_calibration_ covers the heads with a "
                "location and a scale role (method 'sigma') and IndependentBernoulli and "
                "IndependentCategorical (design 0034)"
            )
        chosen = methods[0] if method is None else method
        if chosen not in methods:
            raise ValueError(
                f"{name}.fit_calibration_ takes method in {methods} (None means "
                f"{methods[0]!r}), got {method!r}"
            )
        call = f"{name}.fit_calibration_(method={chosen!r})"
        # The fit runs on the CPU whatever the device of the head: MPS has no float64, and
        # the fit is small (design 0034, D9). A head with a tensor elsewhere fits a CPU
        # copy of itself, whose calibration buffers are then copied back.
        on_cpu = all(t.device.type == "cpu" for t in (*self.parameters(), *self.buffers()))
        work = self if on_cpu else copy.deepcopy(self).cpu()
        raw, y = _to_cpu(raw), _to_cpu(y)
        mask, target_loc, target_scale = _to_cpu(mask), _to_cpu(target_loc), _to_cpu(target_scale)
        known = {k: _to_cpu(v) for k, v in known.items()}
        if raw.ndim < 2 or raw.shape[-1] != self.input_size:
            raise ValueError(
                f"{call} expects raw of shape [N..., input_size] = [N..., {self.input_size}] "
                f"with at least one sample dim, got {_shape_str(raw.shape)}"
            )
        batch = tuple(raw.shape[:-1])
        y64 = work._check_y(y.detach(), batch, torch.float64, "fit_calibration_")
        observed = ~torch.isnan(y64)
        if mask is not None:
            full = tuple(y64.shape)
            observed = observed & _expand_per_element(mask, full, len(self.event_shape), "mask")
        y64 = torch.where(observed, y64, torch.zeros_like(y64))
        if bool((observed & ~work._in_support_observed(y64, observed)).any()):
            raise ValueError(
                f"{call} found observed targets outside the support; check y, or mask those entries"
            )
        if not bool(observed.any()):
            raise ValueError(f"{call} found no observed target; check mask")
        raw64 = raw.detach().to(torch.float64)
        rows = observed.reshape(batch + (-1,)).any(-1)
        if not bool(torch.isfinite(raw64[rows]).all()):
            raise ValueError(
                f"{call} found non-finite values in raw on observed rows; check the network "
                "output, or mask those rows"
            )
        work._fit_calibration(chosen, call, raw64, y64, observed, target_loc, target_scale, known)
        if work is not self:
            fitted = dict(work.named_buffers())
            for key, buffer in self.named_buffers():
                if key.rpartition(".")[2] in _CALIBRATION_BUFFERS:
                    buffer.copy_(fitted[key])
        return self

    def _fit_calibration(
        self,
        method: str,
        call: str,
        raw: Tensor,
        y: Tensor,
        observed: Tensor,
        target_loc: Tensor | None,
        target_scale: Tensor | None,
        known: dict[str, Tensor],
    ) -> None:
        """Fit the checked held-out data with ``method``; ``raw`` and ``y`` are float64.

        ``y`` holds 0 at the unobserved entries. The classifiers override this.
        """
        assert method == "sigma"
        params = self._params_from_raw(raw, target_loc, target_scale, known, calibrated=False)
        y_safe = torch.where(observed, y, self.safe_value(params).to(y.dtype))
        joint, nb = self.joint_ndims, raw.ndim - 1
        problem = self.event_shape[: len(self.event_shape) - joint]
        any_observed = observed
        for _ in range(joint):
            any_observed = any_observed.any(-1)
        partial = joint > 0 and not bool(observed.all())
        counts = any_observed.sum(tuple(range(nb))).to(torch.float64)
        if bool((counts == 0).any()):
            raise ValueError(
                f"{call} found an element without an observed target (σ-scaling fits one "
                "factor per element, per vector for a joint head); check mask"
            )
        scaled = [n for n, spec, *_ in self._layout if spec.role == "scale"]
        specs = self.param_specs()
        size = math.prod(problem)

        def objective(t: Tensor) -> Tensor:
            factor = torch.exp(t).reshape(problem + (1,) * joint).expand(self.event_shape)
            p = dict(params)
            for n in scaled:
                p[n] = params[n] * self._to_spec_shape(factor, specs[n])
            lp = (
                self._log_prob_observed(p, y_safe, observed)
                if partial
                else self.log_prob(p, y_safe)
            )
            lp = torch.where(any_observed, lp, torch.zeros_like(lp))
            return -(lp.sum(tuple(range(nb))) / counts).reshape(size)

        log_s, best = _calibration.minimise_log_scale(objective, size, raw.device)
        if bool(((best == 0) | (best == len(_calibration._sigma_grid()) - 1)).any()):
            raise ValueError(
                f"{call} found the best scale factor at an end of [1e-3, 1e3]: the predicted "
                "scales are off by more than a factor of 1000, or the NLL does not depend on "
                "them. Check that raw and y belong to the same rows, and the target_loc and "
                "target_scale of the head"
            )
        factor = torch.exp(log_s).reshape(problem + (1,) * joint).expand(self.event_shape)
        self.calibration_scale.copy_(factor.to(self.calibration_scale.dtype))

    # ------------------------------------------------------------------ forward

    @_no_autocast
    def forward(
        self,
        raw: Tensor,
        *,
        target_loc: Tensor | None = None,
        target_scale: Tensor | None = None,
        **known: Tensor,
    ) -> Params:
        """Map raw network outputs to distribution parameters in original units.

        Splits the raw last dim in the order of :meth:`param_specs`, applies each
        constraint and then the standardisation of each role. Uses ONNX-safe operations
        only, so it runs in exported graphs.

        Read more in the :ref:`User Guide <per-row-stats>`.

        Parameters
        ----------
        raw : Tensor of shape (*batch_shape, input_size)
            Output of the projection that feeds the head.
        target_loc, target_scale : Tensor of shape (*batch_shape, *event_shape), \
default=None
            :term:`Per-row statistics <per-row statistics>`: the standardisation of each
            row, in place of the head's buffers of the same name. ``None`` uses the
            buffer. Pass one, both, or neither: an exposure needs only ``target_scale``,
            a baseline prediction only ``target_loc``. ``target_scale`` must be positive
            and finite; it is not checked, because the check would read tensor values.
            Compute them only from what is known when predicting, never from the row's
            own target. Scale-only heads take ``target_scale`` only.
        **known : Tensor of shape (*batch_shape, *spec.shape)
            Values of the head's known distribution parameters (``source="known"`` in
            :meth:`param_specs`), by name, for example ``total_count=`` of a binomial head.
            A name not passed uses the value given to the constructor.

        Returns
        -------
        dict of str to Tensor
            The distribution parameters, each of shape ``(*batch_shape, *spec.shape)``, in
            the compute dtype (at least float32).

        Raises
        ------
        TypeError
            If ``target_loc`` is passed to a scale-only head, either statistic to a head
            without a role, a statistic or known value is not a tensor, a keyword is not a
            known distribution parameter of the head, or a known distribution parameter has
            no value.
        ValueError
            If the last dim of ``raw`` is not :attr:`input_size`, or a statistic or known
            value has the wrong shape.

        See Also
        --------
        param_specs : The layout of ``raw``.
        bind : Pair the result with the head.
        estimate_target_stats_ : One set of statistics for every row.

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> head = kleros.layers.IndependentNormal(event_shape=1)
        >>> head(torch.zeros(3, 2))["scale"].shape
        torch.Size([3, 1])

        Per-row statistics, for example a known exposure of each row of a count head:

        >>> head = kleros.layers.IndependentPoisson()
        >>> exposure = torch.tensor([0.5, 1.0, 2.0])
        >>> head(torch.zeros(3, 1), target_scale=exposure)["rate"]
        tensor([0.5000, 1.0000, 2.0000])
        """
        return self._params_from_raw(raw, target_loc, target_scale, known, calibrated=True)

    def _params_from_raw(
        self,
        raw: Tensor,
        target_loc: Tensor | None,
        target_scale: Tensor | None,
        known: dict[str, Tensor],
        *,
        calibrated: bool,
    ) -> Params:
        """Return :meth:`forward`; ``calibrated=False`` leaves out ``calibration_scale``."""
        if raw.ndim < 1 or raw.shape[-1] != self.input_size:
            got = raw.shape[-1] if raw.ndim >= 1 else "a 0-dim tensor"
            args = ", ".join(f"{k}={v!r}" for k, v in self._signature_kwargs().items())
            raise ValueError(
                f"{self._call_repr()} expects {self.input_size} input features "
                f"(= {type(self).__name__}.params_size({args})), got {got}"
            )
        dtype = _compute_dtype(raw.dtype)
        raw = raw.to(dtype)
        batch = tuple(raw.shape[:-1])
        row_loc = self._row_stat(target_loc, "target_loc", batch, dtype)
        row_scale = self._row_stat(target_scale, "target_scale", batch, dtype)
        stats = self._buffers_in(dtype, raw.device) if self._has_buffers else None
        factor = (
            self.calibration_scale.to(dtype=dtype, device=raw.device)
            if calibrated and self._scale_calibrated
            else None
        )
        unit = self._unit_params(raw)
        unit.update(self._known_values(known, batch, dtype, raw.device))
        params: Params = {}
        for name, spec, _, _ in self._layout:
            value = unit[name]
            if stats is not None and spec.role is not None:
                loc, scale = (self._to_spec_shape(s, spec) for s in stats)
                if row_loc is not None:
                    loc = self._to_spec_shape(row_loc, spec, batch)
                if row_scale is not None:
                    scale = self._to_spec_shape(row_scale, spec, batch)
                if factor is not None and spec.role == "scale":
                    scale = scale * self._to_spec_shape(factor, spec)
                value = loc + scale * value if spec.role == "location" else scale * value
            params[name] = value
        return params

    def _unit_params(self, raw: Tensor) -> Params:
        """Return the distribution parameters in standardised units, before the roles.

        This is the constraint step of :meth:`forward`: split the raw last dim in the order
        of :meth:`param_specs` and apply each constraint. ``raw`` is already in the compute
        dtype and has ``input_size`` features.
        """
        unit: Params = {}
        for name, spec, offset, size in self._layout:
            if spec.source != "raw":
                continue  # known values come from forward; head values from the subclass
            constraint = constraints.get(spec.constraint)
            chunk = constraint.unflatten(raw[..., offset : offset + size], spec.shape)
            unit[name] = constraint.forward(chunk, self.min_positive)
        return unit

    def _register_known_default(self, name: str, value: float | Tensor | None) -> None:
        """Store the constructor value of a known distribution parameter as a buffer.

        ``None`` means that every call of ``forward`` must pass it. A number or a tensor of
        the distribution parameter's shape is the value of every row.
        """
        spec = self.param_specs()[name]
        if value is None:
            self.register_buffer(name, None)
            return
        t = torch.as_tensor(value, dtype=torch.float64).detach().cpu()
        if t.shape != () and tuple(t.shape) != spec.shape:
            raise ValueError(
                f"{type(self).__name__} needs {name} as a number or a tensor of shape "
                f"{spec.shape}, got shape {tuple(t.shape)}"
            )
        if not bool(torch.isfinite(t).all()):
            raise ValueError(
                f"{type(self).__name__} needs a finite {name}, got {t.flatten()[:4].tolist()}"
            )
        self.register_buffer(name, t.expand(spec.shape).to(torch.float32).clone())

    def _known_values(
        self,
        known: dict[str, Tensor],
        batch: tuple[int, ...],
        dtype: torch.dtype,
        device: torch.device,
    ) -> Params:
        """Return the known distribution parameters, from ``forward`` or the constructor."""
        names = [n for n, spec, *_ in self._layout if spec.source == "known"]
        unknown = sorted(set(known) - set(names))
        if unknown:
            accepted = ", ".join(names) if names else "none"
            raise TypeError(
                f"{type(self).__name__}.forward got unexpected keywords {unknown}; its known "
                f"distribution parameters are: {accepted}"
            )
        out: Params = {}
        specs = self.param_specs()
        for name in names:
            spec = specs[name]
            full = batch + spec.shape
            value = known.get(name)
            if value is None:
                default = getattr(self, name, None)
                if default is None:
                    raise TypeError(
                        f"{self._call_repr()} needs {name}: pass head(raw, {name}=...) with a "
                        f"tensor of shape [B..., *{list(spec.shape)}], or {name}= to the "
                        "constructor for every row"
                    )
                out[name] = default.to(dtype=dtype, device=device).expand(full)
                continue
            if not isinstance(value, Tensor):
                raise TypeError(
                    f"{type(self).__name__}.forward takes {name} as a Tensor of shape "
                    f"[B..., *{list(spec.shape)}], got {type(value).__name__}; for one value "
                    f"for every row, pass {name}= to the constructor"
                )
            if tuple(value.shape) != full:
                raise ValueError(
                    f"{self._call_repr()}.forward expects {name} of shape {_shape_str(full)}, "
                    f"one value per row, got {_shape_str(value.shape)}"
                )
            out[name] = value.to(dtype=dtype, device=device)
        return out

    def _row_stat(
        self, stat: Tensor | None, name: str, batch: tuple[int, ...], dtype: torch.dtype
    ) -> Tensor | None:
        """Check a per-row statistic of ``forward`` and cast it to the compute dtype."""
        if stat is None:
            return None
        head = type(self).__name__
        if not self._has_buffers:
            raise TypeError(
                f"{head} has no distribution parameter with a location or scale role, so "
                f"forward takes no {name}; remove it"
            )
        if name == "target_loc" and self._scale_only:
            raise TypeError(
                f"{head} is scale-only (it has no location role, because shifting y would "
                "leave its support), so forward takes target_scale but no target_loc; "
                "remove target_loc, or fold an offset into target_scale"
            )
        if not isinstance(stat, Tensor):
            raise TypeError(
                f"{head}.forward takes {name} as a Tensor of shape [B..., *event_shape], got "
                f"{type(stat).__name__}; for one value for every row, pass {name}= to the "
                "constructor instead"
            )
        full = batch + self.event_shape
        if tuple(stat.shape) != full:
            hint = (
                f"; add the event dims, e.g. {name}.reshape({_shape_str(full)[1:-1]})"
                if stat.numel() == math.prod(full) and self.event_shape
                else ""
            )
            raise ValueError(
                f"{self._call_repr()}.forward expects {name} of shape [B..., *event_shape] = "
                f"{_shape_str(full)}, one value per row, got {_shape_str(stat.shape)}{hint}"
            )
        return stat.to(dtype)

    def _to_spec_shape(self, stat: Tensor, spec: ParamSpec, batch: tuple[int, ...] = ()) -> Tensor:
        extra = len(spec.shape) - len(self.event_shape)
        return stat.reshape(batch + self.event_shape + (1,) * extra)

    # ------------------------------------------------------------------ validation

    def _check_params(self, p: Params) -> tuple[Params, tuple[int, ...]]:
        """Check names and shapes, cast to the compute dtype, return the batch shape."""
        names = [name for name, *_ in self._layout]
        if type(p) is not dict or sorted(p) != sorted(names):
            got = sorted(p) if isinstance(p, dict) else type(p).__name__
            raise TypeError(
                f"{type(self).__name__} methods take params, the plain dict returned by "
                f"head(raw) with keys {names}; got {got}. For a torch.distributions object, "
                "call head.to_torch(params)"
            )
        batch: tuple[int, ...] | None = None
        for name, spec, *_ in self._layout:
            t = p[name]
            if not isinstance(t, Tensor):
                raise TypeError(f"params[{name!r}] must be a Tensor, got {type(t).__name__}")
            k = len(spec.shape)
            if t.ndim < k or tuple(t.shape[t.ndim - k :]) != spec.shape:
                raise ValueError(
                    f"params[{name!r}] must have shape [B..., *{list(spec.shape)}], got "
                    f"{_shape_str(t.shape)}"
                )
            b = tuple(t.shape[: t.ndim - k])
            if batch is None:
                batch = b
            elif b != batch:
                raise ValueError(
                    f"params have different batch shapes: {_shape_str(batch)} and "
                    f"{_shape_str(b)} (for {name!r})"
                )
        dtype = _compute_dtype(*(p[n].dtype for n in names))
        assert batch is not None
        return {n: p[n].to(dtype) for n in names}, batch

    def _check_y(
        self, y: Tensor, batch: tuple[int, ...], dtype: torch.dtype, method: str
    ) -> Tensor:
        expected = batch + self.event_shape
        if tuple(y.shape) != expected:
            hint = (
                "; use y.unsqueeze(-1), or build the head with event_shape=()"
                if tuple(y.shape) == expected[:-1]
                else ""
            )
            raise ValueError(
                f"{type(self).__name__}.{method} expects y of shape [B..., *event_shape] = "
                f"{_shape_str(expected)}, got {_shape_str(y.shape)}{hint}"
            )
        return y.to(dtype)

    def _in_support(self, y: Tensor) -> Tensor:
        """Elementwise support check used by ``NLLLoss(validate=True)``."""
        return torch.isfinite(y)

    def _in_support_given(self, p: Params, y: Tensor, observed: Tensor) -> Tensor:
        """Support check of the loss, which may depend on params (a binomial's ``total_count``)."""
        return self._in_support_observed(y, observed)

    def _in_support_observed(self, y: Tensor, observed: Tensor) -> Tensor:
        """Support check of the observed entries, which ``observed`` marks.

        Joint heads with a constraint across the vector (Dirichlet: the shares sum to 1)
        override it; elementwise heads ignore ``observed``.
        """
        return self._in_support(y)

    def _loss_warnings(self, p: Params, y: Tensor, observed: Tensor) -> list[str]:
        """Return warnings for the one-time eager check of the loss (SPEC §8, §10).

        Called once per loss, on its first call with ``validate=True``. It may read tensor
        values. The default has none.
        """
        return []

    def _export_warnings(self, p: Params, summaries: Sequence[str]) -> list[str]:
        """Return warnings for an export, from the params of the example inputs (SPEC §14).

        Runs eagerly before tracing, so it may read tensor values. The default has none.
        """
        return []

    def _check_elbo(self, num_train: int, kl_weight: float) -> None:
        """Raise ``ValueError`` if the head was built for another ``ELBOLoss`` setting."""

    def _summary_hint(self, name: str) -> str:
        """Return a hint appended to the error for an unsupported summary (default none)."""
        return ""

    def _check_summary(self, name: str) -> None:
        if name not in self.supported_summaries():
            raise ValueError(
                f"{self._call_repr()} does not support the summary {name!r}; supported: "
                f"{list(self.supported_summaries())}{self._summary_hint(name)}"
            )

    # ------------------------------------------------------------------ public methods

    @_no_autocast
    def log_prob(self, p: Params, y: Tensor) -> Tensor:
        """Compute the log density (or log mass) of ``y`` per element.

        Out-of-support values give ``-inf``, never NaN, and never raise.

        Parameters
        ----------
        p : dict of str to Tensor
            Distribution parameters returned by the head.
        y : Tensor of shape (*batch_shape, *event_shape)
            Targets in original units. The shape must match exactly.

        Returns
        -------
        Tensor of shape (*batch_shape, *event_shape)
            Log density in original units.
            For a joint head, one value per vector, of shape
            ``(*batch_shape, *event_shape[:-1])``; one per matrix for
            :class:`~kleros.layers.Wishart`, ``event_shape[:-2]``.

        Raises
        ------
        TypeError
            If ``p`` is not the dict returned by the head.
        ValueError
            If the shape of ``y`` does not match.

        See Also
        --------
        nll : The negative, summed over event dims.
        pdf : The density itself.

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> head = kleros.layers.IndependentNormal(event_shape=1)
        >>> p = head(torch.zeros(2, 2))
        >>> head.log_prob(p, torch.zeros(2, 1)).shape
        torch.Size([2, 1])
        """
        p, batch = self._check_params(p)
        y = self._check_y(y, batch, _dtype_of(p), "log_prob")
        lp = self._log_prob(p, y)
        # Infinite targets are out of support for every head: -inf, never inf - inf = NaN.
        infinite = torch.isinf(y)
        for _ in range(self.joint_ndims):
            infinite = infinite.any(-1)
        return torch.where(infinite, torch.full_like(lp, -torch.inf), lp)

    def pdf(self, p: Params, y: Tensor) -> Tensor:
        """Compute the density (or mass) of ``y`` per element, ``exp(log_prob)``.

        Prefer :meth:`log_prob` for training: the density underflows in the tails.

        Parameters
        ----------
        p : dict of str to Tensor
            Distribution parameters returned by the head.
        y : Tensor of shape (*batch_shape, *event_shape)
            Targets in original units.

        Returns
        -------
        Tensor of shape (*batch_shape, *event_shape)
            Density in original units.
            For a joint head, one value per vector, of shape
            ``(*batch_shape, *event_shape[:-1])``; one per matrix for
            :class:`~kleros.layers.Wishart`, ``event_shape[:-2]``.

        See Also
        --------
        log_prob : The logarithm, more accurate in the tails.

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> head = kleros.layers.IndependentNormal()
        >>> p = {"loc": torch.zeros(1), "scale": torch.ones(1)}
        >>> head.pdf(p, torch.zeros(1))
        tensor([0.3989])
        """
        return torch.exp(self.log_prob(p, y))

    def nll(self, p: Params, y: Tensor) -> Tensor:
        """Compute the negative log likelihood per sample, summed over event dims.

        This is the predictive NLL in original units. It equals the standardised NLL plus
        ``sum(log target_scale)`` plus the log-Jacobian of the head's own target transform.

        Parameters
        ----------
        p : dict of str to Tensor
            Distribution parameters returned by the head.
        y : Tensor of shape (*batch_shape, *event_shape)
            Targets in original units.

        Returns
        -------
        Tensor of shape batch_shape
            NLL per sample.

        See Also
        --------
        kleros.losses.NLLLoss : The training loss, with masks, weights and reductions.

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> head = kleros.layers.IndependentNormal(event_shape=3)
        >>> head.nll(head(torch.zeros(5, 6)), torch.zeros(5, 3)).shape
        torch.Size([5])
        """
        lp = self.log_prob(p, y)
        e = len(self.event_shape) - self.joint_ndims
        return -(lp.sum(tuple(range(lp.ndim - e, lp.ndim))) if e else lp)

    def train_nll(self, p: Params, y: Tensor) -> Tensor:
        """Compute the per-element training loss, ``-log_prob`` unless the head overrides it.

        :class:`~kleros.losses.NLLLoss` sums this over event dims, so a head can train with
        a different objective than its predictive NLL.

        Parameters
        ----------
        p : dict of str to Tensor
            Distribution parameters returned by the head.
        y : Tensor of shape (*batch_shape, *event_shape)
            Targets in original units.

        Returns
        -------
        Tensor of shape (*batch_shape, *event_shape)
            Loss per element.
            For a joint head, one value per vector, of shape
            ``(*batch_shape, *event_shape[:-1])``; one per matrix for
            :class:`~kleros.layers.Wishart`, ``event_shape[:-2]``.

        See Also
        --------
        nll : The predictive NLL per sample.

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> head = kleros.layers.IndependentNormal()
        >>> head.train_nll(head(torch.zeros(2, 2)), torch.zeros(2)).shape
        torch.Size([2])
        """
        return -self.log_prob(p, y)

    @_no_autocast
    def cdf(self, p: Params, y: Tensor) -> Tensor:
        """Compute the cumulative distribution function per element.

        ONNX-safe when the head's quantiles use it; otherwise it may need scipy, as the
        head's Notes state. In float32 the cdf saturates in the far tails, because ONNX
        has no ``erfc``.

        Parameters
        ----------
        p : dict of str to Tensor
            Distribution parameters returned by the head.
        y : Tensor of shape (*batch_shape, *event_shape)
            Points in original units.

        Returns
        -------
        Tensor of shape (*batch_shape, *event_shape)
            ``P(Y <= y)``.

        Raises
        ------
        NotImplementedError
            For nominal heads (categorical), whose labels have no order.

        See Also
        --------
        quantile : The inverse function.

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> head = kleros.layers.IndependentNormal()
        >>> head.cdf({"loc": torch.zeros(1), "scale": torch.ones(1)}, torch.zeros(1))
        tensor([0.5000])
        """
        p, batch = self._check_params(p)
        y = self._check_y(y, batch, _dtype_of(p), "cdf")
        return self._cdf(p, y)

    def cdf_below(self, p: Params, y: Tensor) -> Tensor:
        """Compute ``P(Y < y)``, the cdf without the mass at ``y``, per element.

        Equal to :meth:`cdf` where the distribution has no atom at ``y``. It differs at
        the atoms: the integers of count, label and ordinal heads, the bounds of
        :class:`~kleros.layers.IndependentCensoredNormal`, the zero of the hurdle and
        zero-inflated heads, and 0 and 1 of
        :class:`~kleros.layers.IndependentZeroOneInflatedBeta`. There
        ``cdf(p, y) - cdf_below(p, y)`` is the probability of ``y`` itself.
        :func:`kleros.metrics.pit` needs both to draw the randomised PIT.

        Parameters
        ----------
        p : dict of str to Tensor
            Distribution parameters returned by the head.
        y : Tensor of shape (*batch_shape, *event_shape)
            Points in original units.

        Returns
        -------
        Tensor of shape (*batch_shape, *event_shape)
            ``P(Y < y)``.

        Raises
        ------
        NotImplementedError
            For nominal heads (categorical), whose labels have no order, and for
            directional and matrix heads.

        See Also
        --------
        cdf : ``P(Y <= y)``.
        kleros.metrics.pit : The probability integral transform, randomised at atoms.

        Notes
        -----
        A subclass with atoms implements the hook ``_cdf_below``; without it the
        method returns :meth:`cdf`, which is right only for a distribution without
        atoms. For integer support ``P(Y < y) = P(Y <= ceil(y) - 1)``.

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> head = kleros.layers.IndependentPoisson()
        >>> p = {"rate": torch.tensor([2.0])}
        >>> y = torch.tensor([1.0])
        >>> torch.exp(head.log_prob(p, y)), head.cdf(p, y) - head.cdf_below(p, y)
        (tensor([0.2707]), tensor([0.2707]))
        """
        p, batch = self._check_params(p)
        y = self._check_y(y, batch, _dtype_of(p), "cdf_below")
        return self._cdf_below(p, y)

    @_no_autocast
    def mean(self, p: Params) -> Tensor:
        """Compute the mean of the distribution per element.

        Uses the closed form of the family, so it is exact up to rounding and ONNX-safe.

        Parameters
        ----------
        p : dict of str to Tensor
            Distribution parameters returned by the head.

        Returns
        -------
        Tensor of shape (*batch_shape, *event_shape)
            Mean in original units.

        Raises
        ------
        ValueError
            If the mean does not exist (see :meth:`supported_summaries`).

        See Also
        --------
        stddev : The standard deviation.
        quantile : The median is ``quantile(p, 0.5)``.

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> head = kleros.layers.IndependentNormal()
        >>> head.mean({"loc": torch.tensor([2.0]), "scale": torch.ones(1)})
        tensor([2.])
        """
        self._check_summary("mean")
        p, _ = self._check_params(p)
        return self._mean(p)

    @_no_autocast
    def stddev(self, p: Params) -> Tensor:
        """Compute the standard deviation of the distribution per element.

        Computed with centred formulas, so it keeps its precision for large means.

        Parameters
        ----------
        p : dict of str to Tensor
            Distribution parameters returned by the head.

        Returns
        -------
        Tensor of shape (*batch_shape, *event_shape)
            Standard deviation in original units.

        Raises
        ------
        ValueError
            If the standard deviation does not exist (see :meth:`supported_summaries`).

        See Also
        --------
        mean : The mean.

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> head = kleros.layers.IndependentNormal()
        >>> head.stddev({"loc": torch.zeros(1), "scale": torch.tensor([3.0])})
        tensor([3.])
        """
        self._check_summary("stddev")
        p, _ = self._check_params(p)
        return self._stddev(p)

    def quantile(self, p: Params, q: float) -> Tensor:
        """Compute the quantile at one level per element.

        Equal to ``quantiles(p, (q,))[..., 0]``; see :meth:`quantiles` for accuracy.

        Parameters
        ----------
        p : dict of str to Tensor
            Distribution parameters returned by the head.
        q : float
            Level in ``(0, 1)``.

        Returns
        -------
        Tensor of shape (*batch_shape, *event_shape)
            Quantile in original units.

        Raises
        ------
        ValueError
            If ``q`` is not in ``(0, 1)``.
        NotImplementedError
            For nominal heads (categorical), whose labels have no order, and for
            :class:`~kleros.layers.IndependentTweedie`, which has a cdf but no quantiles.

        See Also
        --------
        quantiles : Several levels at once, cheaper than repeated calls.

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> head = kleros.layers.IndependentNormal()
        >>> head.quantile({"loc": torch.zeros(1), "scale": torch.ones(1)}, 0.5)
        tensor([0.])
        """
        return self.quantiles(p, (q,))[..., 0]

    @_no_autocast
    def quantiles(self, p: Params, qs: Sequence[float]) -> Tensor:
        """Compute the quantiles at several levels per element.

        Levels are converted with ``float(q)`` and become a constant tensor in exported
        graphs. The head's Notes say how quantiles are computed (closed form or bisection)
        and how accurate they are.

        Parameters
        ----------
        p : dict of str to Tensor
            Distribution parameters returned by the head.
        qs : sequence of float
            Distinct levels in ``(0, 1)``.

        Returns
        -------
        Tensor of shape (*batch_shape, *event_shape, len(qs))
            Quantiles in original units, the last dim following ``qs``.

        Raises
        ------
        ValueError
            If a level is outside ``(0, 1)``, levels repeat, or ``qs`` is empty.
        NotImplementedError
            For nominal heads (categorical), whose labels have no order, and for
            :class:`~kleros.layers.IndependentTweedie`, which has a cdf but no quantiles.

        See Also
        --------
        quantile : One level.
        cdf : The inverse function.

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> head = kleros.layers.IndependentNormal(event_shape=1)
        >>> head.quantiles(head(torch.zeros(4, 2)), (0.1, 0.5, 0.9)).shape
        torch.Size([4, 1, 3])
        """
        levels = _levels(qs)
        if self._quantile_error is not None:
            raise NotImplementedError(
                f"{type(self).__name__} has no quantiles: {self._quantile_error}"
            )
        p, _ = self._check_params(p)
        return self._quantiles(p, levels)

    def safe_value(self, p: Params) -> Tensor:
        """Return a detached, in-support value of the shape of ``y``.

        :class:`~kleros.losses.NLLLoss` puts it in place of masked targets, so that masked
        NaNs never reach the loss. The default is the ``location`` distribution parameter.

        Parameters
        ----------
        p : dict of str to Tensor
            Distribution parameters returned by the head.

        Returns
        -------
        Tensor of shape (*batch_shape, *event_shape)
            Finite values inside the support, without gradient.

        See Also
        --------
        kleros.losses.NLLLoss : Uses it for masked targets.

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> head = kleros.layers.IndependentNormal()
        >>> head.safe_value({"loc": torch.tensor([1.5]), "scale": torch.ones(1)})
        tensor([1.5000])
        """
        p, _ = self._check_params(p)
        return self._safe_value(p).detach()

    def base_noise(
        self,
        p: Params,
        sample_shape: Sequence[int] = (),
        generator: torch.Generator | None = None,
    ) -> Noise:
        """Draw standard noise for :meth:`transform_noise`.

        The noise depends only on shapes and hyper-parameters, never on the values of the
        distribution parameters. Never call it inside an exported graph: serving takes the
        noise as an input instead (``noise_input=True``).

        Parameters
        ----------
        p : dict of str to Tensor
            Distribution parameters returned by the head (only their shapes are used).
        sample_shape : tuple of int, default=()
            Leading sample dims.
        generator : torch.Generator, default=None
            Source of randomness. ``None`` means the torch global generator.

        Returns
        -------
        Tensor or dict of str to Tensor
            Noise of shape ``(*sample_shape, *batch_shape, *event_shape)``, or a dict of
            such tensors for multi-part noise.

        Raises
        ------
        NotImplementedError
            For :class:`~kleros.layers.IndependentTweedie`, which has no quantiles to
            turn noise into draws; its :meth:`sample` draws directly.

        See Also
        --------
        transform_noise : The deterministic step.
        sample : Both steps, without gradient.

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> head = kleros.layers.IndependentNormal(event_shape=2)
        >>> head.base_noise(head(torch.zeros(3, 4)), (10,)).shape
        torch.Size([10, 3, 2])
        """
        self._no_noise("base_noise")
        p, batch = self._check_params(p)
        ref = p[self._layout[0][0]]
        shape = tuple(int(s) for s in sample_shape) + batch + self.event_shape
        return self._draw_noise(shape, ref.dtype, ref.device, generator)

    @_no_autocast
    def transform_noise(self, p: Params, noise: Noise) -> Tensor:
        """Map standard noise to samples in original units.

        Deterministic, differentiable in ``p`` and ONNX-safe: exported graphs with
        ``noise_input=True`` call it on noise drawn by the caller.

        Parameters
        ----------
        p : dict of str to Tensor
            Distribution parameters returned by the head.
        noise : Tensor or dict of str to Tensor
            Noise as returned by :meth:`base_noise`, of shape
            ``(*sample_shape, *batch_shape, *event_shape)``.

        Returns
        -------
        Tensor of shape (*sample_shape, *batch_shape, *event_shape)
            Samples in original units.

        Raises
        ------
        ValueError
            If the noise has the wrong parts or shapes.
        NotImplementedError
            For :class:`~kleros.layers.IndependentTweedie`, which has no quantiles to
            turn noise into draws; its :meth:`sample` draws directly.

        See Also
        --------
        base_noise : The random step.

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> head = kleros.layers.IndependentNormal()
        >>> p = {"loc": torch.tensor([1.0]), "scale": torch.tensor([2.0])}
        >>> head.transform_noise(p, torch.tensor([[0.5]]))
        tensor([[2.]])
        """
        self._no_noise("transform_noise")
        p, batch = self._check_params(p)
        dtype = _dtype_of(p)
        parts = noise if isinstance(noise, dict) else {"": noise}
        expected = self._noise_names or ("",)
        if sorted(parts) != sorted(expected) or (self._noise_names is None) != (
            not isinstance(noise, dict)
        ):
            want = "one tensor" if self._noise_names is None else f"a dict with keys {expected}"
            raise ValueError(
                f"{type(self).__name__} expects noise as {want}, as base_noise returns"
            )
        checked: dict[str, Tensor] = {}
        for key, t in parts.items():
            tail = batch + self._noise_tail(key)
            if t.ndim < len(tail) or tuple(t.shape[t.ndim - len(tail) :]) != tail:
                label = f"noise[{key!r}]" if key else "noise"
                raise ValueError(
                    f"{label} must have shape [*sample_shape, B..., *event_shape] ending in "
                    f"{_shape_str(tail)}, got {_shape_str(t.shape)}"
                )
            checked[key] = t.to(dtype)
        return self._to_support(self._transform_noise(p, checked[""] if "" in checked else checked))

    def sample(
        self,
        p: Params,
        sample_shape: Sequence[int] = (),
        generator: torch.Generator | None = None,
    ) -> Tensor:
        """Draw samples without gradient.

        Equal to ``transform_noise(p, base_noise(p, sample_shape, generator))`` under
        ``torch.no_grad()``. Every head has it; :class:`~kleros.layers.IndependentTweedie`,
        which has no ``transform_noise``, draws directly. Heads with implicit
        reparameterisation (the head's Notes say so) draw directly instead; their draws
        agree with ``transform_noise`` in distribution, not draw by draw.

        Parameters
        ----------
        p : dict of str to Tensor
            Distribution parameters returned by the head.
        sample_shape : tuple of int, default=()
            Leading sample dims.
        generator : torch.Generator, default=None
            Source of randomness. ``None`` means the torch global generator.

        Returns
        -------
        Tensor of shape (*sample_shape, *batch_shape, *event_shape)
            Detached samples in original units.

        See Also
        --------
        rsample : Samples with gradients, for reparameterisable heads.

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> head = kleros.layers.IndependentNormal(event_shape=1)
        >>> head.sample(head(torch.zeros(3, 2)), (100,)).shape
        torch.Size([100, 3, 1])
        """
        with torch.no_grad():
            direct = self._sample_direct(p, sample_shape, generator)
            if direct is not None:
                return self._to_support(direct)
            return self.transform_noise(p, self.base_noise(p, sample_shape, generator))

    def rsample(
        self,
        p: Params,
        sample_shape: Sequence[int] = (),
        generator: torch.Generator | None = None,
    ) -> Tensor:
        """Draw samples that are differentiable with respect to ``p``.

        Available on reparameterisable heads only (``has_rsample``); the head's Notes say
        whether it exists.

        Parameters
        ----------
        p : dict of str to Tensor
            Distribution parameters returned by the head.
        sample_shape : tuple of int, default=()
            Leading sample dims.
        generator : torch.Generator, default=None
            Source of randomness. ``None`` means the torch global generator.

        Returns
        -------
        Tensor of shape (*sample_shape, *batch_shape, *event_shape)
            Samples in original units, with gradients.

        Raises
        ------
        NotImplementedError
            If the head is not reparameterisable, for example a mixture.

        See Also
        --------
        sample : Samples without gradient, available on every head.

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> head = kleros.layers.IndependentNormal()
        >>> loc = torch.zeros(1, requires_grad=True)
        >>> head.rsample({"loc": loc, "scale": torch.ones(1)}, (5,)).requires_grad
        True
        """
        if not self.has_rsample:
            raise NotImplementedError(
                f"{type(self).__name__} has no rsample: its samples are not differentiable in "
                "the distribution parameters. Use sample(), or a loss that needs no samples"
            )
        direct = self._sample_direct(p, sample_shape, generator)
        if direct is not None:
            return self._to_support(direct)
        return self.transform_noise(p, self.base_noise(p, sample_shape, generator))

    @_no_autocast
    def kl_divergence(self, p: Params, q: Params) -> Tensor:
        r"""Compute the KL divergence :math:`\mathrm{KL}(p \,\|\, q)` in closed form.

        Both distributions belong to this head's family: ``p`` and ``q`` are distribution
        parameters of this head with the same shapes. The formulas are centred, so that the
        divergence keeps its accuracy when ``p`` is close to ``q`` and at large
        concentrations. A variational autoencoder uses it for the divergence between the
        encoder's posterior and the prior; the :ref:`User Guide <latent>` shows how.

        Parameters
        ----------
        p, q : dict of str to Tensor
            Distribution parameters of this head, with the same shapes.

        Returns
        -------
        Tensor of shape (*batch_shape, *event_shape)
            The divergence per element, or per vector for joint heads, of shape
            ``(*batch_shape, *event_shape[:-1])``; per matrix for
            :class:`~kleros.layers.Wishart`, ``event_shape[:-2]``. Sum over event dims for
            the divergence of the whole target.

        Raises
        ------
        NotImplementedError
            If the family has no closed-form divergence (``has_kl`` is ``False``).
        ValueError
            If ``p`` and ``q`` have different batch shapes.

        See Also
        --------
        rsample : Samples for a Monte Carlo estimate where no closed form exists.

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> head = kleros.layers.IndependentNormal(event_shape=2)
        >>> p = {"loc": torch.tensor([[0.0, 1.0]]), "scale": torch.tensor([[1.0, 2.0]])}
        >>> prior = {"loc": torch.zeros(1, 2), "scale": torch.ones(1, 2)}
        >>> head.kl_divergence(p, prior)
        tensor([[0.0000, 1.3069]])
        """
        if not self.has_kl:
            raise NotImplementedError(
                f"{type(self).__name__} has no closed-form KL divergence. Estimate it by "
                "Monte Carlo: z = head.rsample(p, (n,)); "
                "(head.log_prob(p, z) - head.log_prob(q, z)).mean(0), where rsample exists"
            )
        p, batch = self._check_params(p)
        q, batch_q = self._check_params(q)
        if batch != batch_q:
            raise ValueError(
                f"kl_divergence needs p and q with the same batch shape, got {_shape_str(batch)} "
                f"and {_shape_str(batch_q)}; expand the prior with torch.zeros_like or expand"
            )
        dtype = _compute_dtype(*(t.dtype for t in (*p.values(), *q.values())))
        return self._kl(
            {k: v.to(dtype) for k, v in p.items()}, {k: v.to(dtype) for k, v in q.items()}
        )

    @_no_autocast
    def crps(self, p: Params, y: Tensor) -> Tensor:
        r"""Compute the continuous ranked probability score of ``y`` per element.

        The CRPS compares the whole predicted cdf with the target. It is a proper scoring
        rule in the units of ``y``, lower is better, and for a point prediction it is the
        absolute error. Heads with ``has_crps`` compute it in closed form: every
        ``Independent*`` head of a real, positive, bounded, count or ordinal target
        except the Johnson S_U, log-logistic, Dagum, Kumaraswamy, Lévy, α-stable and
        Tweedie heads, the mixtures of logistic or Student's t components and the right-censored
        heads (``SPEC.md`` §9.5 gives each reason), and the von Mises head, with the
        circular score. :class:`~kleros.losses.CRPSLoss` trains a head with it;
        the :ref:`User Guide <training-crps>` says when to prefer it to the likelihood.

        .. versionchanged:: 0.9.0
            Closed forms for eleven more heads; before, for
            :class:`~kleros.layers.IndependentSplineQuantile` only.

        .. versionchanged:: 0.19.0
            Closed forms for eighteen more heads: the count, ordinal, bounded,
            zero-mass and skewed heads, the Weibull, the mixtures of Laplace and
            log-normal components, and the circular score of the von Mises head.

        Parameters
        ----------
        p : dict of str to Tensor
            Distribution parameters returned by the head.
        y : Tensor of shape (*batch_shape, *event_shape)
            Targets in original units.

        Returns
        -------
        Tensor of shape (*batch_shape, *event_shape)
            The score per element, non-negative, in original units.

        Raises
        ------
        NotImplementedError
            If the head has no closed-form score (``has_crps`` is ``False``).
        ValueError
            If the shape of ``y`` does not match, or the score is infinite for every
            target (:class:`~kleros.layers.IndependentStudentT` with ``df <= 1/2``), or
            has no closed form for the head's fixed ``df``
            (:class:`~kleros.layers.IndependentSkewStudentT` with ``df <= 1``).

        See Also
        --------
        kleros.losses.CRPSLoss : The training loss built on it.
        log_prob : The log density, the other proper score of a head.

        Notes
        -----
        With :math:`F` the predicted cdf, the score is [1]_

        .. math::

            \mathrm{CRPS}(F, y) = \int_{-\infty}^{\infty}
                \bigl(F(x) - \mathbf{1}\{x \ge y\}\bigr)^2 \, dx

        When :math:`\mathbb{E}|X|` is finite it equals
        :math:`\mathbb{E}|X - y| - \tfrac{1}{2} \mathbb{E}|X - X'|`, with
        :math:`X, X'` independent draws from :math:`F`, which gives the Monte Carlo
        estimate that the error message of a head without a closed form names. The
        score is finite whenever :math:`\mathbb{E}|X|` is, and for some distributions
        without a mean (the Cauchy, the Student's t for ``df > 1/2``); there both
        expectations are infinite, only the integral defines the score, and the
        estimate from samples does not converge. Its derivative in :math:`y` is
        :math:`2 F(y) - 1`, between -1 and 1.

        Each head's Notes give its formula. The library's forms are centred: every term
        is of the size of the spread, so the score keeps its relative accuracy in
        float32 when the distribution is narrow or far from 0, where the published
        formulas subtract terms of the size of ``y``. A target outside the support gets
        the score at the bound plus its distance to the bound.

        On the integers the integral is the ranked probability score
        :math:`\sum_k (F(k) - \mathbf{1}\{y \le k\})^2` at an integer ``y``, linear
        between integers. On the circle (:class:`~kleros.layers.IndependentVonMises`) the
        integral has no meaning; the score there is
        :math:`\mathbb{E}\,d(X, y) - \tfrac{1}{2} \mathbb{E}\,d(X, X')` with :math:`d`
        the arc distance, and its derivative in :math:`y` is
        :math:`2 P(X \in (y - \pi, y)) - 1`.

        References
        ----------
        .. [1] T. Gneiting and A. E. Raftery, "Strictly proper scoring rules, prediction,
           and estimation", Journal of the American Statistical Association 102(477),
           359-378, 2007. :doi:`10.1198/016214506000001437`

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> head = kleros.layers.IndependentSplineQuantile(event_shape=2)
        >>> params = head(torch.zeros(4, head.input_size))
        >>> head.crps(params, torch.zeros(4, 2)).shape
        torch.Size([4, 2])

        The score of a standard normal distribution at its mean and three standard
        deviations away, where it is close to the absolute error minus 0.56:

        >>> head = kleros.layers.IndependentNormal()
        >>> params = {"loc": torch.zeros(2), "scale": torch.ones(2)}
        >>> head.crps(params, torch.tensor([0.0, 3.0]))
        tensor([0.2337, 2.4366])
        """
        if not self.has_crps:
            raise NotImplementedError(
                f"{type(self).__name__} has no closed-form CRPS in kleros "
                "(head.has_crps is False). Estimate it from samples: "
                "z = head.sample(p, (2, n)); "
                "(z[0] - y).abs().mean(0) - (z[0] - z[1]).abs().mean(0) / 2. "
                "The estimate needs a finite mean: it does not converge for a distribution "
                "without one, such as a Student's t with df <= 1"
            )
        p, batch = self._check_params(p)
        y = self._check_y(y, batch, _dtype_of(p), "crps")
        return self._crps(p, y)

    @_no_autocast
    def entropy(self, p: Params) -> Tensor:
        r"""Compute the entropy of the distribution per element, in nats.

        The differential entropy :math:`-\mathbb{E}[\log p(Y)]` of a continuous head, in
        the original units of ``y`` (it changes by :math:`\log c` when ``y`` is scaled by
        :math:`c`, so it can be negative); the Shannon entropy of a discrete head, at
        least 0. Heads with ``has_entropy`` compute it in closed form and also serve it
        as the summary ``"entropy"``.

        Read more in the :ref:`User Guide <heads-risk>`.

        Parameters
        ----------
        p : dict of str to Tensor
            Distribution parameters returned by the head.

        Returns
        -------
        Tensor of shape (*batch_shape, *event_shape)
            The entropy per element, or per vector for joint heads.

        Raises
        ------
        NotImplementedError
            If the head has no closed-form entropy (``has_entropy`` is ``False``).

        See Also
        --------
        log_prob : Its negative mean over samples estimates the entropy.
        stddev : Another measure of spread, in the units of ``y``.

        Notes
        -----
        Each head's Notes give its formula. The formulas are written so that every term
        is of the size of the result (Stirling's series rather than differences of
        ``lgamma`` at large concentrations); their accuracy is absolute, in nats.

        Examples
        --------
        >>> import math
        >>> import torch
        >>> import kleros
        >>> head = kleros.layers.IndependentNormal()
        >>> h = head.entropy({"loc": torch.zeros(1), "scale": torch.ones(1)})
        >>> round(float(h), 4), round(0.5 * math.log(2 * math.pi * math.e), 4)
        (1.4189, 1.4189)
        """
        if not self.has_entropy:
            raise NotImplementedError(
                f"{type(self).__name__} has no closed-form entropy in kleros "
                "(head.has_entropy is False). Estimate it from samples: "
                "z = head.sample(p, (n,)); -head.log_prob(p, z).mean(0)"
            )
        p, _ = self._check_params(p)
        return self._entropy(p)

    @_no_autocast
    def expected_excess(self, p: Params, threshold: Tensor) -> Tensor:
        r"""Compute the expected excess :math:`\mathbb{E}[(Y - k)^+]` over a threshold.

        The mean amount by which ``Y`` exceeds the threshold :math:`k`, counting 0 when it
        does not: the stop-loss premium of a deductible :math:`k`, or the expected
        shortage of a stock :math:`k` against a demand ``Y``. It is the integral of the
        survival function above :math:`k`, so it decreases in :math:`k`, with slope
        :math:`-P(Y > k)`. Heads with ``has_cvar`` compute it in closed form.

        Read more in the :ref:`User Guide <heads-risk>`.

        Parameters
        ----------
        p : dict of str to Tensor
            Distribution parameters returned by the head.
        threshold : Tensor of shape (*batch_shape, *event_shape)
            The threshold :math:`k` per element, in original units.

        Returns
        -------
        Tensor of shape (*batch_shape, *event_shape)
            The expected excess, non-negative, in original units.

        Raises
        ------
        NotImplementedError
            If the head has no closed form (``has_cvar`` is ``False``).
        ValueError
            If the shape of ``threshold`` does not match, or the mean of the
            distribution does not exist (:class:`~kleros.layers.IndependentStudentT`
            with ``df <= 1``, :class:`~kleros.layers.IndependentLevy`), so that the
            excess is infinite.

        See Also
        --------
        upper_cvar : The mean of the upper tail, built on the excess.

        Notes
        -----
        .. math::

            \mathbb{E}[(Y - k)^+] = \int_k^\infty P(Y > x) \, dx

        Each head's Notes give its formula. For a location-scale head it is
        ``scale * e((k - loc) / scale)`` with :math:`e` the excess of the standard
        distribution.

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> head = kleros.layers.IndependentNormal()
        >>> p = {"loc": torch.zeros(3), "scale": torch.ones(3)}
        >>> head.expected_excess(p, torch.tensor([-1.0, 0.0, 1.0]))
        tensor([1.0833, 0.3989, 0.0833])
        """
        if self._tail_error is not None:
            raise NotImplementedError(
                f"{type(self).__name__} has no expected_excess: {self._tail_error}"
            )
        if not self.has_cvar:
            raise NotImplementedError(
                f"{type(self).__name__} has no closed-form expected excess in kleros "
                "(head.has_cvar is False). Estimate it from samples: "
                "z = head.sample(p, (n,)); (z - threshold).clamp(min=0).mean(0). "
                "The estimate needs a finite mean"
            )
        p, batch = self._check_params(p)
        k = self._check_y(threshold, batch, _dtype_of(p), "expected_excess")
        return self._expected_excess(p, k)

    def upper_cvar(self, p: Params, level: float) -> Tensor:
        r"""Compute the conditional value at risk of the upper tail per element.

        The mean of ``Y`` over its upper tail beyond the quantile at ``level``,
        :math:`\mathbb{E}[Y \mid Y \ge Q(\alpha)]` for a continuous distribution: with
        ``Y`` a loss, the mean loss in the worst ``1 - level`` of cases. Also called the
        expected shortfall or the tail value at risk. It is at least the quantile
        ``quantile(p, level)`` (the value at risk) and increases with ``level``.
        Heads with ``has_cvar`` compute it in closed form;
        ``export_onnx(upper_cvar=...)`` serves it.

        Read more in the :ref:`User Guide <heads-risk>`.

        Parameters
        ----------
        p : dict of str to Tensor
            Distribution parameters returned by the head.
        level : float
            The level :math:`\alpha` in ``(0, 1)`` of the quantile where the tail
            begins, for example 0.95 for the worst 5 %.

        Returns
        -------
        Tensor of shape (*batch_shape, *event_shape)
            The conditional value at risk, in original units.

        Raises
        ------
        NotImplementedError
            If the head has no closed form (``has_cvar`` is ``False``).
        ValueError
            If ``level`` is not in ``(0, 1)``, or the mean of the distribution does not
            exist (:class:`~kleros.layers.IndependentStudentT` with ``df <= 1``,
            :class:`~kleros.layers.IndependentLevy`).
        TypeError
            If ``level`` is a sequence or a tensor of more than one level.

        See Also
        --------
        lower_cvar : The mean of the lower tail, for ``Y`` a gain.
        quantile : The value at risk, where the tail begins.
        expected_excess : The excess over a fixed threshold.

        Notes
        -----
        With :math:`Q` the quantile function, the definition of Rockafellar and
        Uryasev [1]_ is

        .. math::

            \mathrm{CVaR}^+_\alpha = \frac{1}{1 - \alpha} \int_\alpha^1 Q(u) \, du
                = Q(\alpha) + \frac{\mathbb{E}[(Y - Q(\alpha))^+]}{1 - \alpha}

        which also holds for discrete distributions, where :math:`P(Y \ge Q(\alpha))`
        can exceed :math:`1 - \alpha`. A location-scale head computes it as
        ``loc + scale * c`` with the constant ``c`` of the standard distribution, in
        Python, so it is as accurate as ``loc + scale * z``.

        References
        ----------
        .. [1] R. T. Rockafellar and S. Uryasev, "Conditional value-at-risk for general
           loss distributions", Journal of Banking & Finance 26(7), 1443-1471, 2002.
           :doi:`10.1016/S0378-4266(02)00271-6`

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> head = kleros.layers.IndependentNormal()
        >>> p = {"loc": torch.zeros(1), "scale": torch.ones(1)}
        >>> head.quantile(p, 0.95), head.upper_cvar(p, 0.95)
        (tensor([1.6449]), tensor([2.0627]))
        """
        if isinstance(level, Sequence) or getattr(level, "ndim", 0) > 0:
            raise TypeError(
                f"upper_cvar takes one level, e.g. 0.95, got {level!r}; call it once per level"
            )
        return self._cvar_checked(p, (level,), upper=True)[..., 0]

    def lower_cvar(self, p: Params, level: float) -> Tensor:
        r"""Compute the conditional value at risk of the lower tail per element.

        The mean of ``Y`` over its lower tail below the quantile at ``level``,
        :math:`\mathbb{E}[Y \mid Y \le Q(\alpha)]` for a continuous distribution: with
        ``Y`` a gain or a return, the mean outcome in the worst ``level`` of cases. It is
        at most the quantile ``quantile(p, level)`` and increases with ``level``. Heads
        with ``has_cvar`` compute it in closed form; ``export_onnx(lower_cvar=...)``
        serves it.

        Read more in the :ref:`User Guide <heads-risk>`.

        Parameters
        ----------
        p : dict of str to Tensor
            Distribution parameters returned by the head.
        level : float
            The level :math:`\alpha` in ``(0, 1)`` of the quantile where the tail ends,
            for example 0.05 for the worst 5 %.

        Returns
        -------
        Tensor of shape (*batch_shape, *event_shape)
            The conditional value at risk, in original units.

        Raises
        ------
        NotImplementedError
            If the head has no closed form (``has_cvar`` is ``False``).
        ValueError
            If ``level`` is not in ``(0, 1)``, or the lower tail has no mean
            (:class:`~kleros.layers.IndependentStudentT` with ``df <= 1``; a head whose
            support is bounded below, such as :class:`~kleros.layers.IndependentLevy`,
            keeps a finite lower tail without a mean).
        TypeError
            If ``level`` is a sequence or a tensor of more than one level.

        See Also
        --------
        upper_cvar : The mean of the upper tail, for ``Y`` a loss.
        quantile : Where the tail ends.

        Notes
        -----
        .. math::

            \mathrm{CVaR}^-_\alpha = \frac{1}{\alpha} \int_0^\alpha Q(u) \, du
                = Q(\alpha) - \frac{\mathbb{E}[(Q(\alpha) - Y)^+]}{\alpha}

        the mirror of :meth:`upper_cvar`. The mean is the mixture of both tails at the
        same level, ``alpha * lower_cvar + (1 - alpha) * upper_cvar``, for discrete
        distributions too, since both are integrals of :math:`Q`. Each head computes the
        lower tail directly, never as that difference, which would lose the accuracy of
        a small tail.

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> head = kleros.layers.IndependentNormal()
        >>> p = {"loc": torch.zeros(1), "scale": torch.ones(1)}
        >>> head.quantile(p, 0.05), head.lower_cvar(p, 0.05)
        (tensor([-1.6449]), tensor([-2.0627]))
        """
        if isinstance(level, Sequence) or getattr(level, "ndim", 0) > 0:
            raise TypeError(
                f"lower_cvar takes one level, e.g. 0.05, got {level!r}; call it once per level"
            )
        return self._cvar_checked(p, (level,), upper=False)[..., 0]

    @_no_autocast
    def _cvar_checked(self, p: Params, levels: Sequence[float], *, upper: bool) -> Tensor:
        """Check and compute the conditional values at risk at ``levels``, ``[..., S]``.

        :meth:`upper_cvar` and :meth:`lower_cvar` pass one level; the exporters pass all
        served levels, so that one evaluation of the quantiles serves them.
        """
        name = "upper_cvar" if upper else "lower_cvar"
        if self._tail_error is not None:
            raise NotImplementedError(f"{type(self).__name__} has no {name}: {self._tail_error}")
        if not self.has_cvar:
            raise NotImplementedError(
                f"{type(self).__name__} has no closed-form {name} in kleros "
                "(head.has_cvar is False). Estimate it from samples: "
                "z = head.sample(p, (n,)); "
                + (
                    "q = head.quantile(p, level); "
                    if self._quantile_error is None
                    else "q = z.quantile(level, dim=0); "
                )
                + (
                    "q + (z - q).clamp(min=0).mean(0) / (1 - level)"
                    if upper
                    else "q - (q - z).clamp(min=0).mean(0) / level"
                )
                + ". The estimate needs a finite mean"
            )
        lv = _levels(levels, name)
        p, _ = self._check_params(p)
        return self._tail_means(p, lv, upper)

    def bind(self, p: Params) -> "BoundDistribution":
        """Pair the head with distribution parameters.

        The result is a plain Python object (not a pytree) whose methods take no ``p``.
        Inside compiled or exported code, call the head methods directly.

        Parameters
        ----------
        p : dict of str to Tensor
            Distribution parameters returned by the head.

        Returns
        -------
        BoundDistribution
            The bound distribution; ``mean`` and ``stddev`` are properties.

        See Also
        --------
        to_torch : A ``torch.distributions`` object instead.

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> head = kleros.layers.IndependentNormal(event_shape=1)
        >>> d = head.bind(head(torch.zeros(4, 2)))
        >>> d.quantile(0.9).shape, d.mean.shape
        (torch.Size([4, 1]), torch.Size([4, 1]))
        """
        self._check_params(p)
        return BoundDistribution(self, p)

    def to_torch(self, p: Params) -> torch.distributions.Distribution:
        """Build the equivalent ``torch.distributions`` object.

        For research only, never exported. Its ``log_prob(y)`` equals ``-nll(p, y)``:
        event dims are reinterpreted with ``torch.distributions.Independent``.

        Parameters
        ----------
        p : dict of str to Tensor
            Distribution parameters returned by the head.

        Returns
        -------
        torch.distributions.Distribution
            Batch shape ``batch_shape`` and event shape ``event_shape``.

        Raises
        ------
        NotImplementedError
            If torch has no equivalent family (the head's Notes say so).

        See Also
        --------
        bind : The Kleros view of the same distribution.

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> head = kleros.layers.IndependentNormal(event_shape=2)
        >>> d = head.to_torch(head(torch.zeros(3, 4)))
        >>> d.batch_shape, d.event_shape
        (torch.Size([3]), torch.Size([2]))
        """
        p, _ = self._check_params(p)
        d = self._to_torch(p)
        independent = len(self.event_shape) - self.joint_ndims
        if independent:
            return torch.distributions.Independent(d, independent)
        return d

    # ------------------------------------------------------------------ initialisation

    @torch.no_grad()
    def init_bias_(
        self,
        proj: nn.Linear | LinearEnsemble | MatryoshkaLinear,
        zero_weight: bool = False,
        **values: float | Tensor,
    ) -> None:
        """Set the bias of ``proj`` so that the head starts at given values.

        Each value goes through the inverse of its role (to standardised units), then the
        inverse of its constraint. Distribution parameters not passed keep their bias. The
        inverse includes the current calibration (``calibration_scale``, or the
        temperature and the Platt or vector scaling of a label head), so that the head
        starts at the values passed.

        Parameters
        ----------
        proj : torch.nn.Linear, torch.nn.LazyLinear, LinearEnsemble or MatryoshkaLinear
            The projection feeding the head, with ``out_features == input_size``. For a
            :class:`~kleros.layers.LinearEnsemble`, every member gets the same bias, and
            for a :class:`~kleros.layers.MatryoshkaLinear` every nested size.
        zero_weight : bool, default=False
            Also zero the matching rows of ``proj.weight`` (the matching columns of every
            member for a ``LinearEnsemble``, of every size for a ``MatryoshkaLinear``), so
            the head starts exactly at the values for every input.
        **values : float or Tensor
            Values in original units, keyed by distribution-parameter name (or the probs
            alias of a ``logits`` name). Each is a scalar, exactly ``event_shape`` (trailing
            size-1 dims are appended) or exactly the distribution parameter's shape.

        Raises
        ------
        ValueError
            For an unknown name, a name passed with its probs alias, a wrong shape, a value
            outside the constraint, a mismatched or uninitialised ``proj``, or identical
            components with ``zero_weight=True``.

        See Also
        --------
        estimate_target_stats_ : Set the standardisation first, so values map to sensible raws.

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> head = kleros.layers.IndependentNormal(event_shape=1)
        >>> proj = torch.nn.Linear(8, head.input_size)
        >>> head.init_bias_(proj, zero_weight=True, loc=2.0, scale=0.5)
        >>> head(proj(torch.randn(3, 8)))["scale"].detach()
        tensor([[0.5000],
                [0.5000],
                [0.5000]])
        """
        name = type(self).__name__
        ensemble = isinstance(proj, LinearEnsemble)
        nested = isinstance(proj, MatryoshkaLinear)
        if not (isinstance(proj, nn.Linear) or ensemble or nested):
            raise ValueError(
                "proj must be the nn.Linear, kleros.layers.LinearEnsemble or "
                f"kleros.layers.MatryoshkaLinear feeding the head, got {type(proj)}"
            )
        if isinstance(proj.weight, nn.parameter.UninitializedParameter):
            raise ValueError(
                "proj is a LazyLinear that has not been initialised yet; run one forward pass "
                "first, e.g. model(x[:2])"
            )
        if proj.out_features != self.input_size:
            raise ValueError(
                f"proj has out_features={proj.out_features}, but {self._call_repr()} expects "
                f"{self.input_size}; build it as nn.Linear(n, head.input_size)"
                + (" or LinearEnsemble(..., out_features=head.input_size)" if ensemble else "")
                + (" or MatryoshkaLinear(..., out_features=head.input_size)" if nested else "")
            )
        if proj.bias is None:
            raise ValueError("proj has no bias; build it with bias=True")

        specs = {n: (spec, off, size) for n, spec, off, size in self._layout}
        aliases = {
            n.replace("logits", "probs"): n
            for n, (spec, _, _) in specs.items()
            if spec.constraint in ("logits_softmax", "logits_sigmoid") and "logits" in n
        }
        resolved: dict[str, tuple[str, bool, float | Tensor]] = {}
        for key, value in values.items():
            if key in specs and specs[key][0].source != "raw":
                source = specs[key][0].source
                where = (
                    f"forward({key}=...) or the constructor"
                    if source == "known"
                    else "the head, which owns it as a weight"
                )
                raise ValueError(
                    f"{name}.init_bias_ cannot set {key!r}: it does not come from proj but from "
                    f"{where}"
                )
            if key in specs:
                target, is_probs = key, False
            elif key in aliases:
                target, is_probs = aliases[key], True
            else:
                accepted = sorted(list(specs) + list(aliases))
                raise ValueError(f"{name}.init_bias_ got an unknown name {key!r}; use {accepted}")
            if target in resolved:
                raise ValueError(
                    f"{name}.init_bias_ got both {target!r} and its probs alias; pass one"
                )
            resolved[target] = (key, is_probs, value)

        stats = self._buffers_in(torch.float64, torch.device("cpu")) if self._has_buffers else None
        raws: dict[str, Tensor] = {}
        for target, (key, is_probs, value) in resolved.items():
            spec = specs[target][0]
            v = self._init_value(key, value, spec)
            if stats is not None and spec.role is not None:
                loc, scale = (self._to_spec_shape(s, spec) for s in stats)
                if spec.role == "scale" and self._scale_calibrated:
                    factor = self.calibration_scale.to(dtype=torch.float64, device="cpu")
                    scale = scale * self._to_spec_shape(factor, spec)
                v = (v - loc) / scale if spec.role == "location" else v / scale
            try:
                raw = self._raw_from_init(target, v, spec, is_probs=is_probs)
            except ValueError as err:
                factor_text = " / calibration_scale" if self._scale_calibrated else ""
                units = (
                    f" (checked in standardised units, value / target_scale{factor_text})"
                    if (spec.role == "scale")
                    else ""
                )
                raise ValueError(f"{name}.init_bias_({key}=...){units}: {err}") from None
            raws[target] = raw

        k = int(getattr(self, "num_components", 1))
        if zero_weight and k > 1:
            component = [n for n in raws if specs[n][0].shape[-1:] == (k,)]
            if not any(bool((raws[n] != raws[n][..., :1]).any()) for n in component):
                raise ValueError(
                    f"{name}.init_bias_ with zero_weight=True needs at least one value that "
                    "differs across components, because identical components never separate; "
                    "for example pass loc with K different values"
                )

        for target, raw in raws.items():
            _, offset, size = specs[target]
            flat = constraints.get(specs[target][0].constraint).flatten(raw, specs[target][0].shape)
            if ensemble or nested:  # out last: the same start in every member or size
                proj.bias[..., offset : offset + size] = flat.to(proj.bias.dtype)
                if zero_weight:
                    proj.weight[..., offset : offset + size] = 0
            else:
                proj.bias[offset : offset + size] = flat.to(proj.bias.dtype)
                if zero_weight:
                    proj.weight[offset : offset + size] = 0

    def _raw_from_init(
        self, name: str, value: Tensor, spec: ParamSpec, *, is_probs: bool
    ) -> Tensor:
        """Map one standardised ``init_bias_`` value (or probs alias) to its raw values."""
        constraint = constraints.get(spec.constraint)
        if is_probs:
            assert isinstance(constraint, constraints._Logits)
            return constraint.inverse_probs(value)
        return constraint.inverse(value, self.min_positive)

    def _init_value(self, key: str, value: float | Tensor, spec: ParamSpec) -> Tensor:
        v = torch.as_tensor(value, dtype=torch.float64).detach().cpu()
        shape = tuple(v.shape)
        if shape == () or shape == spec.shape:
            return v.expand(spec.shape).clone()
        if shape == self.event_shape:
            extra = len(spec.shape) - len(self.event_shape)
            return v.reshape(shape + (1,) * extra).expand(spec.shape).clone()
        raise ValueError(
            f"{type(self).__name__}.init_bias_({key}=...) must be a scalar, exactly event_shape "
            f"{self.event_shape} or exactly {spec.shape}, got shape {shape}"
        )

    # ------------------------------------------------------------------ hooks

    def _log_prob(self, p: Params, y: Tensor) -> Tensor:
        raise NotImplementedError

    def _cdf(self, p: Params, y: Tensor) -> Tensor:
        raise NotImplementedError

    def _cdf_below(self, p: Params, y: Tensor) -> Tensor:
        """``P(Y < y)``; the default is right only for a distribution without atoms."""
        return self._cdf(p, y)

    def _mean(self, p: Params) -> Tensor:
        raise NotImplementedError

    def _stddev(self, p: Params) -> Tensor:
        raise NotImplementedError

    def _quantiles(self, p: Params, levels: list[float]) -> Tensor:
        raise NotImplementedError

    def _safe_value(self, p: Params) -> Tensor:
        for name, spec, *_ in self._layout:
            if spec.role == "location":
                return p[name]
        raise NotImplementedError(f"{type(self).__name__} must override _safe_value")

    def _draw_noise(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        device: torch.device,
        generator: torch.Generator | None,
    ) -> Noise:
        raise NotImplementedError

    def _kl(self, p: Params, q: Params) -> Tensor:
        """Return ``KL(p || q)``; heads with ``has_kl`` override it."""
        raise NotImplementedError

    def _crps(self, p: Params, y: Tensor) -> Tensor:
        """Return the CRPS per element; heads with ``has_crps`` override it."""
        raise NotImplementedError

    def _entropy(self, p: Params) -> Tensor:
        """Return the entropy per element; heads with ``has_entropy`` override it."""
        raise NotImplementedError

    def _expected_excess(self, p: Params, k: Tensor) -> Tensor:
        """Return ``E[(Y - k)+]``; heads with ``has_cvar`` override it."""
        raise NotImplementedError

    def _expected_deficit(self, p: Params, k: Tensor) -> Tensor:
        """Return ``E[(k - Y)+]``, the excess of the mirror; for the default lower tail."""
        raise NotImplementedError

    def _tail_means(self, p: Params, levels: list[float], upper: bool) -> Tensor:
        """Return the conditional values at risk at ``levels``, ``[..., S]``.

        The default is the formula of Rockafellar and Uryasev at the quantile ``q``:
        ``q + E[(Y - q)+] / (1 - level)`` for the upper tail and
        ``q - E[(q - Y)+] / level`` for the lower one. Both hooks it calls run on the
        serving path, so they must be ONNX-safe. Location-scale heads override it with
        the constants of the standard distribution.
        """
        q = self._quantiles(p, levels)
        expand = {k: v[..., None] for k, v in p.items()}
        # 1 / (1 - level) in Python: 1 - level in float32 loses its digits near 1 (1e-2
        # at 1 - 1e-7, 0 at 1 - 1e-8).
        inv = [1 / (1 - lv) if upper else 1 / lv for lv in levels]
        mass = torch.tensor(inv, dtype=q.dtype, device=q.device)
        if upper:
            return q + self._expected_excess(expand, q) * mass
        return q - self._expected_deficit(expand, q) * mass

    def _crps_unit(self, dtype: torch.dtype, device: torch.device) -> Tensor | None:
        """Return the unit of ``y`` that ``CRPSLoss`` divides the score by, or ``None`` for 1.

        The score has the units of ``y``: ``target_scale`` for a head whose statistics
        describe ``y``. A head whose statistics describe a transform of ``y`` overrides it.
        """
        if not self._has_buffers:
            return None
        return self._buffers_in(dtype, device)[1]

    def _normal_score(self, p: Params, y: Tensor) -> Tensor:
        """Return ``Phi^-1(F(y))`` per element, accurate in both tails (design 0004, C1).

        Implemented by the continuous families a Gaussian copula accepts, from ``log F`` and
        ``log(1 - F)``; the others keep this default.
        """
        raise NotImplementedError

    def _from_normal_score(self, p: Params, w: Tensor) -> Tensor:
        """Return ``F^-1(Phi(w))`` per element, the inverse of :meth:`_normal_score`."""
        raise NotImplementedError

    def _noise_tail(self, part: str) -> tuple[int, ...]:
        """Return the trailing shape of a noise part after the batch dims (``event_shape``)."""
        return self.event_shape

    def _log_prob_observed(self, p: Params, y: Tensor, observed: Tensor) -> Tensor:
        """Return ``log_prob`` of the observed elements only, per joint vector.

        Joint heads override this with the exact marginal of the observed elements;
        ``observed`` has the shape of ``y``. Not called for elementwise heads.
        """
        raise NotImplementedError(f"{type(self).__name__} does not support element masks")

    def _sample_direct(
        self, p: Params, sample_shape: Sequence[int], generator: torch.Generator | None
    ) -> Tensor | None:
        """Sample without the noise split, or ``None`` to use ``transform_noise``.

        Heads with implicit reparameterisation (design 0001, D9) return draws here: they
        agree with ``transform_noise(base_noise)`` in distribution, not draw by draw.
        """
        return None

    def _transform_noise(self, p: Params, noise: Noise) -> Tensor:
        raise NotImplementedError

    def _quantile_frame(self, p: Params, y: Tensor) -> Tensor:
        """Return ``y`` in the coordinates of the quantiles, for comparisons with them.

        The identity, except for a head whose quantiles lie on a circle cut elsewhere
        than its targets (the von Mises head cuts it opposite the mean direction).
        ``kleros.metrics`` compares targets with quantiles through this hook.
        """
        return y

    def _to_support(self, y: Tensor) -> Tensor:
        """Round samples that float rounding put outside the support back inside.

        Applied to every sample, from ``transform_noise`` and from ``_sample_direct``. A
        draw of the exact distribution can lie beyond the largest float, or nearer to a
        bound than the smallest one; such a draw rounds to the nearest float inside, so
        that ``log_prob`` of a sample stays finite. Heads with a bounded support override
        it; the default only rounds infinities to the largest finite value.
        """
        return _math.clamp_finite(y)

    def _to_torch(self, p: Params) -> torch.distributions.Distribution:
        raise NotImplementedError(
            f"{type(self).__name__} has no torch.distributions equivalent; use the head's own "
            "methods (log_prob, cdf, quantiles, sample)"
        )


class BoundDistribution:
    """A head paired with distribution parameters, returned by :meth:`DistributionHead.bind`.

    Every head method that takes ``p`` is available without it; ``mean`` and ``stddev``
    are properties, as in ``torch.distributions``. It stores the head and the
    distribution parameters and nothing else.

    Parameters
    ----------
    head : DistributionHead
        The head.
    params : dict of str to Tensor
        Distribution parameters returned by the head.

    See Also
    --------
    DistributionHead.bind : The usual way to build it.

    Examples
    --------
    >>> import torch
    >>> import kleros
    >>> head = kleros.layers.IndependentNormal()
    >>> d = head.bind({"loc": torch.zeros(2), "scale": torch.ones(2)})
    >>> d.cdf(torch.zeros(2))
    tensor([0.5000, 0.5000])
    """

    def __init__(self, head: DistributionHead, params: Params) -> None:
        self.head = head
        self.params = params

    def __repr__(self) -> str:
        """Return the head and the names of the distribution parameters."""
        return f"BoundDistribution({self.head._call_repr()}, params={sorted(self.params)})"

    def log_prob(self, y: Tensor) -> Tensor:
        """Compute the log density; see :meth:`DistributionHead.log_prob`."""
        return self.head.log_prob(self.params, y)

    def pdf(self, y: Tensor) -> Tensor:
        """Compute the density; see :meth:`DistributionHead.pdf`."""
        return self.head.pdf(self.params, y)

    def nll(self, y: Tensor) -> Tensor:
        """Compute the NLL per sample; see :meth:`DistributionHead.nll`."""
        return self.head.nll(self.params, y)

    def train_nll(self, y: Tensor) -> Tensor:
        """Compute the training loss per element; see :meth:`DistributionHead.train_nll`."""
        return self.head.train_nll(self.params, y)

    def cdf(self, y: Tensor) -> Tensor:
        """Compute the cdf; see :meth:`DistributionHead.cdf`."""
        return self.head.cdf(self.params, y)

    def cdf_below(self, y: Tensor) -> Tensor:
        """Compute ``P(Y < y)``; see :meth:`DistributionHead.cdf_below`."""
        return self.head.cdf_below(self.params, y)

    def crps(self, y: Tensor) -> Tensor:
        """Compute the CRPS per element; see :meth:`DistributionHead.crps`."""
        return self.head.crps(self.params, y)

    def entropy(self) -> Tensor:
        """Compute the entropy; see :meth:`DistributionHead.entropy`."""
        return self.head.entropy(self.params)

    def expected_excess(self, threshold: Tensor) -> Tensor:
        """Compute ``E[(Y - k)+]``; see :meth:`DistributionHead.expected_excess`."""
        return self.head.expected_excess(self.params, threshold)

    def upper_cvar(self, level: float) -> Tensor:
        """Compute the upper-tail CVaR; see :meth:`DistributionHead.upper_cvar`."""
        return self.head.upper_cvar(self.params, level)

    def lower_cvar(self, level: float) -> Tensor:
        """Compute the lower-tail CVaR; see :meth:`DistributionHead.lower_cvar`."""
        return self.head.lower_cvar(self.params, level)

    @property
    def mean(self) -> Tensor:
        """Compute the mean; see :meth:`DistributionHead.mean`."""
        return self.head.mean(self.params)

    @property
    def stddev(self) -> Tensor:
        """Compute the standard deviation; see :meth:`DistributionHead.stddev`."""
        return self.head.stddev(self.params)

    def quantile(self, q: float) -> Tensor:
        """Compute the quantile at one level; see :meth:`DistributionHead.quantile`."""
        return self.head.quantile(self.params, q)

    def quantiles(self, qs: Sequence[float]) -> Tensor:
        """Compute the quantiles at several levels; see :meth:`DistributionHead.quantiles`."""
        return self.head.quantiles(self.params, qs)

    def safe_value(self) -> Tensor:
        """Return an in-support value; see :meth:`DistributionHead.safe_value`."""
        return self.head.safe_value(self.params)

    def base_noise(
        self, sample_shape: Sequence[int] = (), generator: torch.Generator | None = None
    ) -> Noise:
        """Draw standard noise; see :meth:`DistributionHead.base_noise`."""
        return self.head.base_noise(self.params, sample_shape, generator)

    def transform_noise(self, noise: Noise) -> Tensor:
        """Map noise to samples; see :meth:`DistributionHead.transform_noise`."""
        return self.head.transform_noise(self.params, noise)

    def sample(
        self, sample_shape: Sequence[int] = (), generator: torch.Generator | None = None
    ) -> Tensor:
        """Draw samples without gradient; see :meth:`DistributionHead.sample`."""
        return self.head.sample(self.params, sample_shape, generator)

    def rsample(
        self, sample_shape: Sequence[int] = (), generator: torch.Generator | None = None
    ) -> Tensor:
        """Draw samples with gradients; see :meth:`DistributionHead.rsample`."""
        return self.head.rsample(self.params, sample_shape, generator)

    def to_torch(self) -> torch.distributions.Distribution:
        """Build the ``torch.distributions`` object; see :meth:`DistributionHead.to_torch`."""
        return self.head.to_torch(self.params)


# ---------------------------------------------------------------------- helpers


def _compute_dtype(*dtypes: torch.dtype) -> torch.dtype:
    out = torch.float32
    for d in dtypes:
        out = torch.promote_types(out, d)
    return out


def _dtype_of(p: Params) -> torch.dtype:
    return next(iter(p.values())).dtype


def _levels(qs: Sequence[float], name: str = "quantiles") -> list[float]:
    """Check the levels of ``quantiles`` (default), ``upper_cvar`` or ``lower_cvar``."""
    if isinstance(qs, int | float | Tensor) and not (isinstance(qs, Tensor) and qs.ndim > 0):
        if name == "quantiles":
            raise TypeError(
                "quantiles takes a sequence of levels, e.g. (0.1, 0.9); use quantile(p, q)"
            )
        raise TypeError(f"{name} takes a sequence of levels, e.g. {name}=(0.95,), got {qs!r}")
    levels = [float(q) for q in qs]
    what = "quantile" if name == "quantiles" else name
    if not levels:
        raise ValueError(f"{name} needs at least one level")
    bad = [q for q in levels if not (0.0 < q < 1.0)]
    if bad:
        raise ValueError(f"{what} levels must lie in (0, 1), got {bad}")
    if len(set(levels)) != len(levels):
        raise ValueError(f"{what} levels must be distinct, got {levels}")
    return levels


def _expand_per_element(m: Tensor, full: tuple[int, ...], event_ndim: int, what: str) -> Tensor:
    """Expand a per-sample or per-element ``mask``/``weight`` to the full target shape."""
    if what == "mask" and m.dtype != torch.bool:
        raise TypeError(f"mask must be a bool tensor (True = observed), got dtype {m.dtype}")
    batch = full[: len(full) - event_ndim]
    if tuple(m.shape) == full:
        return m
    if tuple(m.shape) == batch:
        return m.reshape(batch + (1,) * event_ndim).expand(full)
    raise ValueError(
        f"{what} must have shape [B...] = {_shape_str(batch)} (per sample) or "
        f"[B..., *event_shape] = {_shape_str(full)} (per element), got {_shape_str(m.shape)}"
    )
