"""The constraint registry: inverse link functions from raw outputs to distribution parameters.

Each distribution parameter of a head names one constraint in its
:class:`~kleros.layers.ParamSpec`. The constraint maps the unconstrained raw output of the
network to a valid value (the forward map, an inverse link function in GLM terms) and maps a
valid value back to a raw value (the inverse map, used by ``init_bias_``).

========================  ==============================  =====================================
Constraint                Forward (raw to value)          Inverse (value to raw)
========================  ==============================  =====================================
``"real"``                identity                        identity
``"positive"``            ``softplus(x) + min_positive``  ``inverse_softplus(v - min_positive)``
``"logits_softmax"``      identity                        identity; ``log(p)`` for probabilities
``"logits_sigmoid"``      identity                        identity; ``logit(p)`` for probabilities
``"positive_exp"``        ``exp(min(x, 80)) + m``         ``log(v - m)``
``"unit_interval"``       ``m + (1 - 2m) sigmoid(x)``     ``logit((v - m) / (1 - 2m))``
========================  ==============================  =====================================

Here ``m`` is ``min_positive``. ``"positive"`` suits scales, which standardisation keeps near 1;
``"positive_exp"`` (a log link) suits unitless shape values that span orders of magnitude.
"""

import torch
import torch.nn.functional as F
from torch import Tensor

from kleros._math import inverse_softplus

__all__ = ["Constraint", "get", "names"]


class Constraint:
    """Base class of the constraints in the registry.

    A constraint is stateless. Heads look it up by name with :func:`get` and apply
    :meth:`forward` to the raw output and :meth:`inverse` to values passed to
    ``init_bias_``.

    Attributes
    ----------
    name : str
        Registry name of the constraint.

    See Also
    --------
    get : Look up a constraint by name.
    names : List the registered names.

    Examples
    --------
    >>> import torch
    >>> import kleros
    >>> c = kleros.constraints.get("positive")
    >>> c.name
    'positive'
    >>> value = c.forward(torch.tensor([0.0]), min_positive=1e-6)
    >>> torch.allclose(c.inverse(value, min_positive=1e-6), torch.tensor([0.0]), atol=1e-6)
    True
    """

    name: str = ""

    def forward(self, raw: Tensor, min_positive: float) -> Tensor:
        """Map raw network outputs to valid values.

        The map is elementwise and uses ONNX-safe operations only, because it runs in
        every exported graph.

        Parameters
        ----------
        raw : Tensor
            Unconstrained values.
        min_positive : float
            Floor of positive values. Ignored by constraints without a floor.

        Returns
        -------
        Tensor
            Valid values, same shape and dtype as ``raw``.

        See Also
        --------
        inverse : The map in the other direction.

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> kleros.constraints.get("real").forward(torch.tensor([-1.5]), min_positive=1e-6)
        tensor([-1.5000])
        """
        raise NotImplementedError

    def inverse(self, value: Tensor, min_positive: float) -> Tensor:
        """Map valid values back to raw values.

        ``init_bias_`` uses this map to set a bias so that the head starts at a chosen
        value. It runs eagerly and checks its input.

        Parameters
        ----------
        value : Tensor
            Values inside the constraint.
        min_positive : float
            Floor of positive values. Ignored by constraints without a floor.

        Returns
        -------
        Tensor
            Raw values with ``forward(inverse(value)) == value`` up to rounding.

        Raises
        ------
        ValueError
            If a value lies outside the constraint, for example ``value <= min_positive``
            for ``"positive"``.

        See Also
        --------
        forward : The map in the other direction.

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> raw = kleros.constraints.get("positive").inverse(torch.tensor([1.0]), 1e-6)
        >>> raw.shape
        torch.Size([1])
        """
        raise NotImplementedError

    def __repr__(self) -> str:
        """Return ``Constraint('<name>')``."""
        return f"Constraint({self.name!r})"


class _Real(Constraint):
    name = "real"

    def forward(self, raw: Tensor, min_positive: float) -> Tensor:
        return raw

    def inverse(self, value: Tensor, min_positive: float) -> Tensor:
        if not bool(torch.isfinite(value).all()):
            raise ValueError(
                f"constraint 'real' expects finite values, got {value.flatten()[:4].tolist()}; "
                "pass finite values"
            )
        return value


class _Positive(Constraint):
    name = "positive"

    def forward(self, raw: Tensor, min_positive: float) -> Tensor:
        return F.softplus(raw) + min_positive

    def inverse(self, value: Tensor, min_positive: float) -> Tensor:
        if not bool((torch.isfinite(value) & (value > min_positive)).all()):
            raise ValueError(
                f"constraint 'positive' expects finite values > min_positive ({min_positive:g}), "
                f"got a minimum of {float(value.min()):g}; pass larger values or a smaller "
                "min_positive"
            )
        return inverse_softplus(value - min_positive)


class _UnitInterval(Constraint):
    name = "unit_interval"

    def forward(self, raw: Tensor, min_positive: float) -> Tensor:
        # Kept min_positive away from 0 and 1, so log v and log(1 - v) stay finite. The clamp
        # guards the exported graph: onnxruntime evaluated the affine map to 1 + 1e-6.
        m = min_positive
        return (m + (1 - 2 * m) * torch.sigmoid(raw)).clamp(m, 1 - m)

    def inverse(self, value: Tensor, min_positive: float) -> Tensor:
        m = min_positive
        if not bool(((value > m) & (value < 1 - m)).all()):
            raise ValueError(
                f"constraint 'unit_interval' expects values in (min_positive, 1 - min_positive) "
                f"= ({m:g}, {1 - m:g}), got values in [{float(value.min()):g}, "
                f"{float(value.max()):g}]; clip them"
            )
        u = (value - m) / (1 - 2 * m)
        return torch.log(u) - torch.log1p(-u)


class _Logits(Constraint):
    """Logits: the raw value is used as is; ``init_bias_`` also accepts probabilities."""

    def forward(self, raw: Tensor, min_positive: float) -> Tensor:
        return raw

    def inverse(self, value: Tensor, min_positive: float) -> Tensor:
        if not bool(torch.isfinite(value).all()):
            raise ValueError(
                f"constraint {self.name!r} expects finite logits; pass finite values, or "
                "probabilities through the probs alias"
            )
        return value

    def inverse_probs(self, probs: Tensor) -> Tensor:
        """Return the logits of valid probabilities, or raise ``ValueError``."""
        raise NotImplementedError


class _LogitsSoftmax(_Logits):
    name = "logits_softmax"

    def inverse_probs(self, probs: Tensor) -> Tensor:
        """Logits ``log(p)`` of probabilities that are positive and sum to 1 on the last axis."""
        if not bool((probs > 0).all()):
            raise ValueError(
                f"probabilities must be > 0, got a minimum of {float(probs.min()):g}; "
                "replace zeros by a small positive value and renormalise"
            )
        total = probs.sum(-1)
        if not bool(((total - 1).abs() <= 1e-6).all()):
            raise ValueError(
                "probabilities must sum to 1 on the last axis (tolerance 1e-6), got sums "
                f"between {float(total.min()):.8g} and {float(total.max()):.8g}; divide by "
                "their sum"
            )
        return torch.log(probs)


class _LogitsSigmoid(_Logits):
    name = "logits_sigmoid"

    def inverse_probs(self, probs: Tensor) -> Tensor:
        """Logits ``log(p) - log1p(-p)`` of probabilities strictly between 0 and 1."""
        if not bool(((probs > 0) & (probs < 1)).all()):
            raise ValueError(
                "probabilities must lie strictly between 0 and 1, got values in "
                f"[{float(probs.min()):g}, {float(probs.max()):g}]; clip them, e.g. to "
                "[1e-6, 1 - 1e-6]"
            )
        return torch.log(probs) - torch.log1p(-probs)


class _PositiveExp(Constraint):
    name = "positive_exp"

    def forward(self, raw: Tensor, min_positive: float) -> Tensor:
        # The cap keeps exp finite in float32; its gradient is zero only beyond exp(80).
        return torch.exp(raw.clamp(max=80.0)) + min_positive

    def inverse(self, value: Tensor, min_positive: float) -> Tensor:
        if not bool((torch.isfinite(value) & (value > min_positive)).all()):
            raise ValueError(
                f"constraint 'positive_exp' expects finite values > min_positive "
                f"({min_positive:g}), got a minimum of {float(value.min()):g}; pass larger "
                "values or a smaller min_positive"
            )
        return torch.log(value - min_positive)


_REGISTRY: dict[str, Constraint] = {
    c.name: c
    for c in (
        _Real(),
        _Positive(),
        _LogitsSoftmax(),
        _LogitsSigmoid(),
        _PositiveExp(),
        _UnitInterval(),
    )
}


def get(name: str) -> Constraint:
    """Look up a constraint by its registry name.

    Heads call this with the ``constraint`` of each :class:`~kleros.layers.ParamSpec`, so
    an unknown name fails when the head is built, not when it runs.

    Parameters
    ----------
    name : str
        One of :func:`names`.

    Returns
    -------
    Constraint
        The registered constraint.

    Raises
    ------
    ValueError
        If ``name`` is not registered.

    See Also
    --------
    names : List the registered names.

    Examples
    --------
    >>> import kleros
    >>> kleros.constraints.get("logits_softmax")
    Constraint('logits_softmax')
    """
    try:
        return _REGISTRY[name]
    except KeyError:
        raise ValueError(
            f"unknown constraint {name!r}; expected one of {sorted(_REGISTRY)}"
        ) from None


def names() -> tuple[str, ...]:
    """List the names of the registered constraints.

    The registry is fixed: a new constraint is added together with its forward map, its
    inverse and its tests (SPEC §5).

    Returns
    -------
    tuple of str
        Names in registration order.

    See Also
    --------
    get : Look up one constraint.

    Examples
    --------
    >>> import kleros
    >>> kleros.constraints.names()
    ('real', 'positive', 'logits_softmax', 'logits_sigmoid', 'positive_exp', 'unit_interval')
    """
    return tuple(_REGISTRY)
