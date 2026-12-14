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
``"lower_cholesky"``      lower triangle, diagonal        diagonal ``inverse_softplus(d - m)``
                          ``softplus(x) + m``
``"unit_vector"``         ``x / ‖x‖`` on the last axis    identity, for unit vectors
``"probit_logits"``       ``logit(Phi(x))``               ``Phi^-1(sigmoid(v))``
``"cloglog_logits"``      ``logit(1 - exp(-e^x))``        ``log(softplus(v))``
``"cauchit_logits"``      ``logit(1/2 + atan(x) / pi)``   ``tan(pi (sigmoid(v) - 1/2))``
========================  ==============================  =====================================

Here ``m`` is ``min_positive``. ``"positive"`` suits scales, which standardisation keeps near 1;
``"positive_exp"`` (a log link) suits unitless shape values that span orders of magnitude.
The last three are the probit, complementary log-log and cauchit links of a probability:
their value is the logit of the probability, as for ``"logits_sigmoid"``, so a head reads
it the same way whatever the link.
"""

import math

import torch
import torch.nn.functional as F
from torch import Tensor

from kleros._math import expm1, inverse_softplus, log1p, log_ndtr_safe, ndtri_log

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

    def raw_size(self, shape: tuple[int, ...]) -> int:
        """Return the number of raw values that a distribution parameter of ``shape`` needs.

        Most constraints use one raw value per element; structured ones need fewer
        (``"lower_cholesky"`` stores only the lower triangle).

        Parameters
        ----------
        shape : tuple of int
            Shape of the constrained distribution parameter.

        Returns
        -------
        int
            Size of its block in the raw last dim.

        See Also
        --------
        unflatten : Turns the raw block into the parameter's shape.

        Examples
        --------
        >>> import kleros
        >>> kleros.constraints.get("lower_cholesky").raw_size((3, 3))
        6
        """
        return math.prod(shape)

    def unflatten(self, raw: Tensor, shape: tuple[int, ...]) -> Tensor:
        """Reshape a raw block ``[..., raw_size]`` into ``[..., *shape]`` before ``forward``.

        The default is a row-major reshape; structured constraints place the raw values,
        e.g. into the lower triangle of a matrix. ONNX-safe.

        Parameters
        ----------
        raw : Tensor of shape (..., raw_size)
            The block of the raw last dim.
        shape : tuple of int
            Shape of the constrained distribution parameter.

        Returns
        -------
        Tensor of shape (..., *shape)
            Raw values in the parameter's shape.

        See Also
        --------
        flatten : The map in the other direction.

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> kleros.constraints.get("real").unflatten(torch.arange(4.0), (2, 2))
        tensor([[0., 1.],
                [2., 3.]])
        """
        return raw.squeeze(-1) if shape == () else raw.reshape(raw.shape[:-1] + shape)

    def flatten(self, raw: Tensor, shape: tuple[int, ...]) -> Tensor:
        """Turn raw values of ``shape`` (from :meth:`inverse`) into the raw block.

        ``init_bias_`` writes the result into the bias of the projection.

        Parameters
        ----------
        raw : Tensor of shape shape
            Raw values in the parameter's shape.
        shape : tuple of int
            Shape of the constrained distribution parameter.

        Returns
        -------
        Tensor of shape (raw_size,)
            The block of the raw last dim.

        See Also
        --------
        unflatten : The map in the other direction.

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> kleros.constraints.get("real").flatten(torch.eye(2), (2, 2))
        tensor([1., 0., 0., 1.])
        """
        return raw.flatten()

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


class _LowerCholesky(Constraint):
    """Lower-triangular matrices with a positive diagonal, from their lower triangle."""

    name = "lower_cholesky"

    @staticmethod
    def _n(shape: tuple[int, ...]) -> int:
        if len(shape) < 2 or shape[-1] != shape[-2]:
            raise ValueError(f"constraint 'lower_cholesky' needs a shape (..., n, n), got {shape}")
        return shape[-1]

    def raw_size(self, shape: tuple[int, ...]) -> int:
        n = self._n(shape)
        return math.prod(shape[:-2]) * n * (n + 1) // 2

    def unflatten(self, raw: Tensor, shape: tuple[int, ...]) -> Tensor:
        n = self._n(shape)
        m = n * (n + 1) // 2
        block = raw.reshape(raw.shape[:-1] + shape[:-2] + (m,))
        # Row by row in torch.tril_indices order; the upper triangle reads a padded zero.
        rows, cols = torch.tril_indices(n, n)
        index = torch.full((n * n,), m, dtype=torch.long)
        index[rows * n + cols] = torch.arange(m)
        padded = torch.cat([block, torch.zeros_like(block[..., :1])], -1)
        return padded[..., index.to(raw.device)].reshape(block.shape[:-1] + (n, n))

    def flatten(self, raw: Tensor, shape: tuple[int, ...]) -> Tensor:
        n = self._n(shape)
        rows, cols = torch.tril_indices(n, n)
        return raw[..., rows, cols].flatten()

    def forward(self, raw: Tensor, min_positive: float) -> Tensor:
        n = raw.shape[-1]
        eye = torch.eye(n, dtype=raw.dtype, device=raw.device)
        lower = torch.tril(torch.ones(n, n, dtype=raw.dtype, device=raw.device), -1)
        return raw * lower + eye * (F.softplus(raw) + min_positive)

    def inverse(self, value: Tensor, min_positive: float) -> Tensor:
        n = value.shape[-1]
        upper = torch.triu(value, 1)
        diag = torch.diagonal(value, dim1=-2, dim2=-1)
        if bool((upper != 0).any()) or not bool((diag > min_positive).all()):
            raise ValueError(
                "constraint 'lower_cholesky' expects lower-triangular matrices with a diagonal "
                f"> min_positive ({min_positive:g}); got an upper part or a diagonal minimum of "
                f"{float(diag.min()):g}. Pass torch.linalg.cholesky(covariance)"
            )
        eye = torch.eye(n, dtype=value.dtype, device=value.device)
        return torch.tril(value, -1) + eye * inverse_softplus(diag - min_positive)[..., None]


class _UnitVector(Constraint):
    """Unit vectors along the last axis: directions on the sphere (design 0005)."""

    name = "unit_vector"

    def forward(self, raw: Tensor, min_positive: float) -> Tensor:
        # Scaled by the largest |x| first, so that x * x neither overflows nor underflows;
        # the normalised direction does not depend on the scale.
        info = torch.finfo(raw.dtype)
        top = raw.abs().amax(-1, keepdim=True).clamp(min=info.tiny)
        x = raw / top
        return x / torch.sqrt((x * x).sum(-1, keepdim=True).clamp(min=info.tiny))

    def inverse(self, value: Tensor, min_positive: float) -> Tensor:
        n = value.shape[-1] if value.ndim else 1
        norm2 = (value * value).sum(-1) if value.ndim else value * value
        if not bool((torch.isfinite(norm2) & ((norm2 - 1).abs() <= 1e-6 * n)).all()):
            raise ValueError(
                "constraint 'unit_vector' expects unit vectors along the last axis "
                f"(|norm^2 - 1| <= {1e-6 * n:g}), got squared norms in "
                f"[{float(norm2.min()):.8g}, {float(norm2.max()):.8g}]; divide by "
                "value.norm(dim=-1, keepdim=True)"
            )
        return value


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


class _LinkLogits(_Logits):
    """The logit of ``p = G(x)`` for an inverse link ``G`` other than the sigmoid.

    The value is a logit, read with ``sigmoid`` as for ``"logits_sigmoid"``; only the map
    from the raw value differs. ``inverse`` and ``inverse_probs`` return the raw value
    ``G^-1(p)``. Subclasses give it from the logit, through ``log p`` and ``log(1 - p)``
    so that both tails keep their digits.
    """

    def inverse(self, value: Tensor, min_positive: float) -> Tensor:
        super().inverse(value, min_positive)  # finite logits
        raw = self._raw_from_logits(value.double()).to(value.dtype)
        return self._checked(raw, "logits")

    def inverse_probs(self, probs: Tensor) -> Tensor:
        """Return the raw value ``G^-1(p)`` of probabilities strictly between 0 and 1."""
        _LOGITS_SIGMOID.inverse_probs(probs)  # the same check and message
        p = probs.double()
        raw = self._raw_from_logits(torch.log(p) - torch.log1p(-p)).to(probs.dtype)
        return self._checked(raw, "probabilities")

    def _checked(self, raw: Tensor, what: str) -> Tensor:
        if not bool(torch.isfinite(raw).all()):
            raise ValueError(
                f"constraint {self.name!r} cannot reach these {what}: the raw value is not "
                "finite in float64; pass probabilities further from 0 and 1"
            )
        return raw

    def _raw_from_logits(self, logits: Tensor) -> Tensor:
        raise NotImplementedError


class _ProbitLogits(_LinkLogits):
    """Probit link: ``p = Phi(x)``, the logit ``log Phi(x) - log Phi(-x)``."""

    name = "probit_logits"

    def forward(self, raw: Tensor, min_positive: float) -> Tensor:
        # Both logs from the erfc approximation in the far tail: no underflow, ONNX-safe.
        return log_ndtr_safe(raw) - log_ndtr_safe(-raw)

    def _raw_from_logits(self, logits: Tensor) -> Tensor:
        return ndtri_log(F.logsigmoid(logits), F.logsigmoid(-logits))


# Above this raw value the complementary log-log link saturates: its logit exp(80) = 5.5e34
# is finite in float32 (the cap of "positive_exp").
_CLOGLOG_CAP = 80.0


class _CloglogLogits(_LinkLogits):
    """Complementary log-log link: ``p = 1 - exp(-e^x)``, the logit ``log(expm1(e^x))``."""

    name = "cloglog_logits"

    def forward(self, raw: Tensor, min_positive: float) -> Tensor:
        # Below 0: x + log(expm1(u) / u) with u = e^x, a ratio in [1, e - 1] that tends to 1
        # as u underflows; the clamp at -80 keeps u normal and leaves the logit at x, its
        # value to the last digit. Above 0: u + log(1 - e^-u), where expm1(u) would overflow.
        low = raw.clamp(min=-_CLOGLOG_CAP, max=0.0)
        u_low = torch.exp(low)
        below = raw + torch.log(expm1(u_low) / u_low)
        u_high = torch.exp(raw.clamp(min=0.0, max=_CLOGLOG_CAP))
        above = u_high + log1p(-torch.exp(-u_high))
        return torch.where(raw <= 0, below, above)

    def _raw_from_logits(self, logits: Tensor) -> Tensor:
        # -log(1 - p) = softplus(logits); below -37 in float64, log(softplus(l)) == l.
        return torch.where(logits < -37.0, logits, torch.log(F.softplus(logits.clamp(min=-37.0))))


class _CauchitLogits(_LinkLogits):
    """Cauchit link: ``p = 1/2 + atan(x) / pi``, the cdf of the standard Cauchy."""

    name = "cauchit_logits"

    def forward(self, raw: Tensor, min_positive: float) -> Tensor:
        # Inside [-1, 1] both probabilities lie in [1/4, 3/4]. Beyond, the smaller one is
        # atan(1 / |x|) / pi, never 1/2 - atan(|x|) / pi, which cancels.
        central = raw.clamp(min=-1.0, max=1.0)
        angle = torch.atan(central) / math.pi
        inside = torch.log(0.5 + angle) - torch.log(0.5 - angle)
        a = raw.abs().clamp(min=1.0)
        tail = torch.log(0.5 + torch.atan(a) / math.pi) - torch.log(torch.atan(1 / a) / math.pi)
        return torch.where(raw.abs() <= 1, inside, torch.sign(raw) * tail)

    def _raw_from_logits(self, logits: Tensor) -> Tensor:
        # Near 0, p - 1/2 = tanh(l / 2) / 2 avoids cancelling pi / 2; in the tails,
        # s = sigmoid(-|l|) keeps its digits and x = sign(l) cot(pi s).
        central = torch.tan(0.5 * math.pi * torch.tanh(0.5 * logits.clamp(-2.0, 2.0)))
        small = torch.sigmoid(-logits.abs().clamp(min=2.0))
        tail = torch.sign(logits) / torch.tan(math.pi * small)
        return torch.where(logits.abs() <= 2.0, central, tail)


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


_LOGITS_SIGMOID = _LogitsSigmoid()
_REGISTRY: dict[str, Constraint] = {
    c.name: c
    for c in (
        _Real(),
        _Positive(),
        _LogitsSoftmax(),
        _LOGITS_SIGMOID,
        _PositiveExp(),
        _UnitInterval(),
        _LowerCholesky(),
        _UnitVector(),
        _ProbitLogits(),
        _CloglogLogits(),
        _CauchitLogits(),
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
    ('real', 'positive', 'logits_softmax', 'logits_sigmoid', 'positive_exp', 'unit_interval',
     'lower_cholesky', 'unit_vector', 'probit_logits', 'cloglog_logits', 'cauchit_logits')
    """
    return tuple(_REGISTRY)
